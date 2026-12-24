"""문서 본문과 모델 설정이 일치하는 임베딩을 재사용한다."""

import hashlib
import json
import math
import os
from pathlib import Path

import tiktoken
from langchain_core.documents import Document

from rag.ingestion.loader import DATA_DIR
from rag.openai_client import create_openai_client

MODEL = "text-embedding-3-large"
DIMENSIONS = 3072
BATCH_SIZE = 20
USD_PER_MILLION = 0.13
OUTPUT = DATA_DIR / "processed" / "embeddings.json"


def valid_vector(vector):
    return (
        isinstance(vector, list)
        and len(vector) == DIMENSIONS
        and all(type(x) in (float, int) and math.isfinite(x) for x in vector)
        and any(vector)
    )


def cached_records(path, hashes):
    if not path.exists():
        return {}, False
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["model"] != MODEL or data["dimensions"] != DIMENSIONS:
        return {}, False
    records = {
        row["document_id"]: row
        for row in data["embeddings"]
        if row["document_id"] in hashes
        and row.get("content_sha256") == hashes[row["document_id"]]
        and valid_vector(row.get("embedding"))
    }
    current = (
        data.get("complete")
        and data.get("document_count") == len(hashes)
        and [row["document_id"] for row in data["embeddings"]] == list(hashes)
    )
    return records, current


def save_cache(path, records, hashes, tokens):
    payload = {
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "document_count": len(records),
        "complete": len(records) == len(hashes),
        "last_run": {
            "input_tokens": tokens,
            "estimated_usd": round(tokens * USD_PER_MILLION / 1_000_000, 8),
        },
        "embeddings": [records[cid] for cid in hashes if cid in records],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def generate_embeddings(documents: list[Document], path: Path = OUTPUT, *, dry_run=False):
    hashes = {}
    for doc in documents:
        if not doc.id or doc.id in hashes or not doc.page_content.strip():
            raise ValueError(f"문서 ID 중복 또는 ID·본문 누락: {doc.id}")
        hashes[doc.id] = hashlib.sha256(doc.page_content.encode()).hexdigest()
    if not hashes:
        raise ValueError("입력 문서가 없습니다.")

    records, current = cached_records(path, hashes)
    pending = [doc for doc in documents if doc.id not in records]
    print(f"문서 {len(documents)}개 | 캐시 적중 {len(records)}개 | 생성 대상 {len(pending)}개")
    if not pending:
        if not dry_run and not current:
            save_cache(path, records, hashes, 0)
        print("추가 API 호출 0회 | 비용 $0")
        return

    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(DATA_DIR.parent / ".local/tiktoken"))
    encoding = tiktoken.encoding_for_model(MODEL)
    total = 0
    for doc in pending:
        count = len(encoding.encode_ordinary(doc.page_content))
        if count > 8192:
            raise ValueError(f"{doc.id} 입력 한도 초과: {count}토큰")
        total += count
    print(f"예상 입력 {total:,}토큰 | 예상 비용 ${total * USD_PER_MILLION / 1_000_000:.8f}", flush=True)
    if dry_run:
        return

    usage = 0
    with create_openai_client() as client:
        for start in range(0, len(pending), BATCH_SIZE):
            batch = pending[start:start + BATCH_SIZE]
            response = client.embeddings.create(
                input=[doc.page_content for doc in batch],
                model=MODEL, dimensions=DIMENSIONS, encoding_format="float",
            )
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError("응답의 문서 순번이 중복되거나 누락되었습니다.")
            for doc, item in zip(batch, items, strict=True):
                if not valid_vector(item.embedding):
                    raise ValueError(f"{doc.id} 벡터 차원 또는 값 오류")
                records[doc.id] = {
                    "document_id": doc.id,
                    "content_sha256": hashes[doc.id],
                    "embedding": item.embedding,
                }
            usage += response.usage.prompt_tokens
            save_cache(path, records, hashes, usage)
            print(f"저장 {len(records)}/{len(hashes)} | 누적 입력 {usage:,}토큰", flush=True)
    print(f"이번 실행의 사용량 기준 추정 비용 ${usage * USD_PER_MILLION / 1_000_000:.8f}")
