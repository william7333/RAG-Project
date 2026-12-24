"""검증된 캐릭터 문서와 캐시된 벡터를 공통 검색 인덱스에 적재한다."""

import hashlib
import json
import math

from elasticsearch import helpers

from rag.embeddings.embedding import DIMENSIONS, MODEL, OUTPUT, valid_vector
from rag.ingestion.indexing import INDEX_NAME, ensure_index


def prepare_sources(documents, path=OUTPUT):
    cache = json.loads(path.read_text(encoding="utf-8"))
    rows = cache["embeddings"]
    if cache["model"] != MODEL or cache["dimensions"] != DIMENSIONS:
        raise ValueError("캐시 모델 또는 임베딩 차원이 다릅니다.")
    if not (cache["complete"] and cache["document_count"] == len(rows) == len(documents)):
        raise ValueError("캐시가 미완성이거나 문서 개수가 다릅니다.")

    by_id = {row["document_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {doc.id for doc in documents}:
        raise ValueError("캐릭터 ID가 중복되거나 문서와 캐시의 ID 집합이 다릅니다.")

    sources = {}
    for doc in documents:
        row = by_id[doc.id]
        if doc.metadata["character_id"] != doc.id:
            raise ValueError(f"{doc.id} 메타데이터 ID 불일치")
        if row["content_sha256"] != hashlib.sha256(doc.page_content.encode()).hexdigest():
            raise ValueError(f"{doc.id} 본문이 변경되었습니다. 임베딩을 다시 생성하세요.")
        if not valid_vector(row["embedding"]):
            raise ValueError(f"{doc.id} 임베딩 값 또는 차원 오류")
        sources[doc.id] = {
            "page_content": doc.page_content,
            "metadata": doc.metadata,
            "embedding": row["embedding"],
        }
    return sources


def verify_index(client, sources):
    count = client.count(index=INDEX_NAME)["count"]
    if count != len(sources):
        raise ValueError(f"저장 건수 불일치: 기대 {len(sources)}, 실제 {count}")
    pending = set(sources)
    for hit in helpers.scan(client, index=INDEX_NAME, size=50, source_exclude_vectors=False):
        cid = hit["_id"]
        if cid not in pending:
            raise ValueError(f"예상하지 않은 ID: {cid}")
        pending.remove(cid)
        actual, expected = hit["_source"], sources[cid]
        for field in ("metadata", "page_content"):
            if actual.get(field) != expected[field]:
                raise ValueError(f"{cid} 저장된 {field} 불일치")
        vector = actual.get("embedding")
        # Elasticsearch는 float32 벡터를 복원할 때 반올림 오차가 생길 수 있다.
        if not valid_vector(vector) or not all(
            math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-8)
            for a, b in zip(vector, expected["embedding"], strict=True)
        ):
            raise ValueError(f"{cid} 저장된 벡터 불일치")
    if pending:
        raise ValueError(f"누락된 ID: {sorted(pending)}")


def index_documents(client, sources):
    ensure_index(client)
    actions = (
        {"_op_type": "index", "_index": INDEX_NAME, "_id": cid, "_source": source}
        for cid, source in sources.items()
    )
    failures = []
    for ok, item in helpers.streaming_bulk(
        client, actions, chunk_size=50, max_chunk_bytes=5 * 1024 * 1024,
        raise_on_error=False, max_retries=3, retry_on_status=(429,),
    ):
        if not ok:
            result = item["index"]
            failures.append(f"{result['_id']} ({result['status']}): {result['error']['reason']}")
    if failures:
        raise RuntimeError(f"Bulk 실패 {len(failures)}건\n" + "\n".join(failures))

    client.indices.refresh(index=INDEX_NAME)
    verify_index(client, sources)
