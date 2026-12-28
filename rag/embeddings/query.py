"""문서와 동일한 모델로 질문을 임베딩하고 로컬에서 재사용한다."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from rag.embeddings.embedding import DIMENSIONS, MODEL, valid_vector
from rag.openai_client import create_openai_client

CACHE_DIR = Path(__file__).resolve().parents[2] / ".local" / "query_embeddings"


def cache_path(query: str) -> Path:
    key = hashlib.sha256(f"{MODEL}:{DIMENSIONS}:{query}".encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


def embed_query(query: str) -> list[float]:
    path = cache_path(query)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if not valid_vector(cached):
            raise ValueError(f"잘못된 질문 벡터 캐시: {path}")
        return cached

    with create_openai_client() as client:
        response = client.embeddings.create(
            model=MODEL, dimensions=DIMENSIONS, input=query, encoding_format="float"
        )
    if len(response.data) != 1 or not valid_vector(response.data[0].embedding):
        raise ValueError("질문 임베딩 응답의 개수, 차원 또는 값이 올바르지 않습니다.")
    vector = response.data[0].embedding
    save_vector(path, vector)
    return vector


def save_vector(path: Path, vector: list[float]):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=CACHE_DIR, delete=False) as temp:
        json.dump(vector, temp)
    Path(temp.name).replace(path)


def prepare_query_cache(queries: list[str]) -> dict:
    """오프라인 평가용 질문만 일괄 임베딩한다. 검색 모듈과 캐시를 공유한다."""
    pending = []
    for text in dict.fromkeys(q.strip() for q in queries):
        if not text:
            raise ValueError("빈 평가 질문입니다.")
        if cache_path(text).exists():
            embed_query(text)
        else:
            pending.append(text)

    usage = {"new_queries": len(pending), "input_tokens": 0}
    if pending:
        with create_openai_client() as client:
            for start in range(0, len(pending), 20):
                batch = pending[start:start + 20]
                response = client.embeddings.create(
                    model=MODEL, dimensions=DIMENSIONS, input=batch, encoding_format="float"
                )
                items = sorted(response.data, key=lambda item: item.index)
                if [item.index for item in items] != list(range(len(batch))):
                    raise ValueError("임베딩 응답 순번이 누락되거나 중복되었습니다.")
                for query, item in zip(batch, items, strict=True):
                    if not valid_vector(item.embedding):
                        raise ValueError("평가 질문 임베딩 오류")
                    save_vector(cache_path(query), item.embedding)
                usage["input_tokens"] += response.usage.prompt_tokens
    return usage
