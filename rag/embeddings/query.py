"""문서와 동일한 모델로 질문을 임베딩하고 로컬에서 재사용한다."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from rag.embeddings.embedding import DIMENSIONS, MODEL, valid_vector
from rag.openai_client import create_openai_client

CACHE_DIR = Path(__file__).resolve().parents[2] / ".local" / "query_embeddings"


def embed_query(query: str) -> list[float]:
    key = hashlib.sha256(f"{MODEL}:{DIMENSIONS}:{query}".encode()).hexdigest()
    path = CACHE_DIR / f"{key}.json"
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=CACHE_DIR, delete=False) as temp:
        json.dump(vector, temp)
    Path(temp.name).replace(path)
    return vector
