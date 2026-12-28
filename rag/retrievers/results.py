"""검색 전략 간 비교와 답변 생성에 공통으로 사용하는 결과 형식."""

from dataclasses import dataclass
from typing import Any


@dataclass
class SearchHit:
    rank: int
    document_id: str
    score: float
    page_content: str
    metadata: dict[str, Any]


@dataclass
class SearchResult:
    strategy: str
    query: str
    top_k: int
    latency_ms: float
    documents: list[SearchHit]


@dataclass
class HybridHit(SearchHit):
    bm25_rank: int | None
    vector_rank: int | None
