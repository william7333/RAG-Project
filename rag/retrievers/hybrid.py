"""BM25와 HNSW 검색 결과를 문서 ID 기준으로 결합한다."""

from time import perf_counter

from elasticsearch import Elasticsearch

from rag.retrievers.bm25 import search_bm25
from rag.retrievers.common import validate_query
from rag.retrievers.results import HybridHit, SearchHit, SearchResult
from rag.retrievers.vector import search_vector


def _validate_rank_constant(rank_constant: int) -> None:
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError("rank_constant는 양의 정수여야 합니다.")


def reciprocal_rank_fusion(
    bm25: list[SearchHit], vector: list[SearchHit], *, rank_constant: int = 60
) -> list[HybridHit]:
    """각 목록의 1위부터 역순위 점수를 합산하고 동점은 ID순으로 정렬한다."""
    _validate_rank_constant(rank_constant)

    documents = {}
    ranks = {}
    for source, hits in (("bm25", bm25), ("vector", vector)):
        for hit in hits:
            cid = hit.document_id
            documents.setdefault(cid, hit)
            ranks.setdefault(cid, {}).setdefault(source, hit.rank)

    scores = {
        cid: sum(1 / (rank_constant + rank) for rank in positions.values())
        for cid, positions in ranks.items()
    }
    ordered = sorted(documents, key=lambda cid: (-scores[cid], cid))
    return [
        HybridHit(
            rank=rank,
            document_id=cid,
            score=scores[cid],
            page_content=documents[cid].page_content,
            metadata=documents[cid].metadata,
            bm25_rank=ranks[cid].get("bm25"),
            vector_rank=ranks[cid].get("vector"),
        )
        for rank, cid in enumerate(ordered, start=1)
    ]


def search_hybrid(
    client: Elasticsearch,
    query: str,
    top_k: int = 5,
    *,
    rank_window_size: int | None = None,
    rank_constant: int = 60,
    num_candidates: int = 50,
) -> SearchResult:
    query = validate_query(query, top_k)
    window = top_k if rank_window_size is None else rank_window_size
    if type(window) is not int or window < top_k:
        raise ValueError("rank_window_size는 top_k 이상의 정수여야 합니다.")
    _validate_rank_constant(rank_constant)

    vector = search_vector(client, query, window, num_candidates=num_candidates)
    bm25 = search_bm25(client, query, window)
    start = perf_counter()
    hits = reciprocal_rank_fusion(bm25.documents, vector.documents, rank_constant=rank_constant)
    latency = bm25.latency_ms + vector.latency_ms + (perf_counter() - start) * 1000
    return SearchResult("hybrid", query, top_k, latency, hits[:top_k])
