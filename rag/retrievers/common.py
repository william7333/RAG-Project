"""검색 전략에 공통인 입력 검증, Elasticsearch 호출과 순위 처리."""

from time import perf_counter

from elasticsearch import Elasticsearch

from rag.ingestion.indexing import INDEX_NAME
from rag.retrievers.results import SearchHit, SearchResult


def validate_query(query: str, top_k: int) -> str:
    query = query.strip()
    if not query:
        raise ValueError("검색어를 입력하세요.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k는 양의 정수여야 합니다.")
    return query


def search_index(
    client: Elasticsearch, strategy: str, text: str, top_k: int, **search_clause
) -> SearchResult:
    """질문 임베딩을 제외한 Elasticsearch 왕복 시간을 측정한다."""
    start = perf_counter()
    response = client.search(
        index=INDEX_NAME,
        **search_clause,
        size=top_k,
        source_includes=["page_content", "metadata"],
        sort=[{"_score": "desc"}, {"metadata.character_id": "asc"}],
        allow_partial_search_results=False,
    )
    latency_ms = (perf_counter() - start) * 1000
    if response["timed_out"] or response["_shards"]["failed"]:
        raise RuntimeError("검색 시간이 초과되었거나 일부 샤드에서 검색이 실패했습니다.")

    hits = [
        SearchHit(
            rank=rank,
            document_id=hit["_id"],
            score=hit["_score"],
            page_content=hit["_source"]["page_content"],
            metadata=hit["_source"]["metadata"],
        )
        for rank, hit in enumerate(response["hits"]["hits"], start=1)
    ]
    return SearchResult(strategy, text, top_k, latency_ms, hits)
