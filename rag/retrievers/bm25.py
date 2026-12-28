"""캐릭터 본문의 Nori 분석기와 BM25 매핑을 이용한 전문 검색."""

from time import perf_counter

from elasticsearch import Elasticsearch

from rag.ingestion.indexing import INDEX_NAME
from rag.retrievers.results import SearchHit, SearchResult


def search_bm25(client: Elasticsearch, query: str, top_k: int = 5) -> SearchResult:
    query = query.strip()
    if not query:
        raise ValueError("검색어를 입력하세요.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k는 양의 정수여야 합니다.")

    start = perf_counter()
    response = client.search(
        index=INDEX_NAME,
        query={"match": {"page_content": {"query": query, "operator": "or"}}},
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
    return SearchResult("bm25", query, top_k, latency_ms, hits)
