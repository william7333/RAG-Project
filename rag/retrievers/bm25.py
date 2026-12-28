"""캐릭터 본문의 Nori 분석기와 BM25 매핑을 이용한 전문 검색."""

from elasticsearch import Elasticsearch

from rag.retrievers.common import search_index, validate_query
from rag.retrievers.results import SearchResult


def search_bm25(client: Elasticsearch, query: str, top_k: int = 5) -> SearchResult:
    query = validate_query(query, top_k)
    return search_index(
        client, "bm25", query, top_k,
        query={"match": {"page_content": {"query": query, "operator": "or"}}},
    )
