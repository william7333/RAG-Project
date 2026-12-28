"""Elasticsearch HNSW 인덱스에서 질문과 가까운 캐릭터를 검색한다."""

from elasticsearch import Elasticsearch

from rag.embeddings.query import embed_query
from rag.retrievers.common import search_index, validate_query
from rag.retrievers.results import SearchResult


def search_vector(
    client: Elasticsearch, query: str, top_k: int = 5, *, num_candidates: int = 50
) -> SearchResult:
    query = validate_query(query, top_k)
    if type(num_candidates) is not int or not top_k <= num_candidates <= 10000:
        raise ValueError("num_candidates는 top_k 이상 10000 이하의 정수여야 합니다.")

    return search_index(
        client, "vector", query, top_k,
        knn={
            "field": "embedding",
            "query_vector": embed_query(query),
            "k": top_k,
            "num_candidates": num_candidates,
        },
    )
