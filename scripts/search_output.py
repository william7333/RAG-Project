"""터미널 및 JSON 검색 결과 출력."""

import json
from dataclasses import asdict

from rag.retrievers.results import HybridHit, SearchResult


def print_result(result: SearchResult, as_json: bool):
    if as_json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return
    print(f"{result.strategy.upper()} | 반환 {len(result.documents)}건 | {result.latency_ms:.2f} ms")
    for hit in result.documents:
        label = f"{hit.rank}. {hit.document_id} {hit.metadata['name']}"
        if isinstance(hit, HybridHit):
            print(f"{label} | RRF {hit.score:.6f} | BM25 {hit.bm25_rank or '-'} | Vector {hit.vector_rank or '-'}")
        else:
            print(f"{label} | 점수 {hit.score:.4f}")
