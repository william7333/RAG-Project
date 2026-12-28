"""BM25와 HNSW의 순위를 RRF로 합쳐 캐릭터를 검색한다."""

import argparse

from elasticsearch import ApiError, TransportError
from openai import APIError

from rag.elasticsearch_client import create_elasticsearch_client
from rag.retrievers.hybrid import search_hybrid
from scripts.search_output import print_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="검색할 질문")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--num-candidates", type=int, default=50, help="샤드당 kNN 후보 수")
    parser.add_argument("--rank-window-size", type=int, help="각 검색에서 합칠 문서 수 (기본 top-k)")
    parser.add_argument("--rank-constant", type=int, default=60, help="RRF 순위 상수 (기본 60)")
    parser.add_argument("--json", action="store_true", help="본문과 메타데이터를 포함한 JSON 출력")
    args = parser.parse_args()
    try:
        with create_elasticsearch_client() as client:
            result = search_hybrid(
                client, args.query, args.top_k,
                rank_window_size=args.rank_window_size,
                rank_constant=args.rank_constant,
                num_candidates=args.num_candidates,
            )
    except APIError as error:
        raise SystemExit(f"질문 임베딩 실패: {type(error).__name__} ({error.code})") from None
    except (ValueError, RuntimeError, OSError, TransportError, ApiError) as error:
        raise SystemExit(f"Hybrid 검색 실패: {error}") from None
    print_result(result, args.json)


if __name__ == "__main__":
    main()
