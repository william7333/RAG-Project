"""로컬 캐릭터 인덱스에서 BM25로 질문에 관련된 문서를 검색한다."""

import argparse

from elasticsearch import ApiError, TransportError

from rag.elasticsearch_client import create_elasticsearch_client
from rag.retrievers.bm25 import search_bm25
from scripts.search_output import print_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="검색할 질문")
    parser.add_argument("--top-k", type=int, default=5, help="최대 반환 문서 수 (기본 5)")
    parser.add_argument("--json", action="store_true", help="본문과 메타데이터를 포함한 JSON 출력")
    args = parser.parse_args()
    try:
        with create_elasticsearch_client() as client:
            result = search_bm25(client, args.query, args.top_k)
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    except (OSError, TransportError) as error:
        raise SystemExit(f"Elasticsearch 실행 상태와 로컬 인증 설정을 확인하세요. ({error})") from None
    except ApiError as error:
        raise SystemExit(f"Elasticsearch 검색 실패: {error}") from None

    print_result(result, args.json)


if __name__ == "__main__":
    main()
