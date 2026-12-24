"""기존 데이터를 삭제하거나 변경하지 않고 검색 인덱스를 준비한다."""

from elasticsearch import ApiError, TransportError

from rag.elasticsearch_client import create_elasticsearch_client
from rag.ingestion.indexing import INDEX_NAME, ensure_index


def main():
    try:
        with create_elasticsearch_client() as client:
            created = ensure_index(client)
            count = client.count(index=INDEX_NAME)["count"]
    except (OSError, ValueError, ApiError, TransportError) as error:
        raise SystemExit(f"인덱스 준비 실패: {error}") from None

    action = "생성 및 검증" if created else "기존 설정 검증"
    print(f"{INDEX_NAME} {action} 완료 | 문서 {count}건")


if __name__ == "__main__":
    main()
