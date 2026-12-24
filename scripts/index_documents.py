"""캐릭터 문서와 사전에 생성한 임베딩을 Elasticsearch에 저장하고 검증한다."""

import argparse

from elasticsearch import ApiError, TransportError
from elasticsearch.helpers import ScanError

from rag.elasticsearch_client import create_elasticsearch_client
from rag.ingestion.bulk_indexer import index_documents, prepare_sources, verify_index
from rag.ingestion.indexing import INDEX_NAME
from rag.ingestion.loader import load_documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="쓰기 없이 저장 결과만 대조")
    args = parser.parse_args()
    try:
        sources = prepare_sources(load_documents())
        print(f"원본과 임베딩 캐시 검증 완료 | {len(sources)}건", flush=True)
        with create_elasticsearch_client().options(request_timeout=60) as client:
            if args.verify_only:
                verify_index(client, sources)
            else:
                index_documents(client, sources)
    except (OSError, KeyError, ValueError, RuntimeError, ApiError, TransportError, ScanError) as exc:
        raise SystemExit(f"인덱싱 또는 검증 실패: {exc}") from None
    print(f"{INDEX_NAME} | {len(sources)}건 ID·본문·메타데이터·벡터 일치")


if __name__ == "__main__":
    main()
