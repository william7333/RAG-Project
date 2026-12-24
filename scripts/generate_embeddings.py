"""지식 데이터에서 최신 검색 문서를 구성하고 문서 벡터를 생성한다."""

import argparse

from openai import APIError

from rag.embeddings.embedding import generate_embeddings
from rag.ingestion.loader import load_documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="OpenAI 호출 없이 예상 사용량 확인")
    args = parser.parse_args()
    try:
        generate_embeddings(load_documents(), dry_run=args.dry_run)
    except APIError as exc:
        raise SystemExit(f"OpenAI 요청 실패: {type(exc).__name__} ({exc.code or '연결 상태 확인'})") from None
    except (ValueError, OSError) as exc:
        raise SystemExit(f"임베딩 생성 실패: {exc}") from None


if __name__ == "__main__":
    main()
