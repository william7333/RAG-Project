"""검색 평가를 실행해 전체·유형별 통계와 질문별 순위를 JSON으로 저장한다."""

import json

from openai import APIError

from evaluation.runner import run
from rag.elasticsearch_client import create_elasticsearch_client
from rag.ingestion.loader import DATA_DIR


def main():
    try:
        with create_elasticsearch_client().options(request_timeout=60) as client:
            summary, rows = run(client)
    except APIError as error:
        raise SystemExit(f"질문 임베딩 실패: {type(error).__name__} ({error.code})") from None

    target = DATA_DIR.parent / "results" / "retrieval" / summary["created_at"][:19].replace(":", "-")
    target.mkdir(parents=True)
    for filename, data in [("summary.json", summary), ("questions.json", rows)]:
        (target / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    for name, stats in summary["strategies"].items():
        print(name, stats["overall"]["metrics"])
    print(target)


if __name__ == "__main__":
    main()
