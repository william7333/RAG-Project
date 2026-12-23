"""캐릭터 검색 문서를 검토할 수 있도록 JSON으로 저장한다."""

import json

from rag.ingestion.loader import DATA_DIR, load_documents


def main():
    documents = load_documents()
    output = DATA_DIR / "processed" / "documents.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    records = [doc.model_dump(mode="json") for doc in documents]
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"검색 문서 {len(records)}개 생성 완료 → {output}")


if __name__ == "__main__":
    main()
