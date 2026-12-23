"""아르카디아 지식 데이터에서 캐릭터별 검색 문서를 생성한다."""

import json
from pathlib import Path

from langchain_core.documents import Document

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SOURCE = DATA_DIR / "knowledge" / "arcadia_character_knowledge_dataset_100.json"


def load_documents(source: Path = SOURCE) -> list[Document]:
    dataset = json.loads(source.read_text(encoding="utf-8"))
    characters = dataset["characters"]
    if not characters or len(characters) != dataset["character_count"]:
        raise ValueError("캐릭터 수가 비어 있거나 character_count와 다릅니다.")

    documents = []
    seen = set()
    for character in characters:
        cid = character.get("character_id")
        if not isinstance(cid, str) or not cid.strip() or cid in seen:
            raise ValueError(f"누락되거나 중복된 캐릭터 ID: {cid!r}")
        seen.add(cid)

        description = character.get("detailed_description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"{cid}의 상세 설명이 비어 있습니다.")

        content = [
            description.strip(),
            f"종족: {character['species']}",
            f"기술: {', '.join(character['skills'])}",
        ]
        metadata = {
            key: character[key]
            for key in (
                "character_id", "name", "age", "species", "occupation",
                "organization", "region", "relationships",
            )
        }
        documents.append(Document(id=cid, page_content="\n".join(content), metadata=metadata))

    return documents
