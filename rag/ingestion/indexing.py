"""BM25와 HNSW 검색용 공통 인덱스를 준비한다."""

import json
from pathlib import Path

from elasticsearch import Elasticsearch

from rag.ingestion.loader import load_documents

INDEX_NAME = "arcadia_characters"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "elasticsearch"


def index_definition() -> dict:
    settings = json.loads((CONFIG / "settings.json").read_text(encoding="utf-8"))
    mappings = json.loads((CONFIG / "mappings.json").read_text(encoding="utf-8"))
    names = sorted({doc.metadata["name"] for doc in load_documents()})
    settings["analysis"]["tokenizer"]["arcadia_nori"]["user_dictionary_rules"] = names
    return {"settings": settings, "mappings": mappings}


def check_config(expected, actual, path: str) -> None:
    """서버가 추가한 기본값은 허용하고 명시한 옵션만 비교한다."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            check_config(value, actual.get(key), f"{path}.{key}")
    elif expected != actual and str(expected) != actual:
        raise ValueError(f"인덱스 설정 불일치: {path} (기대 {expected}, 실제 {actual})")


def ensure_index(client: Elasticsearch) -> bool:
    definition = index_definition()
    created = not client.indices.exists(index=INDEX_NAME)
    if created:
        client.indices.create(index=INDEX_NAME, **definition)

    current = client.indices.get(index=INDEX_NAME)[INDEX_NAME]
    check_config(definition["settings"], current["settings"]["index"], "settings")
    check_config(definition["mappings"], current["mappings"], "mappings")
    return created
