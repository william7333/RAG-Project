"""프로젝트 전용 로컬 Elasticsearch 연결."""

from pathlib import Path

from elasticsearch import Elasticsearch

LOCAL = Path(__file__).resolve().parents[1] / ".local"


def create_elasticsearch_client() -> Elasticsearch:
    password = (LOCAL / "elastic.password").read_text(encoding="utf-8").strip()
    if not password:
        raise ValueError("Elasticsearch 비밀번호 파일이 비어 있습니다.")
    return Elasticsearch(
        "https://127.0.0.1:9200",
        ca_certs=str(LOCAL / "elasticsearch-9.6.0/config/certs/http_ca.crt"),
        basic_auth=("elastic", password),
        request_timeout=5,
        max_retries=0,
    )
