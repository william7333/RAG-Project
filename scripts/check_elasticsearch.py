"""인덱스를 변경하지 않고 서버 정보와 클러스터 상태를 확인한다."""

from elasticsearch import ApiError, TransportError

from rag.elasticsearch_client import create_elasticsearch_client


def main():
    try:
        with create_elasticsearch_client() as client:
            info = client.info()
            health = client.cluster.health()
    except (OSError, ValueError, ApiError, TransportError) as error:
        raise SystemExit(
            f"연결 실패 ({type(error).__name__}). 서버 실행 상태와 .local의 인증 설정을 확인하세요."
        ) from None

    print(f"Elasticsearch {info['version']['number']} | {info['cluster_name']}")
    print(f"노드 수 {health['number_of_nodes']} | 상태 {health['status']}")
    if health["status"] == "red":
        raise SystemExit("사용할 수 없는 기본 샤드가 있습니다.")


if __name__ == "__main__":
    main()
