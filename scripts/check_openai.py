"""API 요청 없이 로컬 OpenAI 설정을 확인한다."""

from rag.openai_client import create_openai_client


if __name__ == "__main__":
    try:
        with create_openai_client():
            print("OpenAI 클라이언트 생성 성공 (API 요청 없음)")
    except ValueError as error:
        raise SystemExit(str(error)) from None
