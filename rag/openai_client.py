"""임베딩과 답변 생성에 사용할 OpenAI 클라이언트."""

import os
from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def create_openai_client() -> OpenAI:
    """환경변수를 우선하고, 설정되지 않았으면 프로젝트의 .env를 읽는다."""
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key is None:
        api_key = dotenv_values(ENV_FILE).get("OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise ValueError("환경변수 또는 프로젝트 루트의 .env에 OPENAI_API_KEY를 설정하세요.")
    return OpenAI(api_key=api_key.strip())
