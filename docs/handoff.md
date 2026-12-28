# 새 컴퓨터에서 아르카디아 RAG 개발 이어가기

**목표는 6단계의 로컬 Elasticsearch 인덱스를 복원하고 7~9단계 BM25·Vector·Hybrid 검색을 검증하는 것이다.** 기준은 `main`의 6단계 커밋 `e3575cf`다. 이후 커밋이 있다면 최신 [개발 로드맵](development-roadmap.md)과 코드를 먼저 확인한다. 기준 커밋으로 되돌릴 필요는 없다.

## 다른 컴퓨터의 Codex에 전달할 요청

> docs/handoff.md와 docs/development-roadmap.md를 읽고 현재 OS, Git 상태, 기존 로컬 파일을 확인해 줘. 기존 설정과 데이터를 보존하면서 6단계까지 복원하고 7~9단계 BM25·Vector·Hybrid 검색도 검증해 줘. 임베딩 캐시를 우선 사용하고, 유료 API 호출이 필요하면 대상 건수와 예상 비용을 먼저 알려줘. 비밀값은 출력하지 말아 줘. 완료한 항목, 검증 수치, 서버 실행 상태와 남은 작업을 보고해 줘. 검색 평가는 10단계까지 끝났어. 이후 내가 요청하면 답변 생성부터 진행해 줘.

## 1. 기존 컴퓨터에서 챙길 것

**기존 벡터를 그대로 쓰려면 `data/processed/embeddings.json` 한 파일만 별도로 옮긴다.** 약 6.1 MiB다. 개인 저장장치 등으로 전달하고 새 프로젝트의 같은 경로에 둔다. 복사본이 없으면 4절의 B 경로로 다시 생성할 수 있다.

| 항목 | Git에 포함 | 새 컴퓨터에서 할 일 |
|---|---|---|
| 코드, 테스트, 원본 지식·평가 JSON, 인덱스 설정, 문서 | 예 | 저장소 복제 |
| `.venv/` | 아니요 | Python 가상환경과 패키지 재설치 |
| `.env` | 아니요 | 필요할 때 새로 설정. 키를 대화창에 붙여 넣지 않는다. |
| `.local/` | 아니요 | Elasticsearch, Nori, 인증서, 비밀번호, 인덱스를 새로 구성 |
| `data/processed/documents.json` | 아니요 | 원본으로 재생성 |
| `data/processed/embeddings.json` | 아니요 | 기존 파일 복사 또는 OpenAI API로 재생성 |

빈 폴더는 Git에서 추적하지 않는다. `frontend/`, `backend/`, `rag/retrievers/`, `results/` 등이 없어도 정상이다. 현재 복원에는 Docker, Next.js, FastAPI 서버가 필요 없다.

## 2. 저장소와 실행 환경 확인

기존 환경은 **Linux x86_64, Bash, Python 3.14.4, Elasticsearch 서버 9.6.0, Python 클라이언트 9.6.2**다. 아래 명령은 이 구성을 기준으로 한다. Windows는 WSL2 Ubuntu에서 작업하는 편이 기존 Bash 스크립트를 재사용하기 쉽다. macOS 또는 ARM 환경에서는 Linux x86_64 압축 파일을 실행하지 말고 [공식 배포판](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/install-elasticsearch-from-archive-on-linux-macos)에서 OS와 CPU에 맞는 9.6.0 파일과 체크섬 검증 도구를 선택한다. 이는 대체 경로이며 기존 컴퓨터에서 검증한 환경은 Linux x86_64다.

이미 복제한 경우 첫 두 줄은 건너뛴다. 이후 모든 명령은 저장소 루트에서 실행한다.

```bash
git clone https://github.com/william7333/RAG-Project.git
cd RAG-Project
git status -sb
git log -1 --oneline
uname -sm
python3 --version
```

새 환경에서는 다음 순서로 준비한다. 기존 가상환경이 있으면 재사용 가능 여부를 먼저 확인한다. Ubuntu에서 `venv` 또는 `ensurepip` 누락 오류가 나면 해당 Python 버전의 venv 패키지를 설치한 뒤 다시 시도한다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m scripts.build_documents
```

기준 커밋의 기대 결과는 테스트 14개 통과와 검색 문서 100개 생성이다. 이 테스트만으로는 실제 Elasticsearch 연결이나 인덱싱이 검증되지 않는다.

## 3. Elasticsearch 설치 및 최초 인증

[README의 로컬 설치 절차](../README.md#로컬-elasticsearch-실행)를 따른다. 아래는 Linux x86_64용 실행 순서다. **기존 설치가 있으면 덮어쓰지 않는다.** 먼저 `.venv/bin/python -m scripts.check_elasticsearch`로 기존 연결을 확인한다. 9200이나 9300을 다른 서버가 사용 중이면 해당 프로세스를 임의로 종료하지 않는다.

새 설치에서만 다음 명령을 실행한다. 서버 경로는 [시작 스크립트](../scripts/start_elasticsearch.sh)와 [Python 클라이언트](../rag/elasticsearch_client.py)가 함께 참조한다.

```bash
mkdir -p -m 700 .local
(
  set -e
  cd .local
  file=elasticsearch-9.6.0-linux-x86_64.tar.gz
  curl -fsSLO "https://artifacts.elastic.co/downloads/elasticsearch/$file.sha512"
  curl -fsSLO "https://artifacts.elastic.co/downloads/elasticsearch/$file"
  sha512sum -c "$file.sha512"
  tar -xzf "$file"
  ./elasticsearch-9.6.0/bin/elasticsearch-plugin install --batch analysis-nori
)
```

기존 설치라면 `.local/elasticsearch-9.6.0/bin/elasticsearch-plugin list`에서 `analysis-nori`를 확인한다. 누락된 경우에만 서버를 정지한 상태로 위 설치 블록의 플러그인 설치 명령을 `.local/`에서 실행한다.

**터미널 A**에서 서버를 시작한다. 이미 올바른 서버가 실행 중이면 생략한다.

```bash
bash scripts/start_elasticsearch.sh
```

**터미널 B**에서 최초 기동이 끝나고 HTTPS 인증서가 만들어진 뒤 아래 명령을 실행한다. 새로 설치한 서버의 비밀번호를 처음 설정할 때만 사용한다. 기존 비밀번호 파일이 있으면 재설정하지 않는다.

```bash
(
  set -e
  umask 077
  cd .local/elasticsearch-9.6.0
  test ! -e ../elastic.password
  ./bin/elasticsearch-reset-password --url https://127.0.0.1:9200 \
    -u elastic -a -b -s > ../elastic.password.tmp
  test -s ../elastic.password.tmp
  mv ../elastic.password.tmp ../elastic.password
)
```

```bash
.venv/bin/python -m scripts.check_elasticsearch
.venv/bin/python -m scripts.create_index
```

기대 상태는 `arcadia-local`, 노드 1개, `green`이다. 새 `arcadia_characters` 인덱스는 0건이 정상이다. 이미 데이터가 있다면 5절에서 먼저 읽기 전용 검증을 한다. 설정이 다르면 자동 삭제하지 말고 [매핑](../configs/elasticsearch/mappings.json)과 [분석기 설정](../configs/elasticsearch/settings.json)을 비교한다.

## 4. 임베딩 복원 경로 선택

### A. 기존 캐시 복사 시 추가 API 비용 없음

2절 실행 후 기존 파일을 `data/processed/embeddings.json`에 둔다. 아래 체크섬은 6단계 당시 복사본의 바이트 단위 동일성을 확인할 때만 사용한다. 새로 생성한 캐시는 사용량 기록이나 벡터가 달라질 수 있다.

```bash
echo '71f096ab4b6ab2b99a3b346ee2cbfd4ac07fdd59a38e133dd67c2f333710c623  data/processed/embeddings.json' | sha256sum -c -
.venv/bin/python -m scripts.generate_embeddings --dry-run
```

`문서 100개 | 캐시 적중 100개 | 생성 대상 0개`이면 5절로 이동한다. **캐시가 유효하면 6단계 복원과 BM25 검색에는 OpenAI API 키가 필요 없다.** 모델 호출을 사용하는 8단계부터는 키가 필요하다.

### B. 캐시가 없거나 일부 문서가 변경된 경우

```bash
.venv/bin/python -m scripts.generate_embeddings --dry-run
```

첫 토큰 계산 시 tiktoken 사전을 다운로드할 수 있다. 이 명령은 문서를 OpenAI에 전송하지 않는다. 기존 실행에서는 100건에 43,764토큰, 실행 당시 단가로 약 0.0057달러였다. 현재 입력과 [모델 요금](https://developers.openai.com/api/docs/models/text-embedding-3-large)을 확인한다.

실제 생성이 필요하면 루트의 `.env.example` 형식에 따라 사용자가 직접 `.env`에 `OPENAI_API_KEY`를 설정한다. 셸 환경변수가 우선한다. `check_openai`는 클라이언트 생성만 확인한다. 아래 마지막 명령은 미생성 본문을 외부 OpenAI API에 전송하고 비용이 발생한다.

```bash
.venv/bin/python -m scripts.check_openai
.venv/bin/python -m scripts.generate_embeddings
```

문서 로더는 `data/knowledge/`를 다시 읽는다. 검토용 `documents.json`만 편집해도 입력은 바뀌지 않는다. 모델은 `text-embedding-3-large`, 차원은 3,072다. 성공한 배치는 저장되므로 중단 후 같은 명령으로 재개할 수 있다.

## 5. 6단계 복원 및 검증

빈 인덱스에 적재할 때 **터미널 B**에서 실행한다. 기존 인덱스는 다음 블록의 읽기 전용 검증부터 진행한다. 적재 명령은 같은 ID의 문서를 교체하고, 원본에서 사라진 ID는 자동 삭제하지 않는다.

```bash
.venv/bin/python -m scripts.index_documents
```

```bash
.venv/bin/python -m scripts.index_documents --verify-only
git status --short
```

복원 완료 체크리스트

- [ ] `pip check` 정상, 전체 단위 테스트 통과
- [ ] 원본 캐릭터 100명과 캐시 100건의 ID, 본문 해시, 벡터 유효성 일치
- [ ] Elasticsearch 서버 9.6.0 연결, `arcadia_characters` 설정 검증 통과
- [ ] 읽기 전용 검증에서 `100건 ID·본문·메타데이터·벡터 일치` 확인
- [ ] Git 변경 목록에 비밀번호, 키, 서버 파일, 벡터 캐시가 없음

`_count` 기준 캐릭터는 100건이다. 관계 106건이 `nested`로 저장되어 Lucene 내부 문서는 206건으로 보일 수 있다. [인덱싱 원리](blog_post/elasticsearch-indexing.md)에 차이를 설명했다. 서버를 종료하려면 터미널 A에서 Ctrl+C를 누른다. 다음 실행에서는 서버만 시작하면 저장된 인덱스를 재사용할 수 있다.

## 6. BM25·Vector·Hybrid 검색 확인과 다음 개발 범위

Elasticsearch가 실행 중인 상태로 다음 명령을 실행한다.

```bash
.venv/bin/python -m scripts.search_bm25 "미레나의 소속" --top-k 3 --json
```

7단계 검증 당시 첫 결과는 CH005 미레나였다.

8단계는 아래 명령으로 확인한다. 문서 캐시와 별개로 `.local/query_embeddings/`에 해당 질문의 벡터가 없으면 OpenAI 호출 비용이 발생한다.

```bash
.venv/bin/python -m scripts.search_vector "아린의 직업과 대표적인 전투 능력은 무엇인가?"
```

기존 검증에서는 아린(CH001)이 1위였다. 9단계 [Hybrid 검색](../rag/retrievers/hybrid.py)도 같은 질문 벡터를 재사용한다. [BM25](../rag/retrievers/bm25.py)와 [Vector](../rag/retrievers/vector.py)의 결과를 [공통 형식](../rag/retrievers/results.py)으로 다룬다.

```bash
.venv/bin/python -m scripts.search_hybrid "아린의 직업과 대표적인 전투 능력은 무엇인가?"
```

기본값에서 Q001은 아린 1위, 세리아 2위, 바스코 3위였다. **10단계 검색 성능 평가까지 완료했다.** 각 검색의 상위 5건, RRF 상수 60, 샤드당 HNSW 후보 50건을 기본 조건으로 기록한다.

- 캐릭터 1명당 1청크를 유지한다. [Nori 사용자 사전](blog_post/nori.md)은 지식 데이터에서만 구성한다.
- 8단계는 HNSW 기반 근사 kNN이며 전체 문서 대상 Exact Search는 제외한다. 9단계에서 BM25와 벡터 순위를 RRF로 통합한다.
- 10단계는 동일한 100문항으로 전략별 검색을 수행한다. 답변 가능한 90문항으로 Recall@5, Precision@5, MRR, nDCG@5를 집계하고 나머지 10문항은 답변 거부·환각 평가에 따로 사용한다.
- 실제 사용자 채팅과 오프라인 평가는 분리한다. 아직 답변 생성, RAGAS 평가, 웹 UI는 완료되지 않았다.


### 10단계 결과와 다음 작업

[검색 성능 평가 결과](../results/retrieval/2026-12-28T09-51-05/summary.json)와 [문항별 검색 순위](../results/retrieval/2026-12-28T09-51-05/questions.json)를 확인한다. 기존 결과를 읽기만 할 때는 API 키나 서버가 필요 없다. 재실행 명령은 `.venv/bin/python -m scripts.run_retrieval_eval`이다. 새 환경에는 Git에서 제외된 `.local/query_embeddings/`가 없을 수 있고, 이 경우 질문 임베딩 비용이 발생한다.

다음 작업은 검색된 문서를 근거로 답변을 생성하는 파이프라인이다. 동일한 데이터 버전의 질문별 검색 ID를 이용하면 추가 검색 없이도 해당 순서대로 본문을 구성할 수 있다. 세 전략의 모델과 프롬프트, 생성 조건을 동일하게 유지한다.
