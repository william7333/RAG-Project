# RAG Chatbot & Retrieval Evaluation

## 1. 프로젝트 개요

가상의 판타지 세계관인 '아르카디아(Arcadia)'의 캐릭터 정보를 활용하여 RAG 기반 챗봇을 개발하고, 다양한 검색 전략에 따른 검색 성능 및 답변 품질을 정량적으로 평가하는 프로젝트입니다.

단순히 RAG 챗봇을 구현하는 것에 그치지 않고, 동일한 데이터셋과 평가 질문을 기반으로 BM25 Search, Vector Search, Hybrid Search의 성능을 비교하고 각 검색 전략이 최종 답변 품질에 미치는 영향을 분석하는 것을 목표로 합니다.

### 로컬 개발 환경 준비

다른 컴퓨터에서 개발을 이어가려면 [새 컴퓨터 복원 및 Codex 인수인계 가이드](docs/handoff.md)를 먼저 확인합니다. 기존 임베딩 캐시를 복사하면 OpenAI API 호출 없이 6단계까지 복원할 수 있습니다.

프로젝트 루트에서 Python 가상환경을 만들고 의존성을 설치합니다. 이미 `.venv`가 있다면 활성화 단계부터 진행합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

루트의 `.env`에 `.env.example` 형식으로 `OPENAI_API_KEY`를 설정합니다. 셸에 같은 환경변수가 있으면 해당 값이 우선합니다.

```bash
python -m scripts.check_openai
python -m unittest discover -s tests
```

설정 확인은 클라이언트 생성까지만 수행합니다. API 요청이 없어 키의 유효성이나 모델 접근 권한은 확인하지 않습니다.

### 로컬 Elasticsearch 실행

프로젝트 루트에서 터미널 두 개를 사용합니다. 서버는 로컬 주소만 사용하며 자동으로 시작되지 않습니다.

1. 첫 번째 터미널에서 `bash scripts/start_elasticsearch.sh`를 실행합니다. 서버를 종료할 때는 이 터미널에서 Ctrl+C를 누릅니다.
2. 서버 로그에 `started`가 표시되면 두 번째 터미널에서 `.venv/bin/python -m scripts.check_elasticsearch`를 실행합니다. HTTPS로 서버 버전, 클러스터 이름, 노드 수와 상태를 조회합니다.

<details>
<summary>새 환경에서 최초 설치하기 (Linux x86_64)</summary>

프로젝트 루트에서 [Elastic 공식 압축 배포판](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/install-elasticsearch-from-archive-on-linux-macos)을 받아 검증합니다.

```bash
mkdir -m 700 -p .local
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

첫 번째 터미널에서 서버를 시작하면 인증서가 생성됩니다. 최초 연결 확인 전에 두 번째 터미널에서 아래 명령을 한 번 실행해 로컬 개발용 계정의 비밀번호를 생성합니다.

```bash
(umask 077; .local/elasticsearch-9.6.0/bin/elasticsearch-reset-password \
  --url https://127.0.0.1:9200 -u elastic -a -b -s > .local/elastic.password)
```

`.local/`에는 서버, 인덱스 데이터, 인증서와 비밀번호가 저장됩니다. Git에서 제외되므로 새로 복제한 환경에서는 별도로 준비합니다.

</details>

### 검색 인덱스 준비

기존 설치에 Nori가 빠져 있다면 서버를 정지한 뒤 `.local/elasticsearch-9.6.0/bin/elasticsearch-plugin install --batch analysis-nori`를 한 번 실행합니다.
서버를 시작한 뒤 프로젝트 루트에서 다음 명령을 실행합니다.

```bash
.venv/bin/python -m scripts.create_index
```

`arcadia_characters`가 없으면 빈 인덱스를 생성합니다. 이미 있으면 설정을 검증하고, 불일치 시 기존 데이터를 유지한 채 중단합니다. 단일 노드용 설정은 샤드 1개, 복제본 0개입니다.

| 필드 | 검색 및 저장 방식 |
|---|---|
| `page_content` | BM25와 한국어 Nori 분석기. 지식 데이터의 캐릭터 이름을 사용자 사전에 등록 |
| `embedding` | 3,072차원 벡터, cosine 유사도, HNSW 그래프(M=16, ef_construction=100) |
| `metadata` | 캐릭터 ID와 속성 보존. 인물 관계는 nested로 매핑 |

색인 단계에서는 캐릭터 ID를 Elasticsearch의 `_id`로 사용하고, 본문에는 위 세 필드만 전달합니다. LangChain 직렬화용 `id`, `type`은 제외합니다.

### 프로젝트 목표

- LangChain을 활용한 RAG 파이프라인 구현
- OpenAI API를 활용한 LLM 및 Embedding 모델 연동
- Elasticsearch 기반 검색 시스템 구축
- BM25, Vector, Hybrid Search 구현 및 성능 비교
- RAGAS를 활용한 RAG 파이프라인 평가
- 전통적인 정보 검색(IR) 평가 지표를 활용한 검색 성능 분석
- 검색 전략별 응답시간 및 API 사용 비용 비교

---

## 2. 데이터셋 구성

### Knowledge Dataset

- 가상의 판타지 세계관 '아르카디아' 캐릭터 100명
- JSON 기반 구조화 데이터
- 캐릭터별 상세 소개, 배경, 성격, 능력, 소속, 활동 지역 등 다양한 속성 포함
- 캐릭터 간 연인, 가족, 형제자매, 스승과 제자, 동료 등의 관계 정보 포함

#### 검색 문서 생성

프로젝트 루트에서 가상환경을 활성화한 뒤 실행합니다.

```bash
python -m scripts.build_documents
```

`data/knowledge/`의 캐릭터 한 명당 LangChain Document 하나를 생성합니다. `page_content`에는 상세 설명과 종족, 기술 목록을 담고, `metadata`에는 캐릭터 ID, 이름, 나이, 종족, 직업, 소속, 지역, 관계 정보를 보존합니다. 문서 ID는 원본 캐릭터 ID와 동일합니다.

생성한 문서 100개는 `data/processed/documents.json`에 저장합니다. 이 파일은 실행할 때마다 다시 생성되며 Git에서 제외합니다. 이 단계에는 OpenAI API 키나 Elasticsearch 서버가 필요하지 않습니다.

#### 문서 임베딩 생성

가상환경을 활성화한 뒤 프로젝트 루트에서 실행합니다. 첫 번째 명령은 OpenAI 호출 없이 캐시와 예상 사용량을 확인합니다. 두 번째 명령은 새로 생성할 본문을 OpenAI에 전송하므로 비용이 발생할 수 있습니다.

```bash
python -m scripts.generate_embeddings --dry-run
python -m scripts.generate_embeddings
```

문서 로더가 지식 데이터에서 최신 본문을 구성합니다. `documents.json`은 검토용이며 직접 수정해도 임베딩에 반영되지 않습니다. 원본을 수정한 경우 `python -m scripts.build_documents`로 검토용 파일도 갱신합니다.

- `text-embedding-3-large`에 `page_content`만 최대 20건씩 전달하고 3,072차원 벡터를 `data/processed/embeddings.json`에 저장합니다.
- 모델, 차원, 문서 ID와 본문 해시가 일치하는 유효한 벡터를 재사용합니다. 중단된 경우 같은 명령으로 마지막 저장 이후부터 이어서 처리합니다.
- 전체 저장 여부는 `complete`로 확인합니다. `last_run`은 마지막 저장 실행의 성공 응답 기준 입력 토큰과 [표준 요금](https://developers.openai.com/api/docs/models/text-embedding-3-large)으로 계산한 추정 비용입니다. 캐시 파일은 Git에서 제외합니다.

#### Elasticsearch에 캐릭터 문서 적재

임베딩 생성 후 로컬 Elasticsearch를 실행하고 프로젝트 루트에서 다음 명령을 사용합니다.

```bash
.venv/bin/python -m scripts.index_documents
```

지식 데이터에서 검색 문서를 다시 구성하고 캐시의 문서 ID, 본문 해시, 모델, 벡터 차원과 값을 검사합니다. OpenAI API는 호출하지 않습니다. Bulk API로 최대 50건씩 저장하며 같은 캐릭터 ID의 기존 문서는 교체합니다. 원본에서 사라진 ID는 자동 삭제하지 않습니다.

저장 후 Refresh를 수행하고 전체 문서 수, ID, 본문, 메타데이터와 벡터를 대조합니다. 429 응답은 최대 3회 재시도합니다. 일부 문서가 실패해도 성공한 작업은 유지되므로 원인을 수정한 뒤 다시 실행할 수 있습니다.

저장 결과만 확인하려면 다음 명령을 사용합니다.

```bash
.venv/bin/python -m scripts.index_documents --verify-only
```

자세한 동작과 내부 문서 수가 다른 이유는 [Elasticsearch 인덱싱과 RAG 검색 원리](docs/blog_post/elasticsearch-indexing.md)에 정리했습니다.

### Evaluation Dataset

RAGAS 및 정보 검색 평가를 위한 질문 100개 구성

| 질문 유형 | 질문 수 |
|---|---:|
| 단일 캐릭터 정보 검색 | 25 |
| 캐릭터 관계 검색 | 20 |
| 다중 캐릭터 관계 추론 | 20 |
| 조직 및 지역 기반 검색 | 15 |
| 복합 조건 검색 | 10 |
| 답변 불가능한 질문 | 10 |
| **합계** | **100** |

각 평가 질문에는 다음 정보를 포함합니다.

- Question: 평가 질문
- Reference: 기준 정답
- Reference Contexts: 정답 근거 문서
- Relevant Document IDs: 정답 문서 식별자
- Relevance Score: 문서별 관련성 등급

---

## 3. 기술 스택

아래는 챗봇과 오프라인 평가 시스템에 사용할 기술 스택과 각 기술의 역할입니다.

| 영역 | 기술 | 역할 |
|---|---|---|
| Frontend | Next.js | 채팅 화면과 검색 전략별 평가 결과 대시보드 구현 |
| Language | TypeScript | 프론트엔드 개발 및 API 요청·응답 타입 정의 |
| UI | Tailwind CSS | 채팅 화면과 대시보드 스타일링 |
| Backend | FastAPI | 채팅, 검색, 평가 결과 조회를 위한 REST API 제공 |
| Language | Python | 백엔드, RAG 파이프라인 및 오프라인 평가 모듈 개발 |
| RAG Framework | LangChain | 문서 검색, 컨텍스트 구성, 답변 생성 단계 연결 |
| LLM | OpenAI API | 검색된 문서를 근거로 답변 생성 |
| Embedding | text-embedding-3-large | 문서와 질문을 벡터로 변환 |
| Search Engine | Elasticsearch | 세 검색 전략이 공유하는 인덱스에 문서와 벡터 저장 및 검색 |
| Keyword Search | BM25 | 질문 임베딩 없이 키워드 기반 검색 수행 |
| Vector Search | Dense Vector Search | 질문과 문서의 벡터 유사도를 기반으로 의미 검색 수행 |
| Hybrid Search | BM25 + Dense Vector Search | 키워드 검색과 의미 검색을 함께 수행 |
| Fusion | Reciprocal Rank Fusion (RRF) | 두 검색 결과의 문서 순위를 바탕으로 하이브리드 검색의 최종 순위 산출 |
| RAG Evaluation | RAGAS | 검색된 컨텍스트와 생성된 답변의 품질 평가 |
| IR Evaluation | Python | Recall@5, Precision@5, MRR, nDCG@5 계산 |
| Data Format | JSON | 캐릭터 원본 데이터, 평가 질문·정답 및 실험 결과 저장 |

---

## 4. RAG 파이프라인

```text
[Knowledge Dataset]
        |
        v
   JSON Parsing
        |
        v
  Document Loading
        |
        v
  One character per chunk
        |
        v
     Embedding
        |
        v
   Elasticsearch
        |
        v
   Retrieval
        |
        v
   Context Assembly
        |
        v
    OpenAI LLM
        |
        v
   Final Response
```

---

## 5. 검색 전략별 성능 비교

동일한 Elasticsearch 인덱스와 평가 질문을 사용하여 세 가지 검색 전략을 비교합니다.

### 5-1. BM25 Search (Keyword Search)

- Elasticsearch의 기본 BM25 유사도 알고리즘 활용
- 검색어와 문서에 포함된 단어의 일치 정도를 기반으로 검색
- 고유명사 및 정확한 키워드 검색 성능 확인

로컬 Elasticsearch가 실행 중이고 6단계 적재가 완료된 상태에서 프로젝트 루트에서 실행합니다. OpenAI API는 호출하지 않습니다.

```bash
.venv/bin/python -m scripts.search_bm25 "아린의 직업과 대표적인 전투 능력은 무엇인가?"
.venv/bin/python -m scripts.search_bm25 "미레나의 소속" --top-k 3 --json
```

[BM25 검색 모듈](rag/retrievers/bm25.py)은 `page_content`에 Nori 분석기가 적용되는 `match` 질의를 사용합니다. 분석된 검색어 중 하나 이상이 일치하면 후보에 포함하고, BM25 점수 내림차순과 동점 시 캐릭터 ID 오름차순으로 최대 5건을 반환합니다. 일치하는 문서가 없으면 빈 목록을 반환합니다.

`--json`에는 검색 전략, 질문, 요청한 K, 검색 시간과 순위별 문서 ID·점수·본문·메타데이터가 포함됩니다. `latency_ms`는 Python에서 Elasticsearch 검색 요청을 보내고 응답을 받기까지의 시간입니다. 첫 요청에는 연결 수립 시간이 포함될 수 있습니다.

**Q001 검색 사례** — 위 첫 질문에서 바스코(CH089)가 6.0346점으로 1위, 아린(CH001)이 5.5066점으로 2위였습니다. Elasticsearch의 `_explain`에서 바스코 문서의 ‘무엇’과 ‘전투’가 각각 약 4.47점과 1.55점을 얻었습니다. 이 사례는 이름 일치만으로 1위가 보장되지 않는 이유를 보여줍니다. 비교 기준을 유지하기 위해 별도 이름 가중치나 질문별 규칙을 적용하지 않았습니다.

### 5-2. Vector Search

- OpenAI text-embedding-3-large 활용
- 질문과 문서를 벡터로 변환
- HNSW 기반 근사 kNN 검색으로 의미적으로 관련된 문서 검색
- Hybrid의 벡터 검색에도 같은 방식을 적용하며 전체 문서와 직접 유사도를 계산하는 Exact Search는 사용하지 않음
- 자연어 표현 및 의미적 유사성에 따른 검색 성능 확인

로컬 Elasticsearch를 시작한 뒤 실행합니다. 새 질문은 OpenAI로 전송되며 임베딩 비용이 발생합니다.

```bash
.venv/bin/python -m scripts.search_vector "아린의 직업과 대표적인 전투 능력은 무엇인가?"
.venv/bin/python -m scripts.search_vector "아린의 직업과 대표적인 전투 능력은 무엇인가?" --top-k 3 --num-candidates 50 --json
```

- [벡터 검색 모듈](rag/retrievers/vector.py)은 `embedding` 필드의 근사 kNN 검색만 수행합니다. 기본값은 상위 5건, 샤드당 후보 50건입니다. 후보 수는 K 이상 10,000 이하로 지정합니다.
- [질문 임베딩](rag/embeddings/query.py)은 문서와 동일한 3,072차원 모델을 사용합니다. 앞뒤 공백을 제거한 질문, 모델명과 차원이 같으면 `.local/query_embeddings/`의 벡터를 재사용합니다. 이 캐시는 Git에서 제외되며 질문 원문은 파일에 저장하지 않습니다.
- `latency_ms`는 BM25와 동일하게 Elasticsearch 왕복 시간만 측정합니다. 임베딩 생성 및 캐시 조회 시간은 제외됩니다. 두 전략의 점수 척도가 달라 순위로 비교합니다.

Q001에서 아린은 Vector 1위, BM25 2위였습니다. [검색 순위 분석](docs/blog_post/bm25-ranking-failure.md)에 기록한 한 사례이며 전체 질문에 대한 성능은 10단계에서 평가합니다.

### 5-3. Hybrid Search

- BM25 Search와 Vector Search 결합
- Reciprocal Rank Fusion(RRF)을 활용한 검색 결과 통합
- 키워드 기반 검색과 의미 기반 검색의 상호 보완 효과 분석

Elasticsearch를 실행하고 프로젝트 루트에서 아래 명령을 사용합니다. Vector 검색과 질문 임베딩 캐시를 공유하므로 캐시가 없는 질문에만 OpenAI API 비용이 발생합니다.

```bash
.venv/bin/python -m scripts.search_hybrid "아린의 직업과 대표적인 전투 능력은 무엇인가?"
.venv/bin/python -m scripts.search_hybrid "아린의 직업과 대표적인 전투 능력은 무엇인가?" --top-k 5 --rank-window-size 10 --rank-constant 60 --num-candidates 50 --json
```

[Hybrid 검색 모듈](rag/retrievers/hybrid.py)은 두 전략을 순차 실행한 뒤 Python에서 문서 ID별로 각 목록의 `1 / (순위 상수 + 순위)`를 더합니다. 순위는 1부터 시작하고, 목록에 없는 문서의 기여도는 0입니다. 동점이면 캐릭터 ID 오름차순으로 정렬합니다.

| 옵션 | 기본값 | 의미 |
|---|---:|---|
| `--top-k` | 5 | 통합 후 반환할 최대 문서 수 |
| `--rank-window-size` | Top-K와 동일 | 각 전략에서 합산할 상위 문서 수. Top-K 이상 |
| `--rank-constant` | 60 | RRF 순위 상수. 클수록 상위 순위 간 점수 차이가 작아짐 |
| `--num-candidates` | 50 | 샤드당 HNSW 후보 수. 각 전략에서 합산할 문서 수 이상 |

기본 설정의 Q001에서 아린은 BM25 2위, Vector 1위로 `1/62 + 1/61 ≈ 0.032522`를 얻어 통합 1위였습니다. BM25 1위 바스코는 Vector 상위 5건에 없어 `1/61 ≈ 0.016393`으로 통합 3위였습니다. 후보 범위를 바꾸면 순위도 달라질 수 있습니다.

JSON의 `score`는 RRF 점수이며 `bm25_rank`와 `vector_rank`는 각 후보 목록에서의 순위입니다. 해당 목록에 없으면 `null`입니다. `latency_ms`는 두 Elasticsearch 요청의 왕복 시간과 순위 통합 시간을 합산하며 질문 임베딩과 캐시 조회 시간은 제외합니다.

### 검색 전략 비교 실험

| 실험 | 검색 방식 | 검색 알고리즘 |
|---|---|---|
| Experiment A | Keyword Search | BM25 |
| Experiment B | Vector Search | Dense Vector (HNSW) |
| Experiment C | Hybrid Search | BM25 + Dense Vector + RRF |

세 가지 검색 전략에 동일한 평가 질문 100개를 적용하여 총 300회의 검색 실험을 진행합니다.

---

## 6. 검색 성능 평가 (Information Retrieval Metrics)

Retriever가 정답에 해당하는 문서를 얼마나 정확하게 검색하는지 평가합니다.

| 평가 지표 | 설명 |
|---|---|
| Recall@5 | 검색된 상위 5개 문서에서 전체 정답 문서 중 얼마나 많은 문서를 찾았는지 평가 |
| Precision@5 | 검색된 상위 5개 문서 중 관련 문서의 비율 평가 |
| MRR | 첫 번째 정답 문서가 검색 결과에서 얼마나 상위에 위치하는지 평가 |
| nDCG@5 | 문서의 관련성 등급과 검색 순위를 함께 고려하여 평가 |

추가적으로 검색 응답시간을 측정하여 검색 품질과 성능 사이의 균형을 분석합니다.

---

## 7. RAG 파이프라인 평가 (RAGAS)

검색된 문서를 기반으로 LLM이 생성한 최종 답변의 품질을 평가합니다.

### 평가 지표

| 평가 지표 | 설명 |
|---|---|
| Faithfulness | 생성된 답변이 검색된 문서의 내용에 근거하는지 평가 |
| Answer Relevancy | 생성된 답변이 사용자의 질문과 얼마나 관련성이 높은지 평가 |
| Context Precision | 검색된 문서 중 관련성이 높은 문서가 상위에 배치되었는지 평가 |
| Context Recall | 정답 생성에 필요한 정보가 검색된 문서에 얼마나 포함되어 있는지 평가 |

세 가지 검색 전략에 동일한 LLM, Prompt 및 생성 설정을 적용하고 RAGAS 평가 결과를 비교합니다.

---

## 8. 실험 및 평가 환경

### 실험 조건

| 항목 | 설정 |
|---|---|
| Knowledge Dataset | 캐릭터 100명 |
| Evaluation Dataset | 질문 100개 |
| Embedding Model | text-embedding-3-large |
| Vector Dimension | 3072 |
| Search Engine | Elasticsearch |
| 검색 전략 | BM25 / Vector / Hybrid |
| 검색 결과 | Top 5 |
| LLM | OpenAI API |
| Evaluation Framework | RAGAS |

※ BM25 Search는 Embedding을 사용하지 않으며, Vector Search와 Hybrid Search에 Embedding 모델을 적용합니다.

### 평가 진행 순서

1. Knowledge Dataset 전처리 및 Document 생성
2. 캐릭터 1명당 1청크를 유지하고 임베딩 생성
3. Elasticsearch 인덱스 구축
4. BM25 Search 구현 및 평가
5. Vector Search 구현 및 평가
6. Hybrid Search 구현 및 평가
7. 동일한 평가 질문 100개를 이용한 검색 성능 비교
8. 각 검색 전략에 OpenAI LLM 연결
9. RAGAS를 활용한 답변 품질 평가
10. 검색 응답시간 및 API 사용 비용 분석
11. 평가 결과 시각화 및 최종 성능 분석

---

## 9. 최종 성능 비교 및 분석

### 9-1. 검색 성능 비교

로컬 Elasticsearch 9.6.0에서 100문항을 세 전략으로 검색했습니다. 정답 문서가 있는 90문항의 점수를 문항별로 동일 가중 평균했습니다. 답변 불가능한 10문항도 순위와 검색 시간을 기록하고 품질 점수는 제외했습니다.

| Metric | BM25 | Vector | Hybrid |
|---|---:|---:|---:|
| Recall@5 | 0.9963 | 0.9889 | 0.9963 |
| Precision@5 | 0.3289 | 0.3244 | 0.3289 |
| MRR@5 | 0.9833 | 0.9639 | 0.9944 |
| nDCG@5 | 0.9847 | 0.9607 | 0.9929 |
| 평균 검색 시간 (ms) | 7.48 | 13.09 | 21.08 |
| 중앙값 (ms) | 6.91 | 12.28 | 19.60 |
| p95 (ms) | 12.51 | 18.32 | 36.29 |

**Hybrid가 정답을 1위에 올린 문항은 89개, BM25는 87개, Vector는 84개였습니다.** Hybrid와 BM25는 동일하게 149개 정답 문서 중 148개를 찾았습니다. 질문당 정답이 1~3개라서 모두 찾아도 이 데이터셋의 평균 Precision@5는 149 / 450 ≈ 0.3311입니다. 평균 Recall@5는 각 질문의 정답 수로 나눈 뒤 평균하므로 148 / 149와 다릅니다.

#### 유형별 nDCG@5

| 질문 유형 | 문항 수 | BM25 | Vector | Hybrid |
|---|---:|---:|---:|---:|
| 단일 캐릭터 | 25 | 0.9557 | 0.9705 | 1.0000 |
| 관계 | 20 | 1.0000 | 0.9960 | 1.0000 |
| 다중 추론 | 20 | 0.9866 | 0.9481 | 0.9866 |
| 조직·지역 | 15 | 1.0000 | 0.8882 | 0.9754 |
| 복합 조건 | 10 | 1.0000 | 1.0000 | 1.0000 |

- 단일 캐릭터 질문에서는 Hybrid가 25문항 모두 1위에 정답을 반환했습니다. 조직·지역 질문에서는 BM25가 15문항 모두 1위에 정답을 반환했습니다.
- 다중 추론 질문 Q062에서는 세 전략 모두 정답 문서 3개 중 CH071을 놓쳤습니다. 실제 답변 생성에 미치는 영향은 별도 평가가 필요합니다.
- 순위는 상위 5건까지 관찰했습니다. MRR@5는 첫 정답 순위의 역수를 평균하며 상위 5건에 정답이 없으면 0입니다. nDCG@5는 등급별 이득 `2^grade - 1`과 `log2(rank + 1)` 할인을 적용합니다. BM25에서 Q036, Q092, Q093은 5건 미만이었습니다. Precision@5의 분모는 항상 5입니다.
- 시간은 전략별 1회 예열 후 실행 순서를 순환하며 100문항 전체에서 측정했습니다. 질문 임베딩과 캐시 조회 시간은 제외했습니다. Hybrid는 두 검색의 왕복 시간과 RRF 계산 시간을 합산했습니다. 단일 로컬 실행 결과이므로 운영 환경의 지연 시간이나 모델 간 우열로 일반화할 수 없습니다.

[전체·유형별 결과 및 전체 지표의 95% 신뢰구간](results/retrieval/2026-12-28T09-51-05/summary.json) · [질문별 순위와 점수](results/retrieval/2026-12-28T09-51-05/questions.json)

#### 재실행

문서 임베딩 캐시와 인덱싱된 로컬 Elasticsearch가 필요합니다. 아래 명령은 원본과 인덱스를 대조하고 캐시에 없는 질문만 OpenAI로 전송합니다. 처음 실행하는 환경에서는 API 비용이 발생할 수 있습니다.

```bash
.venv/bin/python -m scripts.run_retrieval_eval
```

실행별로 `results/retrieval/<UTC 시각>/`에 결과를 저장합니다. 전체 품질 지표의 신뢰구간은 답변 가능한 90문항을 복원추출해 계산했습니다(2,000회, 시드 42). 이 구간은 각 전략의 평균에 대한 추정이며 전략 간 차이의 유의성을 검정한 결과는 아닙니다.

### 9-2. RAGAS 평가 결과

| Metric | BM25 | Vector | Hybrid |
|---|---:|---:|---:|
| Faithfulness | - | - | - |
| Answer Relevancy | - | - | - |
| Context Precision | - | - | - |
| Context Recall | - | - | - |

### 9-3. 추가 분석 항목

- 검색 전략에 따른 검색 품질 차이
- 질문 유형별 검색 성능 차이
- 검색 품질이 최종 답변 품질에 미치는 영향
- 검색 전략별 응답시간 비교
- OpenAI API 호출 비용 비교
- 답변 불가능한 질문에 대한 환각 및 답변 거부 성능 분석

---

## 10. 프로젝트 최종 목표

본 프로젝트는 RAG 시스템의 검색 및 답변 생성 과정을 직접 구현하고, 서로 다른 검색 전략의 성능을 객관적인 평가 지표를 통해 비교하는 데 목적이 있습니다.

이를 통해 다음과 같은 기술적 역량을 확보하고자 합니다.

- LLM 기반 RAG 아키텍처 설계 및 구현
- LangChain을 활용한 Document Processing 및 Retrieval Pipeline 구축
- BM25, Dense Vector, Hybrid Search의 동작 원리 및 차이 이해
- Elasticsearch 기반 검색 시스템 구축 및 최적화
- RAGAS를 활용한 LLM 응답 품질 평가
- 전통적인 IR 평가 지표를 활용한 검색 성능 분석
- 실험 결과를 기반으로 검색 전략의 장단점을 분석하고 개선 방향 도출

※ 본 프로젝트는 통제된 합성 데이터셋을 활용한 오프라인 평가 프로젝트이며, 실제 서비스 사용자 피드백을 통한 검증은 범위에 포함하지 않습니다.
