"""고정된 질문 집합으로 세 가지 검색 전략을 비교한다."""

import json
import random
from collections import Counter
from datetime import datetime, timezone
from math import ceil
from statistics import mean, median

from evaluation.metrics.traditional import score_ranking
from rag.embeddings.embedding import MODEL, DIMENSIONS
from rag.embeddings.query import prepare_query_cache
from rag.ingestion.bulk_indexer import prepare_sources, verify_index
from rag.ingestion.indexing import INDEX_NAME
from rag.ingestion.loader import DATA_DIR, load_documents
from rag.retrievers.bm25 import search_bm25
from rag.retrievers.hybrid import search_hybrid
from rag.retrievers.vector import search_vector

DATASET = DATA_DIR / "evaluation/arcadia_rag_evaluation_dataset_100.json"
SEARCH = {"bm25": search_bm25, "vector": search_vector, "hybrid": search_hybrid}
METRICS = {"recall": "recall@5", "precision": "precision@5", "rr": "mrr@5", "ndcg": "ndcg@5"}
K = 5
BOOTSTRAPS = 2000
SEED = 42


def relevance(question):
    rows = question["relevant_documents"]
    grades = {r["document_id"]: r["relevance_grade"] for r in rows if r["relevance_grade"] > 0}
    if set(grades) != set(question["reference_document_ids"]) or bool(grades) != question["is_answerable"]:
        raise ValueError(f"{question['question_id']} 정답 ID와 관련도 판정 불일치")
    return grades


def aggregate(rows, *, bootstrap=False):
    valid = [row["metrics"] for row in rows if row["metrics"] is not None]
    times = sorted(r["latency_ms"] for r in rows)
    summary = {
        "questions": len(rows), "scored": len(valid),
        "latency_ms": {"mean": mean(times), "median": median(times), "p95": times[ceil(.95*len(times))-1]},
        "metrics": {label: mean(r[key] for r in valid) for key, label in METRICS.items()} if valid else None,
    }
    if bootstrap and valid:
        rng = random.Random(SEED)
        samples = [rng.choices(valid, k=len(valid)) for _ in range(BOOTSTRAPS)]
        summary["ci95"] = {}
        for key, label in METRICS.items():
            values = sorted(sum(r[key] for r in sample) / len(sample) for sample in samples)
            summary["ci95"][label] = [values[int(.025*BOOTSTRAPS)], values[int(.975*BOOTSTRAPS)-1]]
    return summary


def summarize(rows):
    strategies = {}
    for name in SEARCH:
        subset = [r for r in rows if r["strategy"] == name]
        strategies[name] = {
            "overall": aggregate(subset, bootstrap=True),
            "by_type": {
                kind: aggregate([r for r in subset if r["question_type"] == kind])
                for kind in sorted({r["question_type"] for r in subset})
            },
        }
    return strategies


def run(client):
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    questions = dataset["questions"]
    expected = dataset["summary"]
    if (len({q["question_id"] for q in questions}) != len(questions)
            or len(questions) != expected["total_questions"]
            or sum(q["is_answerable"] for q in questions) != expected["answerable_questions"]
            or Counter(q["question_type"] for q in questions) != expected["question_type_counts"]):
        raise ValueError("질문 ID 또는 질문 수가 데이터셋 요약과 다릅니다.")
    sources = prepare_sources(load_documents())
    gold = {q["question_id"]: relevance(q) for q in questions}
    if any(not ids.keys() <= sources.keys() for ids in gold.values()):
        raise ValueError("지식 데이터에 없는 정답 ID입니다.")
    verify_index(client, sources)
    usage = prepare_query_cache([q["user_input"] for q in questions])
    print(f"질문 임베딩 준비 완료: {usage}", flush=True)

    # 최초 연결과 검색 초기화 비용은 집계에서 제외한다.
    for search in SEARCH.values():
        search(client, questions[0]["user_input"], K)
    rows = []
    names = list(SEARCH)
    for i, question in enumerate(questions):
        qid = question["question_id"]
        grades = gold[qid]
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            result = SEARCH[name](client, question["user_input"], K)
            ids = [hit.document_id for hit in result.documents]
            if len(ids) > K or len(set(ids)) != len(ids) or not set(ids) <= sources.keys():
                raise ValueError(f"{qid} {name} 검색 결과 ID 오류")
            rows.append({
                "question_id": qid, "question_type": question["question_type"],
                "is_answerable": question["is_answerable"], "strategy": name,
                "reference_document_ids": list(grades), "retrieved_document_ids": ids,
                "latency_ms": result.latency_ms,
                "metrics": score_ranking(ids, grades, K) if grades else None,
            })

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET.name, "version": dataset["version"], "searches": len(rows),
        "index": INDEX_NAME, "elasticsearch": client.info()["version"]["number"],
        "model": MODEL, "dimensions": DIMENSIONS, "embedding_usage": usage,
        "top_k": K, "num_candidates": 50, "rank_window_size": K, "rank_constant": 60,
        "bootstrap_samples": BOOTSTRAPS, "bootstrap_seed": SEED,
        "strategies": summarize(rows),
    }
    return summary, rows
