"""상위 K개 문서를 대상으로 계산하는 질문별 IR 지표."""

from math import log2


def score_ranking(ids: list[str], grades: dict[str, int], k: int) -> dict:
    if k < 1 or not grades or any(g <= 0 for g in grades.values()):
        raise ValueError("양의 K와 정답 문서 등급이 필요합니다.")
    ranked = ids[:k]
    if len(set(ranked)) != len(ranked):
        raise ValueError("검색 결과에 중복된 문서 ID가 있습니다.")
    ranks = [i for i, cid in enumerate(ranked, 1) if cid in grades]

    def dcg(values):
        return sum((2**grade - 1) / log2(i + 1) for i, grade in enumerate(values, 1))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return {
        "recall": len(ranks) / len(grades),
        "precision": len(ranks) / k,
        "rr": 1 / ranks[0] if ranks else 0.0,
        "ndcg": dcg(grades.get(cid, 0) for cid in ranked) / ideal,
    }
