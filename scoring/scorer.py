from config import (
    CONTRADICTION_SCORE,
    ENTAILMENT_SCORE,
    FACTUAL_THRESHOLD,
    MIN_EVIDENCE_COVERAGE_FOR_HALLUCINATION,
    MIN_CLAIMS_FOR_LOW_SUPPORT_HALLUCINATION,
    MOSTLY_CORRECT_THRESHOLD,
    NEUTRAL_SCORE,
)


LABEL_WEIGHTS = {
    "entailment": ENTAILMENT_SCORE,
    "neutral": NEUTRAL_SCORE,
    "contradiction": CONTRADICTION_SCORE,
    "no_evidence": CONTRADICTION_SCORE,
}


def compute_score(labels):
    if not labels:
        return 0.0

    total = sum(LABEL_WEIGHTS.get(label, 0.0) for label in labels)
    return total / len(labels)


def get_label_summary(labels):
    return {
        "entailment": labels.count("entailment"),
        "neutral": labels.count("neutral"),
        "contradiction": labels.count("contradiction"),
        "no_evidence": labels.count("no_evidence"),
    }


def get_evidence_summary(verifications):
    total = len(verifications)
    with_evidence = sum(1 for item in verifications if item.get("evidence"))
    with_page = sum(1 for item in verifications if item.get("page_title"))

    return {
        "total": total,
        "with_evidence": with_evidence,
        "without_evidence": total - with_evidence,
        "with_page": with_page,
        "evidence_coverage": (with_evidence / total) if total else 0.0,
        "page_coverage": (with_page / total) if total else 0.0,
    }


def get_verdict(score, summary, evidence_summary):
    total = sum(summary.values())
    contradiction_ratio = (summary["contradiction"] / total) if total else 0.0
    unsupported_total = summary["neutral"] + summary["no_evidence"]
    evidence_coverage = evidence_summary["evidence_coverage"] if evidence_summary else 0.0

    if contradiction_ratio >= 0.25:
        return "hallucinated"

    if total >= MIN_CLAIMS_FOR_LOW_SUPPORT_HALLUCINATION and summary["entailment"] == 0:
        if summary["contradiction"] > 0 and evidence_coverage >= MIN_EVIDENCE_COVERAGE_FOR_HALLUCINATION:
            return "hallucinated"
        return "insufficient evidence"

    if score >= FACTUAL_THRESHOLD:
        return "factually correct"

    if score >= MOSTLY_CORRECT_THRESHOLD:
        return "mostly correct"

    if summary["contradiction"] == 0 and summary["entailment"] > 0:
        return "mostly correct"

    if summary["entailment"] == 0 and summary["contradiction"] == 0 and unsupported_total > 0:
        return "insufficient evidence"

    return "hallucinated"
