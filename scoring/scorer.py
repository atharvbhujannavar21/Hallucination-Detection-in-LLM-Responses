def compute_score(labels):
    if not labels:
        return 0.0

    score = 0

    for l in labels:
        if l == "entailment":
            score += 1
        elif l == "neutral":
            score += 0.8   # 🔥 increased weight
        elif l == "contradiction":
            score += 0

    return score / len(labels)