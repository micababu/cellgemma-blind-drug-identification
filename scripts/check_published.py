"""Recalculate the headline counts from public score matrices with standard Python."""
from collections import Counter
import hashlib
from itertools import product
import json
from math import factorial, isclose
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[1] / "published"


def read(name):
    return json.loads((PUBLIC / name).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(label):
    result = read(f"results/{label}.json")
    plan = read("manifests/experiment.json")
    jobs = result["jobs"]
    drugs = result["drugs"]
    check(len(drugs) == len(set(drugs)) == 12, "Invalid panel")
    check(len(jobs) == 72 and [j["job_id"] for j in jobs] ==
          [j["job_id"] for j in plan["jobs"]], "Unexpected draw order")
    usable = [j for j in jobs if j["qc_pass"] and j["natural"] and j["tokens"] <= result["cutoff"]]
    check(len(usable) == result["qc"]["passed"], "QC count")
    matrix = result["matrix"]
    check(len(matrix) == 12, "Row count")
    winners = {}
    for i, row in enumerate(matrix):
        check(len(row) == 12, "Column count")
        sources = {j["source"] for j in usable if j["drug"] == drugs[i]}
        if sources != {0, 1, 2}:
            check(all(v is None for v in row), "Missing source with scores")
            continue
        order = sorted(range(12), key=row.__getitem__, reverse=True)
        if row[order[0]] - row[order[1]] > 1e-12:
            winners[i] = order[0]
    hits = sum(i == j for i, j in winners.items())
    classes = sum(i // 2 == j // 2 for i, j in winners.items())
    check(hits == result["correct"] and classes == result["correct_class"], "First choices")
    check([drugs[winners[i]] if i in winners else None for i in range(12)] ==
          result["choices"], "Choice labels")
    # All calls in this study use the same column. Among 12! assignments,
    # each label occupies that column 11! times. There can be at most one hit.
    check(len(set(winners.values())) == 1, "The single-column argument does not apply")
    ones = len(winners) * factorial(11)
    counts = [factorial(12) - ones, ones] + [0] * 11
    check(counts == result["permutation"]["counts"], "Permutation distribution")
    p = sum(counts[hits:]) / factorial(12)
    check(isclose(p, result["permutation"]["p"]), "Permutation probability")
    swaps = Counter(sum((i ^ bits[i // 2]) == j for i, j in winners.items())
                    for bits in product([0, 1], repeat=6))
    check([swaps[i] for i in range(13)] == result["within_class"]["counts"], "Pair swaps")
    margins = []
    for i in range(0, 12, 2):
        j = i + 1
        if matrix[i][i] is not None and matrix[j][j] is not None:
            margin = matrix[i][i] + matrix[j][j] - matrix[i][j] - matrix[j][i]
            check(isclose(margin, result["pairs"][i // 2]["margin"], abs_tol=1e-12), "Pair margin")
            margins.append(margin)
    print(f"{label} | {len(usable)}/72 usable | {len(winners)}/12 called | "
          f"{hits}/12 identities | {classes}/12 class matches | "
          f"{sum(x > 1e-12 for x in margins)}/{len(margins)} scorable pairs favored | p = {p:g}")
    return {j["job_id"] for j in usable}


if __name__ == "__main__":
    for name, digest in read("manifests/statistics.json").items():
        if name.startswith("results/") or name == "manifests/blind_scores.json":
            check(hashlib.sha256((PUBLIC / name).read_bytes()).hexdigest() == digest, name)
    primary = verify("primary_8192")
    extended = verify("extended_12000")
    check(primary <= extended, "Lost a usable draw")
    check(sorted(extended - primary) == read("results/comparison.json")["recovered_ids"], "Recovery")
    print("Newly usable draw:", ", ".join(sorted(extended - primary)))
