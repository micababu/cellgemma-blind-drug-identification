"""Fixed-panel retrospective benchmark. Run with python -m src.statistics_pipeline analyze."""
import argparse
from collections import Counter
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, spearmanr


TOL = 1e-12
SEEDS = (101, 202)
SOURCES = (0, 1, 2)
CUTS = {"primary_8192": 8192, "extended_12000": 12000}
INDEX = Path("predictions/index.json")
BASE = Path("predictions/baselines.npz")
PANEL = Path("metadata/panel.json")
MEASURED = Path("data/blinded/measured.npz")
KEY = Path("data/mapping/key.json")
SEAL = Path("manifests/blind_scores.json")
REPORT = Path("manifests/statistics.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def convert(x):
    if isinstance(x, dict):
        return {k: convert(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [convert(v) for v in x]
    if isinstance(x, np.generic):
        return convert(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def publish(path, data, verify=False):
    """Atomic no-clobber installation and byte-for-byte replay."""
    path = Path(path)
    if not isinstance(data, bytes):
        data = (json.dumps(convert(data), ensure_ascii=False, sort_keys=True,
                           indent=2, allow_nan=False) + '\n').encode()
    if verify or path.exists():
        require(path.read_bytes() == data, f"Existing file differs from reconstruction: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)
    return path


def permutations(first):
    """DP on occupied labels. A row can have the same call as another or no call."""
    n = len(first)
    counts = np.zeros((1 << n, n + 1), dtype=np.int64)
    counts[0, 0] = 1
    for used in range((1 << n) - 1):
        call = first[used.bit_count()]
        for col in range(n):
            bit = 1 << col
            if not used & bit:
                hit = int(col == call)
                counts[used | bit, hit:] += counts[used, :n + 1 - hit]
    return counts[-1].tolist()


def inclusion_exclusion(first):
    """Independent check via counts of subsets of k compatible exact matches."""
    n = len(first)
    subsets = [1] + [0] * n
    for multiplicity in Counter(x for x in first if x is not None).values():
        for k in range(n, 0, -1):
            subsets[k] += subsets[k-1] * multiplicity
    dist = [0] * (n + 1)
    for k in range(n, -1, -1):
        dist[k] = subsets[k] * math.factorial(n-k) - sum(
            math.comb(j, k) * dist[j] for j in range(k + 1, n + 1))
    return dist


def nulls(first):
    observed = sum(i == j for i, j in enumerate(first))
    n = len(first)
    counts = permutations(first)
    require(counts == inclusion_exclusion(first) and sum(counts) == math.factorial(n),
            "Full permutation check failed")
    require(sum(k*c for k, c in enumerate(counts)) ==
            sum(v is not None for v in first) * math.factorial(n - 1),
            "Incorrect randomization expectation")
    within = [0] * (n+1)
    for flips in itertools.product((0, 1), repeat=n//2):
        within[sum(f == (i ^ flips[i//2]) for i, f in enumerate(first))] += 1
    poly = [1]
    for i in range(0, n, 2):
        a, b = first[i:i+2]
        x, y = int(a == i) + int(b == i+1), int(a == i+1) + int(b == i)
        poly = np.convolve(poly, [int(x == j) + int(y == j) for j in range(3)]).tolist()
    require(within == poly and sum(within) == 2**(n//2), "Within-pair permutation check failed")

    def summarize(hist):
        mean = sum(k*c for k, c in enumerate(hist)) / sum(hist)
        return dict(counts=hist, observed=observed, expected=mean,
                    p=sum(hist[observed:]) / sum(hist), difference=observed-mean)

    return summarize(counts), summarize(within)


def rank_row(i, row, drugs):
    """Evaluate one independent ranking. Ties within TOL of the true score use midrank."""
    info = dict(drug=drugs[i], choice=None, top3=[], rank=None, similarity=None,
                competitor=None, competing_similarity=None, margin=None,
                class_correct=None, status="unscorable", in_top3=False)
    if not np.all(np.isfinite(row)):
        return info
    order = np.argsort(-row, kind="stable").tolist()
    j, k = order[:2]
    best_other = k if i == j else j
    low = 1 + np.sum(row - row[i] > TOL)
    high = np.sum(row - row[i] >= -TOL)
    margin = row[j]-row[k]
    info.update(top3=[drugs[x] for x in order[:3]], rank=float(low + high)/2,
                similarity=row[i], competitor=drugs[best_other],
                competing_similarity=row[best_other], margin=margin, in_top3=bool(high <= 3))
    if margin <= TOL:
        info.update(status="ambiguous")
    else:
        info.update(choice=drugs[j], status="correct" if i == j else "incorrect",
                    class_correct=(i//2 == j//2))
    return info


def pair_scores(m, drugs):
    pairs = []
    for i in range(0, len(drugs), 2):
        j = i + 1
        good = m[i, i]+m[j, j]
        swapped = m[i, j]+m[j, i]
        margin = good-swapped
        status = ("missing" if not np.isfinite(margin) else
                  "tie" if abs(margin) <= TOL else "correct" if margin > 0 else "swapped")
        pairs.append(dict(a=drugs[i], b=drugs[j], correct_score=good, swapped_score=swapped,
                          margin=margin, status=status))
    return pairs


def summarize_matrix(m, drugs, exact=True):
    rows = [rank_row(i, row, drugs) for i, row in enumerate(m)]
    ranks = [r["rank"] for r in rows if r["rank"] is not None]
    count = Counter(r["status"] for r in rows)
    first = [drugs.index(r["choice"]) if r["choice"] else None for r in rows]
    classes = sum(r["class_correct"] is True for r in rows)
    result = dict(correct=count["correct"], correct_class=classes,
                  top3=sum(r["in_top3"] for r in rows),
                  median_rank=np.median(ranks) if ranks else None,
                  mrr=sum(1/x for x in ranks)/len(drugs),
                  wrong_within_class=classes-count["correct"],
                  wrong_class=sum(r["class_correct"] is False for r in rows),
                  unscorable=count["unscorable"], ambiguous=count["ambiguous"],
                  choices=[r["choice"] for r in rows], ranks=[r["rank"] for r in rows])
    if exact:
        full, within = nulls(first)
        result.update(matrix=m, rows=rows, pairs=pair_scores(m, drugs),
                      permutation=full, within_class=within)
    return result


def normalized(values, metric):
    x = np.asarray(values, dtype=np.float64)
    if metric == "spearman":
        x = rankdata(x, axis=1, method="average")
    if metric != "cosine":
        x = x - x.mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x / np.linalg.norm(x, axis=1, keepdims=True)


def top_set(x):
    # Genes in a single fixed order, stable positional tie-break at the cutoff.
    indices = np.argsort(-np.abs(x), kind="stable")[:100]
    return {(int(i), int(np.sign(x[i]))) for i in indices if x[i]}


def similarity(x, y, metric="spearman"):
    """No identities or answer key are supplied to this function."""
    m = np.full((len(x), len(y)), np.nan, dtype=np.float64)
    ok = np.isfinite(x).all(axis=1)
    if not ok.any():
        return m
    if metric in {"signed_overlap", "jaccard"}:
        for i in np.flatnonzero(ok):
            u = top_set(x[i])
            for j, v in enumerate(map(top_set, y)):
                if not u or not v:
                    continue
                if metric == "jaccard":
                    m[i,j] = len(u & v) / len(u | v)
                else:
                    m[i,j] = (len(u & v)-len(u & {(g,-s) for g,s in v})) / min(len(u),len(v))
    else:
        m[ok] = normalized(x[ok], metric) @ normalized(y, metric).T
    # No row may be evaluated against fewer than all candidate signatures.
    m[~np.isfinite(m).all(axis=1)] = np.nan
    return m


def aggregate(drugs, arrays, width, sources=SOURCES, seeds=SEEDS):
    x = np.full((len(drugs), width), np.nan)
    counts = []
    for i, drug in enumerate(drugs):
        groups = [[arrays[drug,s,t] for t in seeds if (drug,s,t) in arrays] for s in sources]
        counts.append([len(group) for group in groups])
        if all(groups):
            x[i] = np.mean([np.mean(group, axis=0, dtype=np.float64) for group in groups], axis=0)
    return x, counts


def unique_strings(x):
    return x.ndim == 1 and x.dtype.kind == "U" and all(x) and len(set(x)) == len(x)


def alignment(vocab, genes):
    require(unique_strings(vocab) and unique_strings(genes), "Ambiguous gene identifiers")
    lookup = {name:i for i, name in enumerate(vocab)}
    require(set(genes) <= set(vocab), "Measured gene outside decoder vocabulary")
    return [lookup[g] for g in genes]


def validate_jobs(jobs, drugs):
    expected = set(itertools.product(drugs, SOURCES, SEEDS))
    ids = {j["job_id"] for j in jobs}
    require(len(jobs) == len(ids) == len(expected) and
            {(j["drug"], j["source"], j["seed"]) for j in jobs} == expected,
            "Incomplete, duplicated or non-panel jobs")
    for field in ("raw", "npz"):
        files = [Path(j[field]) for j in jobs if j[field]]
        require(len(files) == len(set(files)) and all(
            not x.is_absolute() and ".." not in x.parts and "pilot" not in x.parts
            for x in files), f"Invalid or duplicate {field} path")
    for j in jobs:
        budget = j["max_new_tokens"]
        require(budget in (None, 8192, 12000), "Unexpected generation budget")
        require(0 <= j["tokens"] <= (budget or 0), "Impossible token count")
        require(not j["natural"] or (j["raw"] and j["tokens"] > 0), "Invalid natural stop")
        if j["qc_pass"]:
            require(j["natural"] and j["npz"], "Invalid QC pass")


def read_inputs():
    panel = load(PANEL)
    drugs = [row["name"] for row in panel]
    require(len(set(drugs)) == len(panel) == 12 and
            all(r["pair"] == i//2+1 for i, r in enumerate(panel)), "Invalid ordered pairs")
    jobs = load(INDEX)
    validate_jobs(jobs, drugs)
    require(digest(MEASURED) == read(MEASURED.with_suffix(".sha256")).strip(),
            "Measured data digest mismatch")
    with np.load(MEASURED) as z:
        genes, ids, y = z["genes"], z["ids"], z["values"].astype(np.float64)
    require(len(ids) == 12 and unique_strings(ids), "Invalid anonymous signatures")
    require(len(genes) >= 1000, "Fewer than 1000 genes. Investigate mapping before scoring.")
    require(y.shape == (12, len(genes)) and np.isfinite(y).all() and
            np.all(np.ptp(y,axis=1) > 0), "Invalid/constant measured signature")
    with np.load(BASE) as z:
        vocab, src, baseline = z["genes"], z["source"], z["baseline"]
    ix = alignment(vocab, genes)
    require(src.shape == baseline.shape == (3, len(vocab)) and
            np.isfinite(src).all() and np.isfinite(baseline).all(), "Invalid source/baseline")
    base = (baseline.astype(np.float64) - src)[:,ix].mean(axis=0)
    files = [INDEX, BASE, PANEL, MEASURED]
    decoded = {}
    residuals = {}
    for j in jobs:
        files += [Path(j[k]) for k in ("npz", "raw") if j[k]]
        if not j["qc_pass"]:
            continue
        with np.load(j["npz"]) as z:
            require(np.array_equal(z["genes"], vocab), "Prediction gene alignment mismatch")
            s = j["source"]
            require(np.array_equal(z["source"], src[s]) and
                    np.array_equal(z["baseline"], baseline[s]), "Incorrect source/baseline")
            for k in ("residual", "change", "expression"):
                require(z[k].shape == vocab.shape and np.isfinite(z[k]).all(),
                        f"Invalid {k} vector")
            np.testing.assert_allclose(z["expression"], baseline[s]+z["residual"], atol=1e-6)
            np.testing.assert_allclose(z["change"], z["expression"]-src[s], atol=1e-6)
            decoded[j["job_id"]] = z["change"][ix].astype(np.float64)
            residuals[j["job_id"]] = z["residual"][ix].astype(np.float64)
    hashes = {str(f): digest(f) for f in files}
    return drugs, jobs, genes, ids.tolist(), y, base, decoded, residuals, hashes


def eligible(job, cutoff):
    return bool(job["qc_pass"] and job["natural"] and job["tokens"] <= cutoff
                and (job["max_new_tokens"] or 0) >= cutoff)


def excluded(job, cutoff):
    if (job["max_new_tokens"] or 0) < cutoff:
        return "context"
    if job["tokens"] > cutoff:
        return "unfinished at checkpoint"
    if eligible(job, cutoff):
        return None
    return (job.get("reason") or job.get("status") or
            ("failed QC" if job["natural"] else "no natural termination"))


def masked(drugs, jobs, genes, ids, y, base, decoded, residuals, cutoff):
    """Build every numerical comparison before opening the identity mapping."""
    g = len(genes)
    selected = {(j["drug"], j["source"], j["seed"]):j for j in jobs if eligible(j, cutoff)}

    def pool(data=decoded, omit=None, **kw):
        entries = {key:data[j["job_id"]] for key,j in selected.items()
                   if not omit or not j[omit]}
        return aggregate(drugs, entries, g, **kw)

    x, counts = pool()
    individual = np.full((len(jobs), g), np.nan)
    for i, j in enumerate(jobs):
        if eligible(j, cutoff):
            individual[i] = decoded[j["job_id"]]
    matrices = dict(spearman=similarity(x,y), baseline=similarity(np.tile(base,(len(drugs),1)),y),
                    individual=similarity(individual,y))
    for metric in ("pearson", "cosine", "signed_overlap", "jaccard"):
        matrices[metric] = similarity(x,y,metric)
    for name in ("duplicates", "contradictions"):
        matrices["exclude_"+name] = similarity(pool(omit=name)[0],y)
    matrices["residual"] = similarity(pool(data=residuals)[0],y)
    for s in SOURCES:
        matrices[f"source_{s}"] = similarity(pool(sources=[s])[0],y)
        matrices[f"omit_source_{s}"] = similarity(pool(sources=[q for q in SOURCES if q!=s])[0],y)
        for t in SEEDS:
            matrices[f"source_{s}_seed_{t}"] = similarity(pool(sources=[s], seeds=[t])[0],y)
    for t in SEEDS:
        matrices[f"seed_{t}"] = similarity(pool(seeds=[t])[0],y)
    return dict(drugs=drugs, ids=ids, job_ids=[j["job_id"] for j in jobs],
                counts=counts, matrices=matrices), x


def blind(inputs, verify):
    drugs, jobs, genes, ids, y, base, decoded, residuals, hashes = inputs
    frozen = {}
    for stage, cutoff in CUTS.items():
        scores, x = masked(*inputs[:-1], cutoff)
        buf = io.BytesIO()
        np.savez(buf, drugs=drugs, genes=genes, predicted=x)
        path = Path("analysis") / stage
        frozen[stage] = scores
        for f in (publish(path/"aggregate.npz", buf.getvalue(), verify),
                  publish(path/"anonymous.json", scores, verify)):
            hashes[str(f)] = digest(f)
    publish(SEAL, hashes, verify)
    check_digests(SEAL)
    return frozen


def check_digests(manifest):
    for path, expected in load(manifest).items():
        require(digest(path) == expected, f"Hash mismatch for {path}")


def reveal_order(drugs, ids, mapping):
    require(set(ids) == set(mapping) and set(mapping.values()) == set(drugs)
            and len(mapping) == len(drugs) == len(ids), "Mapping must be signature -> drug bijection")
    return [[mapping[i] for i in ids].index(d) for d in drugs]


def safe_sum(items):
    items = list(items)
    return None if any(v is None for v in items) else sum(items)


def elapsed(j, cutoff):
    return j.get("seconds_8192") if j["tokens"] > cutoff else j.get("seconds")


def qc_summary(jobs, cutoff):
    complete = [j for j in jobs if (j["max_new_tokens"] or 0) >= cutoff
                and j["natural"] and j["tokens"] <= cutoff]
    passed = sum(eligible(j, cutoff) for j in jobs)
    return dict(planned=len(jobs), context_eligible=sum((j["max_new_tokens"] or 0) >= cutoff
                                                        for j in jobs),
                completed=len(complete), passed=passed, failed=len(complete)-passed,
                incomplete=len(jobs)-len(complete), tokens=sum(min(j["tokens"],cutoff) for j in jobs),
                seconds=safe_sum(elapsed(j, cutoff) for j in jobs),
                duplicates=sum(j["duplicates"] or 0 for j in complete),
                contradictions=sum(j["contradictions"] or 0 for j in complete),
                with_duplicates=sum(bool(j["duplicates"]) for j in complete),
                with_contradictions=sum(bool(j["contradictions"]) for j in complete),
                exclusions=dict(Counter(excluded(j,cutoff) for j in jobs if not eligible(j,cutoff))))


def association(x, y):
    valid = [(a,b) for a,b in zip(x,y) if a is not None and b is not None
             and np.isfinite(a) and np.isfinite(b)]
    rho = None
    if len(valid) >= 3:
        a, b = zip(*valid)
        if len(set(a)) > 1 and len(set(b)) > 1:
            rho = spearmanr(a,b).statistic
    return dict(n=len(valid), rho=rho)


def global_assignment(m, drugs):
    # This alternative is only defined here for a complete square matrix.
    if not np.all(np.isfinite(m)):
        return None
    rows, cols = linear_sum_assignment(m, maximize=True)
    total = m[rows,cols].sum()
    # If multiple optima exist, display one but withhold its accuracy as a unique result.
    tie = False
    for i,j in zip(rows,cols):
        tmp = m.copy()
        tmp[i,j] = -np.inf
        r,c = linear_sum_assignment(tmp, maximize=True)
        if total - tmp[r,c].sum() <= TOL:
            tie = True
            break
    return dict(choices=[drugs[j] for j in cols], total=total, tie=tie,
                correct=None if tie else int(np.sum(rows==cols)))


def evaluate(scores, order, jobs, genes, cutoff):
    drugs = scores["drugs"]
    matrices = {k:v[:,order] for k,v in scores["matrices"].items()}
    m = matrices.pop("spearman")
    result = summarize_matrix(m, drugs)
    for row, counts in zip(result["rows"], scores["counts"]):
        row.update(contributions=counts)
    individual = matrices.pop("individual")
    calls = []
    for j, row in zip(jobs, individual):
        info = rank_row(drugs.index(j["drug"]), row, drugs)
        calls.append(dict(j, eligible=eligible(j,cutoff), exclusion=excluded(j,cutoff),
                          similarity=info["similarity"], rank=info["rank"], choice=info["choice"],
                          analyzed_tokens=min(j["tokens"],cutoff), analyzed_seconds=elapsed(j,cutoff)))
    baseline = summarize_matrix(matrices.pop("baseline"),drugs)
    sensitivity = {}
    for name, alt in matrices.items():
        summary = summarize_matrix(alt,drugs,exact=False)
        common = [(a,b) for a,b in zip(result["choices"],summary["choices"])
                  if a is not None and b is not None]
        summary.update(correct_rank_stability=association(result["ranks"],summary["ranks"]),
                       shared_unique_calls=len(common), unchanged=sum(a==b for a,b in common),
                       row_stability=[association(a,b)["rho"] for a,b in zip(m,alt)])
        sensitivity[name] = summary
    q = qc_summary(jobs,cutoff)
    def cost(n):
        return q["seconds"]/n if n and q["seconds"] is not None else None
    result.update(drugs=drugs, genes=len(genes), cutoff=cutoff, baseline=baseline, qc=q,
                  jobs=calls, sensitivity=sensitivity, global_assignment=global_assignment(m,drugs),
                  seconds_per_usable_drug=cost(len(drugs)-result["unscorable"]),
                  seconds_per_correct=cost(result["correct"]),
                  individual_associations={field:association([j[field] for j in calls],
                                                            [j["similarity"] for j in calls])
                                           for field in ("tokens","seconds","duplicates","contradictions")})
    return result


def compare(primary, extended):
    jobs = extended["jobs"]
    continued = [j for j in jobs if j["tokens"] > 8192]
    late = [j for j in continued if j["natural"]]
    recovered = [j for j in late if j["eligible"]]
    extra = safe_sum(j["seconds"]-j["seconds_8192"]
                     if j.get("seconds") is not None and j.get("seconds_8192") is not None else None
                     for j in continued)
    deltas = {key: extended[key] - primary[key] for key in
              ("correct","correct_class","wrong_within_class","top3","unscorable","ambiguous","mrr")}
    def prevalence(q, key):
        return q[key]/q["completed"] if q["completed"] else None
    def pairs(d):
        return sum(v["status"]=="correct" for v in d["pairs"])
    return dict(additional_completed=len(late), recovered=len(recovered),
                recovered_ids=[j["job_id"] for j in recovered],
                additional_qc_failed=len(late)-len(recovered),
                continued=len(continued), recovery_rate=len(recovered)/len(continued) if continued else None,
                additional_tokens=sum(j["tokens"]-8192 for j in continued), additional_seconds=extra,
                minutes_per_recovered=extra/60/len(recovered) if recovered and extra is not None else None,
                lost_context_eligibility=sum(j["eligible"] and j["max_new_tokens"]==8192
                                             for j in primary["jobs"]),
                delta=deltas, change_pairs_correct=pairs(extended)-pairs(primary),
                prevalence={field:[prevalence(d["qc"],field) for d in (primary,extended)]
                            for field in ("with_duplicates","with_contradictions")})


def independent_check(stage, inputs, order, result):
    """Rebuild aggregates from individual float64 arrays; use SciPy per pair, not matrix code."""
    drugs, jobs, genes, _, y, _, arrays, _, _ = inputs
    with np.load(Path("analysis") / stage / "aggregate.npz") as z:
        aggregate_x = z["predicted"]
        require(np.array_equal(z["genes"], genes) and z["drugs"].tolist()==drugs,
                "Invalid aggregate axes")
    count = 0
    for i,d in enumerate(drugs):
        pools = []
        for s in SOURCES:
            selected = [arrays[j["job_id"]] for j in jobs if j["source"]==s and j["drug"]==d
                        and j["natural"] and j["qc_pass"] and j["tokens"]<=CUTS[stage]
                        and j["max_new_tokens"]>=CUTS[stage]]
            if selected:
                pools.append(sum(selected)/len(selected))
        if len(pools) < 3:
            require(np.isnan(aggregate_x[i]).all() and np.isnan(result["matrix"][i]).all(),
                    "Missing profile was imputed")
            continue
        x = sum(pools)/3
        np.testing.assert_allclose(x,aggregate_x[i],rtol=0,atol=1e-14)
        if not np.ptp(x):
            require(np.isnan(result["matrix"][i]).all(), "Constant row scored")
            continue
        correlations = [spearmanr(x,y[col]).statistic for col in order]
        np.testing.assert_allclose(correlations, result["matrix"][i], atol=TOL,rtol=0)
        count += len(order)
        ranked = sorted(zip(correlations,drugs),reverse=True)
        if ranked[0][0]-ranked[1][0] > 2*TOL:
            require(result["rows"][i]["choice"] == ranked[0][1], "Ranking direction mismatch")
    return count


def main(verify=False):
    if SEAL.exists():
        check_digests(SEAL)
    if REPORT.exists():
        check_digests(REPORT)
    inputs = read_inputs()
    drugs, jobs, genes, ids = inputs[:4]
    frozen = blind(inputs, verify)
    # First access to labels, after all primary and sensitivity matrices and input hashes are saved.
    require(digest(KEY) == read(KEY.with_suffix(".sha256")).strip(), "Key digest mismatch")
    order = reveal_order(drugs, ids, load(KEY))
    outputs = {}
    evidence = {str(SEAL):digest(SEAL), str(KEY):digest(KEY)}
    for stage, cutoff in CUTS.items():
        result = evaluate(frozen[stage],order,jobs,genes,cutoff)
        result["independently_checked_cells"] = independent_check(stage,inputs,order,result)
        outputs[stage] = result
        path = publish(Path("results")/(stage+".json"), result,verify)
        evidence[str(path)] = digest(path)
    path = publish("results/comparison.json", compare(*outputs.values()),verify)
    evidence[str(path)] = digest(path)
    publish(REPORT,evidence,verify)
    check_digests(REPORT)
    for stage,d in outputs.items():
        print(f"{stage}  {d['correct']}/12 correct, {d['correct_class']}/12 class, "
              f"{d['qc']['passed']}/72 usable, {d['independently_checked_cells']} correlations verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["analyze","verify"], nargs="?", default="analyze")
    main(parser.parse_args().action == "verify")
