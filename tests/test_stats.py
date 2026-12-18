"""Small algebraic fixtures only. No study predictions, treatment data or true mapping."""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from src import statistics_pipeline as sp


def test_dp_exhaustive_on_small_panels():
    for calls in itertools.product([None, 0, 1, 2, 3], repeat=4):
        hist = [0]*5
        for perm in itertools.permutations(range(4)):
            hist[sum(a==b for a,b in zip(calls,perm))] += 1
        assert sp.permutations(calls) == hist == sp.inclusion_exclusion(calls)


def test_all_labels_agree():
    full, paired = sp.nulls(list(range(12)))
    assert full["p"] == 1/math.factorial(12)
    assert sum(full["counts"]) == 479001600
    assert full["counts"][11] == 0
    assert full["expected"] == 1
    assert paired["expected"] == 6 and paired["p"] == 1/64
    assert paired["counts"][::2] == [math.comb(6,k) for k in range(7)]


def test_single_candidate_and_no_calls():
    full, paired = sp.nulls([5]*12)
    assert full["counts"][1] == math.factorial(12)
    assert paired["counts"][1] == 64
    full, paired = sp.nulls([None]*11+[11])
    assert full["expected"] == 1/12 and full["p"] == 1/12
    assert paired["counts"][:2] == [32,32]
    full, paired = sp.nulls([None]*12)
    assert full["expected"] == 0 and full["p"] == 1 and paired["counts"][0] == 64


def test_scoring_ties_identity_constant_nonfinite():
    x = np.array([[1,1,2,4,0],[4,2,1,1,0],[1]*5,[0,1,2,3,np.nan]])
    y = x[:2][::-1]
    result = sp.similarity(x,y)
    assert np.isnan(result[2:]).all()
    for i, j in itertools.product(range(2),repeat=2):
        assert result[i,j] == pytest.approx(spearmanr(x[i],y[j]).statistic, abs=1e-14)
    assert sp.similarity(x,y,"jaccard")[0,1] == 1
    assert sp.similarity(x,-y,"signed_overlap")[0,1] == -1


def test_gene_correspondence():
    v = np.array(list("AXBC"))
    assert sp.alignment(v,np.array(list("BA"))) == [2,0]
    for g in ("ABBA","Z"):
        with pytest.raises(ValueError):
            sp.alignment(v, np.array(list(g)))
    with pytest.raises(ValueError):
        sp.alignment(np.array(list("ABBA")), v)


def test_no_profile_imputation_or_seed_weighting():
    inputs = {("A",0,101):[1,2], ("A",1,101):[4,5], ("A",2,101):[8,9], ("A",2,202):[0,1],
              ("B",1,101):[1,2], ("B",2,202):[9,9]}
    x, counts = sp.aggregate(["A","B"],inputs,2)
    assert counts == [[1,1,2],[0,1,1]]
    np.testing.assert_array_equal(x[0],[3,4])
    assert np.isnan(x[1]).all()


def test_mask_direction_and_bijection():
    drugs = list("ABCD")
    ids = list("wxyz")
    assert sp.reveal_order(drugs,ids,dict(zip(ids,"BCDA"))) == [3,0,1,2]
    with pytest.raises(ValueError):
        sp.reveal_order(drugs,ids,dict(zip(drugs,ids)))
    with pytest.raises(ValueError):
        sp.reveal_order(drugs,ids,dict(zip(ids,"BBDA")))


def test_independent_ranking_tolerance_and_fixed_denominator():
    m = np.array([[0,1,0,-1],[0.2,0.2+5e-13,0,0],[1,1,1,1],[np.nan]*4])
    r = sp.summarize_matrix(m,list("ABCD"))
    assert r["choices"] == ["B",None,None,None]
    assert r["correct"] == 0 and r["correct_class"] == 1 and r["wrong_within_class"] == 1
    assert r["ambiguous"] == 2 and r["unscorable"] == 1
    assert r["top3"] == 2 and r["ranks"] == [2.5,1.5,2.5,None]
    assert r["mrr"] == pytest.approx((1/2.5+1/1.5+1/2.5)/4)
    assert r["pairs"][0]["status"] == "swapped" and r["pairs"][1]["status"] == "missing"
    assert sp.global_assignment(m, list("ABCD")) is None
    assert sp.global_assignment(np.ones((4,4)),list("ABCD"))["tie"]
    assert sp.global_assignment(np.eye(4),list("ABCD"))["correct"] == 4


def test_drug_independent_baseline():
    drugs = list("ABCDEFGHIJKL")
    shared = np.arange(12.0)
    result = sp.summarize_matrix(np.tile(shared,(12,1)),drugs)
    assert result["correct"] == 1 and result["correct_class"] == 2
    assert all(pair["status"]=="tie" for pair in result["pairs"])
    assert result["permutation"]["p"] == 1


@pytest.mark.parametrize("tokens,natural,qc,budget,a,b",[
    (8192,True,True,12000,True,True), (8192,True,True,8192,True,False),
    (8193,True,True,12000,False,True), (12000,True,True,12000,False,True),
    (12000,False,False,12000,False,False), (8191,True,False,12000,False,False),
    (0,False,False,None,False,False)])
def test_boundaries(tokens,natural,qc,budget,a,b):
    j = dict(tokens=tokens,natural=natural,qc_pass=qc,max_new_tokens=budget)
    assert sp.eligible(j,8192) is a and sp.eligible(j,12000) is b


def test_atomic_immutable(tmp_path):
    p = tmp_path/"x.json"
    sp.publish(p,dict(x=1))
    stat = p.stat()
    sp.publish(p,dict(x=1))
    assert p.stat().st_mtime_ns == stat.st_mtime_ns
    with pytest.raises(ValueError):
        sp.publish(p,dict(x=0))
    with pytest.raises(FileNotFoundError):
        sp.publish(tmp_path/"missing",b"",verify=True)


def test_end_to_end_algebraic_fixture(tmp_path,monkeypatch):
    # Pure algebraic identity test using orthogonal Walsh vectors and symbolic labels.
    # Deliberately isolated, with no inference and no files in the study tree.
    monkeypatch.chdir(tmp_path)
    for p in (sp.PANEL, sp.INDEX, sp.BASE, sp.MEASURED, sp.KEY, Path("raw/unit")):
        p.parent.mkdir(parents=True,exist_ok=True)
    names = list("ABCDEFGHIJKL")
    ids = list("abcdefghijkl")
    genes = np.arange(1024).astype(str)
    bases = np.zeros((3,1024))
    np.savez(sp.BASE, genes=genes, source=bases, baseline=bases)
    x = np.array([[(-1)**((i & k).bit_count()) for k in range(1024)] for i in range(1,13)])
    np.savez(sp.MEASURED, genes=genes[::-1], ids=ids, values=np.roll(x[:,::-1],2,axis=0))
    sp.publish(sp.PANEL,[dict(name=d,pair=i//2+1) for i,d in enumerate(names)])
    sp.publish(sp.KEY,dict(zip(ids,np.roll(names,2))))
    for p in (sp.MEASURED, sp.KEY):
        p.with_suffix(".sha256").write_text(sp.digest(p))
    jobs = []
    for i,(d,s,t) in enumerate(itertools.product(names, sp.SOURCES, sp.SEEDS)):
        v = x[names.index(d)]
        p = f"raw/{i}.npz"
        raw = f"raw/{i}.txt"
        np.savez(p, genes=genes, baseline=bases[s], source=bases[s], residual=v, expression=v, change=v)
        Path(raw).write_text("algebraic test only")
        jobs.append(dict(drug=d,source=s,seed=t,job_id=str(i),npz=p,raw=raw,natural=True,
                         tokens=12000 if i<2 else 8192, qc_pass=True,max_new_tokens=12000,
                         duplicates=0,contradictions=0,seconds=3,seconds_8192=2 if i<2 else 3))
    sp.publish(sp.INDEX,jobs[:-1])
    with pytest.raises(ValueError):
        sp.main()
    assert not sp.SEAL.exists()
    sp.INDEX.unlink()
    sp.publish(sp.INDEX,jobs)
    original_load = sp.load
    def guard(p):
        if p == sp.KEY:
            assert sp.SEAL.exists()
            assert len([name for name in original_load(sp.SEAL) if name.endswith("/anonymous.json")]) == 2
        return original_load(p)
    monkeypatch.setattr(sp,"load",guard)
    sp.main()
    sp.main(verify=True)
    assert sp.load("results/primary_8192.json")["correct"] == 11
    assert sp.load("results/extended_12000.json")["independently_checked_cells"] == 144
    delta = sp.load("results/comparison.json")
    assert delta["recovered"] == 2 and delta["additional_seconds"] == 2
    Path(raw).write_text("changed")
    with pytest.raises(ValueError,match="Hash mismatch"):
        sp.main()
