"""PIE response extraction and computational masking, separate from inference and scoring."""
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import random

import duckdb
import numpy as np

from .metadata_prep import HASH, META, NAMES, SRC, check, freeze, save, sha

MASK_SEED = 20261219
CONTROL_PATH = Path("data/model/controls_sample.json")


def make_key(names):
    check(list(names) == NAMES and len(set(names)) == 12, "Invalid panel or order")
    ids = [f"SIG_{i:03d}" for i in range(1,13)]
    random.Random(MASK_SEED).shuffle(ids)
    key = dict(sorted(zip(ids, names)))
    check(len(key)==len(set(key.values()))==12, "Non-bijective masking")
    return key


def align(vocab, rows, targets):
    """Match unambiguous symbols only. Exclude all copies of duplicates."""
    check(len(set(targets))==len(targets), "Duplicate target")
    universe = [g.upper() for g in vocab]
    freq = Counter(universe)
    data = defaultdict(dict)
    repeated = defaultdict(set)
    for t, symbol, effect in rows:
        check(t in targets, "Unexpected target")
        check(isinstance(symbol,str) and symbol and symbol.strip()==symbol, "Empty or invalid feature")
        g = symbol.upper()
        if g in data[t]:
            repeated[t].add(g)
        data[t][g] = effect
    check(set(data)==set(targets), "Missing measured target")
    common = set.intersection(*(set(data[t])-repeated[t] for t in targets))
    genes = [g for g in universe if freq[g]==1 and g in common]
    check(genes, "No common unambiguous symbols")
    arr = np.asarray([[data[t][g] for g in genes] for t in targets],dtype=np.float64)
    check(np.isfinite(arr).all(), "Nonfinite measured effect. Investigate before scoring.")
    details = dict(vocabulary_size=len(vocab), unique_decoder_genes=sum(v==1 for v in freq.values()),
                   common_measured=len(common), common_in_decoder=len(genes),
                   duplicate_symbols_per_condition={t:len(repeated[t]) for t in targets},
                   measured_symbols_per_condition={t:len(data[t]) for t in targets})
    return np.asarray(genes), arr, details


def main():
    decision = json.loads((META/"decision.json").read_bytes())
    for path, digest in decision["sha256"].items():
        check(sha(path)==digest, f"Metadata lock mismatch: {path}")
    check(sha(SRC/"CVCL_0023.parquet")==HASH["CVCL_0023.parquet"],"PIE reference integrity")
    check(sha(CONTROL_PATH)=="3b8508d709bff931693c7b917a8bee043f42a37cd3e4fe1d0d99ded6516dd935",
          "Decoder controls mismatch")
    panel = json.loads((META/"panel.json").read_bytes())
    key = make_key([entry["name"] for entry in panel])
    targets = [entry["target"] for entry in panel]
    vocab = json.loads(CONTROL_PATH.read_bytes())["tahoe"]["genes"]
    rows = duckdb.sql("""SELECT target,feature,log2_fold_change FROM 'data/source/CVCL_0023.parquet'
                         WHERE target IN (SELECT unnest(?))""",params=[targets]).fetchall()
    genes, matrix, details = align(vocab,rows,targets)
    check(len(genes)>=1000, "Fewer than 1000 genes. Investigate mapping.")
    check(np.all(np.ptp(matrix,axis=1)>0),"Constant signature")
    blinded = matrix[[NAMES.index(key[sig]) for sig in key]]
    for i, name in enumerate(NAMES):
        check(np.array_equal(blinded[list(key.values()).index(name)],matrix[i]), "Masking roundtrip")
    binary = BytesIO()
    np.savez(binary,ids=np.asarray(list(key)),genes=genes,values=blinded)
    dest = Path("data/blinded/measured.npz")
    key_path = Path("data/mapping/key.json")
    save(key_path,key)
    freeze(dest,binary.getvalue())
    for path in (key_path, dest):
        freeze(path.with_suffix(".sha256"), (sha(path)+"\n").encode())
    save(META/"gene_mapping.json",dict(details,mask_seed=MASK_SEED, key_sha256=sha(key_path),
                                       measured_sha256=sha(dest), decision_sha256=sha(META/"decision.json")))
    print("Masked",len(key),"signatures with",len(genes),"common genes")


if __name__=="__main__":
    main()
