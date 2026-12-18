"""Independent PyArrow and pandas check of the masked reference, without the key."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.metadata_prep import HASH, NAMES, SRC, check, sha, save


def audit():
    path = SRC/"CVCL_0023.parquet"
    check(sha(path)==HASH[path.name], "Wrong reference")
    panel = json.loads(Path("metadata/panel.json").read_bytes())
    check([d["name"] for d in panel]==NAMES and {d["concentration"] for d in panel}=={0.5},
          "Wrong panel or concentration")
    targets = [str([(name, 0.5, 'uM')]) for name in NAMES]
    tab = pq.read_table(path, columns=["feature","target","log2_fold_change","target_ncells","ref_ncells"],
                        filters=[("target","in",targets)]).to_pandas()
    tab.feature = tab.feature.str.upper()
    check(not tab.duplicated(["target","feature"]).any(), "Duplicate symbol in deposited table")
    check(set(tab.target)==set(targets) and set(tab.ref_ncells)=={60135}, "Invalid targets or references")
    for compound,target in zip(panel,targets):
        check(set(tab.loc[tab.target==target, "target_ncells"])=={compound["target_ncells"]},
              "Treatment size mismatch")
    pivot = tab.pivot(index="feature",columns="target",values="log2_fold_change").dropna()
    gene_order = pd.Index(json.loads(Path("data/model/controls_sample.json").read_bytes())["tahoe"]["genes"]).str.upper()
    check(gene_order.is_unique, "Duplicated decoder genes")
    common = gene_order.intersection(pivot.index,sort=False)
    ref = pivot.loc[common].to_numpy(dtype=np.float64).T
    # Compare multisets of entire gene-ordered rows. Do not recover labels.
    def digest(rows):
        return sorted(hashlib.sha256(row.astype("<f8").tobytes()).hexdigest() for row in rows)
    masked = Path("data/blinded/measured.npz")
    check(sha(masked)==masked.with_suffix(".sha256").read_text().strip(),"Bad reference checksum")
    with np.load(masked) as z:
        check(z["genes"].tolist()==common.tolist(), "Reference genes missing or reordered")
        check(z["ids"].tolist()==[f"SIG_{i:03d}" for i in range(1,13)], "Wrong anonymous IDs")
        check(digest(z["values"])==digest(ref), "Measured values changed during masking")
    return dict(measured_sha256=sha(masked),genes=len(common),conditions=len(targets),
                values=ref.size,verified_by="Independent PyArrow read and pandas pivot, row multiset equality")


if __name__=="__main__":
    report=audit()
    save("reproducibility/reference_audit.json",report)
    print(report)
