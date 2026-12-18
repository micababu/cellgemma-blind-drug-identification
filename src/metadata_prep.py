"""Reconcile Tahoe with PIE at metadata level before admitting any effect values."""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import duckdb
import pyarrow.parquet as pq
from rdkit import Chem

SRC = Path("data/source")
META = Path("metadata")
TAHOE = "tahoebio/Tahoe-100M"
PIE = "arcinstitute/PIE_tahoe100m"
REVS = {TAHOE:"349e2a55f5538a3e73b32a06c6bdd8e9e87011e8",
        PIE:"0d5089a2b4f13239383f135ef8e2db2462a00808"}
HASH = {
    "drug_metadata.parquet":"7a04c7a6611e74c92253163b994ff0a47191928ee7511f1c2ca508cee0e79f28",
    "sample_metadata.parquet":"33167f0ce28cff8357c503cda67d1c7fea200bff6918ee1de3c4f3549175b9d3",
    "cell_line_metadata.parquet":"67641f5bdd3fb077978ff1fec4d0d617490674bcd42850515ae3997194c29d4d",
    "obs_metadata.parquet":"e51b24f3666f5f433c59ff01dd6fa33934627091455e89d929f2c1ddc87401fe",
    "CVCL_0023.parquet":"8cfa4d2430761c47e0b0088ee9645186bd7195dd9af18082432b2d298fffa967",
    "PIE.md":"cba8e5e6c02372a1eb4d2a2bbd38b3e6a2432fd06980baa5b5ddd60cadb3002b",
}
NAMES = ("Bortezomib Ixazomib Trametinib Binimetinib Dabrafenib Encorafenib "
         "Capivasertib Ipatasertib AZD-8055 Sapanisertib Pemigatinib Futibatinib").split()
GROUPS = ["Proteasome", "MEK", "BRAF", "AKT", "mTOR kinase", "FGFR"]
ACTIONS = ["Reversible proteasome inhibition", "Proteasome inhibition, active boronic acid",
           "MEK1/2 inhibition", "MEK1/2 inhibition", "BRAF inhibition", "RAF inhibition including BRAF",
           "AKT inhibition", "AKT inhibition", "mTORC1/2 kinase inhibition", "mTORC1/2 kinase inhibition",
           "FGFR1/2/3 inhibition", "Irreversible FGFR inhibition"]
NCI = "https://www.cancer.gov/publications/dictionaries/cancer-drug/def/"
SOURCES = {"Ixazomib":"https://www.ebi.ac.uk/chebi/searchId.do?chebiId=CHEBI:90942",
           "AZD-8055":"https://www.ebi.ac.uk/chebi/searchId.do?chebiId=CHEBI:91329",
           "Trametinib":NCI + "trametinib-dimethyl-sulfoxide"}
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/"
CONTROL = "[('DMSO_TF', 0.0, 'uM')]"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(path, payload):
    """Atomic no-clobber publication, accepting identical content only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as t:
        t.write(payload)
        t.flush()
        os.fsync(t.fileno())
    try:
        try:
            os.link(t.name, path)
        except FileExistsError:
            check(path.read_bytes() == payload, f"Changed artifact: {path}")
    finally:
        Path(t.name).unlink()


def save(path, obj):
    freeze(path, (json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode())


def download(path, url, expected=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "4", "-o", str(tmp), url], check=True)
        check(not expected or sha(tmp)==expected, f"Bad download: {path}")
        tmp.rename(path)
    digest = sha(path)
    check(not expected or digest == expected, f"Bad digest: {path}")
    return dict(url=url, file=str(path), bytes=path.stat().st_size, sha256=digest,
                acquired_utc=dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC).isoformat())


def acquire():
    records = []
    for name, h in HASH.items():
        repo, src = TAHOE, "metadata/" + name
        if name == "CVCL_0023.parquet":
            repo, src = PIE, "de/" + name
        if name == "PIE.md":
            repo, src = PIE, "README.md"
        url = f"https://huggingface.co/datasets/{repo}/resolve/{REVS[repo]}/{src}"
        records.append(dict(download(SRC / name, url, h), repo=repo, revision=REVS[repo],
                            license="CC0-1.0" if repo==TAHOE else "unspecified"))
    return records


def pubchem(identifier, records):
    path = SRC / "pubchem" / f"{identifier}-property.json"
    kind = "cid" if str(identifier).isdecimal() else "name"
    url = f"{PUG}{kind}/{identifier}/property/Title,InChIKey,SMILES/JSON"
    records.append(download(path, url))
    [record] = json.loads(path.read_bytes())["PropertyTable"]["Properties"]
    check(Chem.MolToInchiKey(Chem.MolFromSmiles(record["SMILES"])) == record["InChIKey"],
          f"Invalid PubChem record: {identifier}")
    return record


def chemistry(d, records):
    name, cid, smiles = d["drug"], int(d["pubchem_cid"]), d["canonical_smiles"]
    by_name = pubchem(name, records)
    key = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))
    check(key[:14] == by_name["InChIKey"][:14], f"Molecular mismatch: {name}")
    by_id = by_name
    if cid != by_name["CID"]:
        # Pilot 4EGI-1 has different E/Z records in PubChem. No isomer is added.
        check(name=="4EGI-1" and cid==5717952 and by_name["CID"]==6911989, "Unexpected CID")
        by_id = pubchem(cid, records)
        check(cid==by_id["CID"] and key[:14]==by_id["InChIKey"][:14], "Bad pilot connectivity")
    check(Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False) ==
          Chem.MolToSmiles(Chem.MolFromSmiles(by_id["SMILES"]), isomericSmiles=False),
          "Connectivity mismatch")
    return dict(name=name, drug=name, id=f"CID{cid}", pubchem_cid=cid,
                pubchem_url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
                smiles=smiles, deposited_inchikey=key, pubchem_inchikey=by_id["InChIKey"],
                lookup_cid=by_name["CID"], identity="full InChIKey" if key==by_id["InChIKey"]
                else "connectivity only, stereo unspecified in Tahoe SMILES",
                tahoe_targets=d["targets"])


def select_dose(conditions):
    common = set.intersection(*(set(conditions[n]) for n in NAMES))
    eligible = {}
    for c in sorted(common):
        plates = set.intersection(*(set(conditions[n][c]["plates"]) for n in NAMES))
        if c > 0 and len(plates)==1:
            eligible[c] = plates.pop()
    check(eligible, "No common unambiguous plate")
    choice = sorted(eligible)[1] if len(eligible)==3 else (
        0.05 if eligible.get(0.05)=="plate1" else min(eligible))
    return choice, eligible[choice], eligible


def treatment_metadata():
    cell = pq.read_table(SRC / "cell_line_metadata.parquet").to_pylist()
    check({d["Cell_ID_Cellosaur"] for d in cell if d["cell_name"]=="A549"}=={"CVCL_0023"},
          "Incorrect cell line")
    samples = pq.read_table(SRC / "sample_metadata.parquet").to_pylist()
    drugs = pq.read_table(SRC / "drug_metadata.parquet").to_pylist()
    targets = duckdb.sql("""SELECT DISTINCT target, target_ncells, ref_ncells
                            FROM 'data/source/CVCL_0023.parquet'""").fetchall()
    counts = {t:(n,c) for t,n,c in targets}
    check(len(counts)==len(targets), "Inconsistent PIE counts")
    conditions = defaultdict(dict)
    for s in samples:
        t = s["drugname_drugconc"]
        if t not in counts:
            continue
        [(name, dose, unit)] = ast.literal_eval(t)
        if name != s["drug"] or unit != "uM" or dose<=0 or min(counts[t])<=0:
            continue
        row = conditions[name].setdefault(dose,dict(target=t,plates=[],samples=[],
            target_ncells=counts[t][0],ref_ncells=counts[t][1]))
        check(row["target"]==t, "Ambiguous target")
        row["plates"].append(s["plate"])
        row["samples"].append(s["sample"])
    dose, plate, eligible = select_dose(conditions)
    table = {d["drug"]: d for d in drugs}
    check(len(table)==len(drugs), "Duplicate Tahoe drug name")
    pilot = next(n for n in sorted(conditions,key=str.casefold)
                 if n not in NAMES and dose in conditions[n] and conditions[n][dose]["plates"]==[plate]
                 and n in table and table[n]["canonical_smiles"]
                 and Chem.MolFromSmiles(table[n]["canonical_smiles"]) is not None)
    return table, conditions, (dose,plate,eligible), pilot


def build_panel(records):
    drugs, conditions, choice, pilot = treatment_metadata()
    dose,plate,eligible = choice
    panel = []
    for i,name in enumerate(NAMES+[pilot]):
        row = dict(chemistry(drugs[name],records), concentration=dose, plate=plate,
                   **conditions[name][dose])
        if i<12:
            row.update(pair=i//2+1,group=GROUPS[i//2],mechanism=ACTIONS[i],
                       target_reference=SOURCES.get(name,NCI+name.lower()))
        panel.append(row)
    check(len({d["id"] for d in panel})==13, "Repeated compound")
    save(META/"panel.json",panel[:12])
    save(META/"pilot.json",panel[-1])
    save(META/"conditions.json",dict(eligible=eligible, concentration_um=dose, common_plate=plate,
         by_name={name:conditions[name] for name in NAMES + [pilot]}))
    return panel,conditions


def reconcile(panel,conditions):
    # This file spans the entire dataset but only metadata columns are read.
    rows = duckdb.sql("""SELECT drugname_drugconc, plate, sample, count(*) FROM
        'data/source/obs_metadata.parquet'
        WHERE cell_line='CVCL_0023' AND cell_name='A549' AND pass_filter='full'
        GROUP BY 1,2,3 ORDER BY 1,2,3""").fetchall()
    by_target = defaultdict(list)
    for t,p,s,n in rows:
        by_target[t].append(dict(plate=p,sample=s,n=n))
    ref_count = sum(r['n'] for r in by_target[CONTROL])
    by_plate = defaultdict(int)
    for r in by_target[CONTROL]:
        by_plate[r['plate']] += r['n']
    results = {}
    for member in panel:
        for dose, entry in conditions[member['name']].items():
            t = entry['target']
            observations = by_target[t]
            check(ref_count == entry['ref_ncells'], f"Control count mismatch: {t}")
            check(sum(r['n'] for r in observations) == entry['target_ncells'], f"Count mismatch: {t}")
            check(set(zip(entry['plates'],entry['samples'])) ==
                  {(r['plate'],r['sample']) for r in observations}, f"Sample mismatch: {t}")
            results[t] = observations
    return dict(control=CONTROL, controls_by_plate=by_plate, total_controls=ref_count,
                control_samples=by_target[CONTROL], treatment_samples=results)


def main():
    records = acquire()
    panel,conditions = build_panel(records)
    counts = reconcile(panel,conditions)
    save(META/"sample_counts.json",counts)
    # Acquisition times are specific to the local download. Allow reuse of a
    # published manifest with different timestamps only if hashes agree.
    dest = META/"dataset_files.json"
    if dest.exists():
        without_time = lambda seq: [{k:v for k,v in x.items() if k!='acquired_utc'} for x in seq]
        check(without_time(records)==without_time(json.loads(dest.read_bytes())),
              "Source record changed. Review before running.")
    else:
        save(dest,records)
    decision = dict(utc=dt.datetime.now(dt.UTC).isoformat(),
        sha256={str(path):sha(path) for path in [META/x for x in [
          "eligibility.md","panel.json","pilot.json","conditions.json","sample_counts.json","dataset_files.json"]]})
    locked = META/"decision.json"
    if locked.exists():
        decision["utc"]=json.loads(locked.read_bytes())["utc"]
    save(locked,decision)
    print("Metadata verified.",panel[0]['concentration'],"µM",panel[0]['plate'],
          "DMSO controls",counts["total_controls"],"pilot",panel[-1]['name'])


if __name__=="__main__":
    main()
