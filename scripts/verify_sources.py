"""Cross-check A549 controls against raw metadata and independently audit prompt inputs.

Run from the root with .venv/bin/python -m scripts.verify_sources after acquisition.
Reads only control and design metadata and local tokenizer/decoder assets.
"""
import hashlib
import json
from pathlib import Path
import random

import duckdb
import numpy as np
from rdkit import Chem
from transformers import AutoTokenizer

from src.cell import Tahoe
from src.metadata_prep import HASH, NAMES, SRC, check, sha, save


def audit_controls(data):
    path = SRC / "obs_metadata.parquet"
    check(sha(path) == HASH[path.name], 'Unexpected observation metadata')
    ids = [p['cell_id'] for p in data.profiles]
    with duckdb.connect(config={'threads': 3}) as con:
        records = con.execute("""
            SELECT BARCODE_SUB_LIB_ID AS cell_id, sample, plate, cell_name, cell_line,
                   drug, pass_filter, gene_count, tscp_count
            FROM read_parquet(?)
            WHERE BARCODE_SUB_LIB_ID IN (?,?,?)
        """, [str(path), *ids]).fetchall()
    check(len(records) == len(ids) and {r[0] for r in records} == set(ids),
          'Control IDs not individually unique in Tahoe')
    for cell_id, _, _, name, cvcl, drug, passed, *_ in records:
        check((name, cvcl, drug, passed) == ('A549', 'CVCL_0023', 'DMSO_TF', 'full'),
              f'Ineligible control metadata for {cell_id}')
    linked = {r[0]: dict(sample=r[1], plate=r[2], cell_name=r[3], accession=r[4],
                          drug=r[5], pass_filter=r[6], raw_gene_count=r[7],
                          raw_transcript_count=r[8]) for r in records}
    return [dict(**p, obs=linked[p['cell_id']]) for p in data.profiles]


def audit_prompts(data):
    panel = json.loads(Path('metadata/panel.json').read_text())
    pilot = json.loads(Path('metadata/pilot.json').read_text())
    check([d['name'] for d in panel] == NAMES and pilot['name'] not in NAMES, 'Panel mismatch')
    tokenizer = AutoTokenizer.from_pretrained('data/model', local_files_only=True)
    controls = json.loads(Path('data/model/controls_sample.json').read_bytes())['tahoe']
    delta = json.loads(Path('data/model/decoders/tahoe/mean_delta_global.json').read_bytes())
    # PREAMBLE SHA256 from the independent Google demo at revision
    # 328fef021e6f56f780da3a6f27a67b7c7a2c3d1d in spaces/google/cellgemma/engine.py.
    preamble = data.preamble
    check(hashlib.sha256(preamble.encode()).hexdigest() ==
          '193d290ba02944290676631880666bfeffee7e72fe67170efc145a5e7c151ec9',
          'Google demo preamble mismatch')
    manifest = json.loads(Path('manifests/experiment.json').read_text())
    check(data.profiles == manifest['profiles'], 'Changed source profiles')
    expected_order = [(name, i, seed) for name in NAMES for i in range(3) for seed in [101, 202]]
    random.Random(20261218).shuffle(expected_order)
    check([(j['drug'], j['source'], j['seed']) for j in manifest['jobs']] == expected_order,
          'Incorrect job schedule')
    check([(j['drug'], j['source'], j['seed']) for j in manifest['pilots']] ==
          [(pilot['name'], 0, 42)] * 2, 'Incorrect pilot schedule')
    checks = []
    for drug in panel + [pilot]:
        check(drug['drug'] == drug['name'] and drug['concentration'] == 0.5,
              'Unexpected drug spelling or concentration')
        profiles = [0] if drug is pilot else range(3)
        for i in profiles:
            p = data.prompt(i, drug['name'], drug['smiles'], drug['concentration'])
            mol = Chem.MolFromSmiles(p.split('Drug SMILES: ')[1].splitlines()[0])
            check(Chem.MolToInchiKey(mol) == drug['deposited_inchikey'], 'Chemical mismatch')
            cell = controls['cells'][i]
            genes = controls['genes']
            b = np.maximum(0, np.add(cell['expression'], [delta[g] for g in genes], dtype=np.float32))
            top = ' '.join([genes[j] for j in np.argsort(b)[::-1] if b[j] > 0][:1000])
            expected = (
                f"<bos><|turn>user\n{preamble}\n\nDrug name: {drug['drug']}\n"
                f"Drug SMILES: {Chem.MolToSmiles(Chem.MolFromSmiles(drug['smiles']))}\n"
                f"Concentration: 0.5 uM\n\nSource: {cell['prompt_sentence']}\n\n"
                f"Mean Global prediction: {top}\nTarget: <turn|>\n<|turn>model\n"
            )
            check(p == expected, 'Original prompt mismatch')
            ids = tokenizer.encode(p, add_special_tokens=False)
            check(tokenizer.decode(ids) == p and ids.count(2) == 1, 'Tokenizer mismatch')
            runs = manifest['pilots'] if drug is pilot else manifest['jobs']
            for run in runs:
                if run['drug'] != drug['name'] or run['source'] != i:
                    continue
                path = Path(run['prompt'])
                check(sha(path) == run['prompt_hash'], 'Prompt checksum mismatch')
                check(json.loads(path.read_bytes()) == {'text': expected, 'ids': ids},
                      f"Invalid prompt for {run['job_id']}")
                check(len(ids) == run['input_tokens'] and run['max_new_tokens'] == 12000
                      and run['concentration'] == 0.5 and run['compound_id'] == drug['id'],
                      f"Invalid generation request for {run['job_id']}")
            checks.append(dict(drug=drug['name'], profile=i, pilot=drug is pilot,
                               prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
                               tokens=len(ids), available=16384-len(ids),
                               allows_12000=len(ids) <= 4384))
    return checks


if __name__ == '__main__':
    data = Tahoe()
    prompts = audit_prompts(data)
    controls = audit_controls(data)
    report = dict(controls=controls, prompt_inputs=prompts,
                  full_budget_panel_jobs=2 * sum(r['allows_12000'] for r in prompts if not r['pilot']))
    save('reproducibility/source_audit.json', report)
    print(f"Verified {len(controls)} A549 controls and {len(prompts)} distinct prompts. "
          f"{report['full_budget_panel_jobs']}/72 panel jobs support the extended budget.")
