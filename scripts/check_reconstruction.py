"""Recompute completed jobs using a second parser and NumPy float64 decoder.
No generator, treatment data, or answer key is used. Study estimates stay float32.
"""
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np
from safetensors.numpy import load_file
from transformers import AutoTokenizer
from src.metadata_prep import check, save, sha


def read(path):
    return json.loads(Path(path).read_bytes())


def parse(text, index):
    valid, bad, unknown = [], [], []
    for token in text.split():
        if re.fullmatch('[+-][0-9A-Za-z][0-9A-Za-z.-]*', token) is None:
            bad.append(token)
        elif token[1:].upper() in index:
            valid.append(token.upper())
        else:
            unknown.append(token)
    counts = Counter(valid)
    conflicted = {x[1:] for x in counts if x[0] == '+' and '-' + x[1:] in counts}
    clean = [x for x in counts if x[1:] not in conflicted]
    return clean, len(valid)-len(counts), sorted(conflicted), bad, unknown


def reference(clean, index, baseline, w):
    rows, indices = [], []
    ups = sum(token[0] == '+' for token in clean)
    dns = len(clean) - ups
    ranks = Counter()
    for token in clean:
        gene = index[token[1:]]
        sign = token[0]
        rows.append([int(sign == '+'), ranks[sign], ups, dns] + [0]*7 + [1, baseline[gene]])
        ranks[sign] += 1
        indices.append(gene)
    # Independent evaluation in emission order, rather than grouped by sign.
    x = np.asarray(rows, dtype=np.float64)
    x = (x - w['bn0.running_mean']) / np.sqrt(w['bn0.running_var'] + 1e-5)
    x = x * w['bn0.weight'] + w['bn0.bias']
    for i in [1, 3, 5, 7]:
        x = x @ w[f'mlp.{i}.weight'].T + w[f'mlp.{i}.bias']
        if i < 7:
            x = np.maximum(0, x)
    raw = x.ravel()
    neg = raw <= 0
    b = baseline[indices].astype('float64')[neg] + np.where(raw[neg] < 0, 1e-6, -1e-6)
    raw[neg] = b * np.expm1(np.minimum(raw[neg] / b, 88))
    residual = np.zeros(len(baseline), dtype='float64')
    residual[indices] = raw + 1e-6
    return residual


def main():
    root = Path('data/model')
    path = root / 'decoders/tahoe'
    controls = read(root / 'controls_sample.json')['tahoe']
    genes = [x.upper() for x in controls['genes']]
    index = {x:i for i,x in enumerate(genes)}
    mean = read(path / 'mean_delta_global.json')
    shift = np.array([mean[g] for g in genes], dtype=np.float32)
    weights = {k:v.astype('float64') for k,v in load_file(path/'model.safetensors').items()}
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    records = read('pilot/summary.json')['pilot_jobs'] + read('predictions/index.json')
    plan = read('manifests/experiment.json')
    jobs = {j['job_id']:j for j in plan['pilots'] + plan['jobs']}
    check(len(records) == len(jobs) == 74 and {r['job_id'] for r in records} == set(jobs),
          'Expected two pilots and all panel jobs')
    audits = []
    for rec in records:
        name = rec['job_id']
        job = jobs[name]
        check(all(rec[k] == v for k,v in job.items()), f'Identity mismatch {name}')
        parent = Path('pilot' if name.startswith('pilot-') else 'predictions')
        report = dict(job_id=name, qc_pass=rec['qc_pass'], reason=rec['reason'])
        audits.append(report)
        if not rec['raw']:
            check(not rec['qc_pass'] and not rec['npz'] and
                  (job['max_new_tokens'] is None or (parent / f'{name}.failure').exists()),
                  f'Missing output {name}')
            continue
        check(sha(rec['raw']) == rec['raw_sha256'], f'Raw hash mismatch {name}')
        raw = read(rec['raw'])
        ids = raw['ids']
        check(0 < len(ids) == rec['tokens'] <= job['max_new_tokens'] and
              not set(ids[:-1]).intersection([1, 106]), f'Token length or stop mismatch {name}')
        natural = ids[-1] in (1, 106)
        check(natural == raw['natural'] == rec['natural'] and
              raw['parameters'].get('forced_eos_token_id') is None, f'Stop mismatch {name}')
        text = tok.decode(ids, skip_special_tokens=True).strip()
        check(raw['text'] == text, f'Text mismatch {name}')
        qc = read(parent / f'{name}.qc.json')
        clean, dup, conflicts, malformed, unknown = parse(text, index)
        check((clean, dup, conflicts, malformed, unknown) ==
              (qc['cleaned'], qc['duplicates'], qc['contradictory_genes'],
               qc['malformed'], qc['unknown']), f'Cleaning mismatch {name}')
        check(len(conflicts) == rec['contradictions'] and dup == rec['duplicates']
              and qc['pass'] == rec['qc_pass'], f'QC mismatch {name}')
        if not (natural and clean):
            check(not rec['qc_pass'] and not rec['npz'], f'Ineligible reconstruction {name}')
            continue
        check(rec['qc_pass'] and rec['npz'], f'Decoder failure requires review {name}')
        source = np.asarray(controls['cells'][rec['source']]['expression'], dtype=np.float32)
        baseline = np.maximum(0, source + shift)
        ref = reference(clean, index, baseline, weights)
        with np.load(rec['npz'], allow_pickle=False) as arrays:
            for field, value in [('genes',genes), ('source',source),
                                 ('baseline',baseline), ('mean_shift',shift)]:
                np.testing.assert_array_equal(arrays[field], value, err_msg=name)
            residual = arrays['residual']
            np.testing.assert_array_equal(arrays['expression'], baseline + residual, err_msg=name)
            np.testing.assert_array_equal(arrays['change'], arrays['expression'] - source, err_msg=name)
            np.testing.assert_allclose(residual, ref, rtol=2e-5, atol=3e-6, err_msg=name,
                                       equal_nan=False)
            report['max_abs_residual_error'] = float(np.max(np.abs(residual - ref)))
    save('reproducibility/reconstruction.json', audits)
    print(f"Checked {len(audits)} records, including {sum(a['qc_pass'] for a in audits)} decoded vectors.")


if __name__ == '__main__':
    main()
