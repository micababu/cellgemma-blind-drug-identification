"""Integrity audit. Only reads study results after both scoring manifests exist.

Run from the study root using .venv/bin/python -m scripts.release_check.
Use --preflight for a disjoint, metadata-only check before generation.
No model forward passes, network access or changes to study results.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import tempfile

MODEL = '6212145e0131d3744171739ea5232afc6aaa7c76'
TAHOE = '349e2a55f5538a3e73b32a06c6bdd8e9e87011e8'
PIE = '0d5089a2b4f13239383f135ef8e2db2462a00808'
PARAMS = dict(do_sample=True, temperature=0.7, top_p=0.95, top_k=64,
              num_beams=1, use_cache=True, min_length=0, min_new_tokens=0,
              forced_eos_token_id=None, eos_token_id=[1, 106], bos_token_id=2,
              pad_token_id=0, return_dict_in_generate=False)
STAGES = [('primary_8192',8192), ('extended_12000',12000)]
PLAN = Path('manifests/experiment.json')
PANEL = 'Bortezomib Ixazomib Trametinib Binimetinib Dabrafenib Encorafenib Capivasertib Ipatasertib AZD-8055 Sapanisertib Pemigatinib Futibatinib'.split()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check_files(items):
    for path, expected in items.items():
        p = Path(path)
        need(not p.is_absolute() and '..' not in p.parts, 'Nonlocal manifest path')
        need(digest(p)==expected, f'Digest mismatch for {p}')


def run(*args):
    subprocess.run([sys.executable,'-m',*args],check=True,
                   env={**os.environ,'HF_HUB_OFFLINE':'1'})


def source_inputs(plan):
    check_files(plan['assets'])
    need(plan['revision']==MODEL and plan['params']==PARAMS, 'Changed generation parameters')
    need((plan['device'],plan['precision'],plan['attention'],plan['context'])==
         ('mps','bfloat16','eager',16384),'Runtime plan')
    need(platform.python_version()==plan['python'] and platform.machine()=='arm64','Python or machine')
    hardware=Path('environment/hardware.txt').read_text()
    # A fresh execution must record its own Apple Silicon hardware.
    for marker in ('Chipset Model: Apple', 'hw.memsize:', 'arm64', 'torch.bfloat16'):
        need(marker in hardware,f'Missing hardware evidence {marker}')
    packages=Path('environment/packages.txt').read_text().splitlines()
    for line in packages:
        name,v=line.split('==')
        need(version(name)==v, f'Changed dependency {name}')
    for name in ['torch','transformers']:
        need(plan[name]==version(name),f'Environment mismatch {name}')
    panel=read('metadata/panel.json')
    need([r['name'] for r in panel]==PANEL and len({r['id'] for r in panel})==12,
         'Incorrect panel or repeated identity')
    need(all(r['pair']==i//2+1 and r['deposited_inchikey'][:14]==r['pubchem_inchikey'][:14]
             and r['concentration']==0.5 and 'plate2' in r['plates'] for i,r in enumerate(panel)),
         'Compound identity, group or dose mismatch')
    design=list(itertools.product(PANEL,range(3),[101,202]))
    random.Random(20261218).shuffle(design)
    entries=plan['pilots']+plan['jobs']
    need([(j['drug'],j['source'],j['seed']) for j in entries]==[('4EGI-1',0,42)]*2+design and
         len({j['job_id'] for j in entries})==74,'Schedule mismatch')
    for j in entries:
        need(digest(j['prompt'])==j['prompt_hash'],'Prompt digest mismatch')
        ids=read(j['prompt'])['ids']
        need(len(ids)==j['input_tokens'] and ids[0]==2 and ids.count(2)==ids.count(106)==1 and
             j['max_new_tokens']==12000 and len(ids)+12000<=16384, 'Invalid prompt length or boundary tokens')
    need(plan['pilots'][0]['prompt_hash']==plan['pilots'][1]['prompt_hash'],'Pilot request mismatch')
    return (f'{len(packages)} package versions matched the recorded environment. The schedule contains '
            'two pilot requests followed by 72 study jobs. All prompts fit the full output allowance.')


def provenance():
    check_files(read('metadata/decision.json')['sha256'])
    rows=read('metadata/dataset_files.json')
    required={'CVCL_0023.parquet':PIE,'drug_metadata.parquet':TAHOE,'sample_metadata.parquet':TAHOE,
              'cell_line_metadata.parquet':TAHOE,'obs_metadata.parquet':TAHOE,'PIE.md':PIE}
    for r in rows:
        path=Path(r['file'])
        if path.name in required:
            rev=required.pop(path.name)
            need(r['revision']==rev and f'/resolve/{rev}/' in r['url'],'Changed dataset revision')
        need(path.stat().st_size==r['bytes'] and digest(path)==r['sha256'],f'Changed dataset input {path}')
    need(not required, 'Missing data provenance')
    obs=read('metadata/sample_counts.json')
    need(obs['total_controls']==sum(obs['controls_by_plate'].values())==60135 and
         len(obs['controls_by_plate'])==14,'Control totals')
    panel=read('metadata/panel.json')
    for item in panel:
        raw=obs['treatment_samples'][item['target']]
        need(sum(x['n'] for x in raw)==item['target_ncells'] and
             {x['plate'] for x in raw}==set(item['plates']),f"Treatment totals for {item['name']}")
    return f'All {len(rows)} dataset and chemistry files matched their recorded sizes and digests.'


def weights():
    meta=read('metadata/model_files.json')
    need(meta['sha']==MODEL and meta['id']=='google/cellgemma-e4b','Checkpoint provenance')
    refs={r['rfilename']:r for r in meta['siblings'] if
          (not r['rfilename'].startswith('decoders/') or r['rfilename'].startswith('decoders/tahoe/'))
          and r['rfilename'] not in {'.gitattributes','kg_sentences.json'}}
    records=read('manifests/model.json')
    for r in records:
        path=Path(r['path'])
        name=str(path.relative_to('data/model'))
        source=refs.pop(name)
        need(path.stat().st_size==source['size']==r['size'] and digest(path)==r['sha256']
             and r['url']==f'https://huggingface.co/google/cellgemma-e4b/resolve/{MODEL}/{name}',
             f'Model asset mismatch {path}')
        if 'lfs' in source:
            need(r['sha256']==source['lfs']['sha256'],f'Hub digest mismatch {name}')
        else:
            blob=b'blob '+str(source['size']).encode()+bytes([0])+path.read_bytes()
            need(hashlib.sha1(blob).hexdigest()==source['blobId'],f'Git object mismatch {name}')
    need(not refs,'Incomplete model download')
    return f'{len(records)} official model assets matched Hub objects at revision `{MODEL}`.'


def trajectory(job,rec,raw,plan_hash):
    name=job['job_id']
    need(raw['revision']==MODEL and raw['plan_hash']==plan_hash, f'Unexpected run {name}')
    need(all(raw[k]==v for k,v in job.items()),f'Raw job mismatch {name}')
    need(all(raw['parameters'][k]==v for k,v in {**PARAMS,'max_new_tokens':12000}.items()),
         f'Changed sampling {name}')
    tokens=raw['ids']
    n=len(tokens)
    need(0<n<=12000 and n==raw['tokens']==rec['tokens'] and not set(tokens[:-1]) & {1,106},
         f'Output length or internal stop {name}')
    natural=tokens[-1] in (1,106)
    if natural:
        kind='before_8192' if n<8192 else 'at_8192' if n==8192 else 'late' if n<12000 else 'at_12000'
    else:
        need(n==12000,f'Premature stop {name}')
        kind='truncated_12000'
    need(natural==raw['natural']==rec['natural'] and kind==raw['termination']==rec['termination'],
         f'Stop reason {name}')
    need(not rec['qc_pass'] or natural, f'Incomplete trajectory accepted {name}')
    need(0<raw['ttft']<=raw['seconds'] and math.isclose(n/raw['seconds'],rec['tps']),
         f'Invalid timing {name}')
    need((raw['seconds_8192'] is not None)==(n>=8192),f'Checkpoint timing {name}')
    need(raw['peak_driver']==max(x['driver'] for x in raw['samples']) and
         raw['peak_rss']==max(x['rss'] for x in raw['samples']), f'Invalid sampled peak {name}')
    return n


def ledger(plan):
    plan_hash=digest(PLAN)
    pilot=read('pilot/summary.json')
    records=pilot['pilot_jobs']+read('predictions/index.json')
    entries=plan['pilots']+plan['jobs']
    need(len(records)==len(entries)==74,'Incomplete job ledger')
    previous=None
    starts=set()
    raw_paths=set()
    failure_count=retry_count=prefix_count=0
    pilots=[]
    for i,(job,rec) in enumerate(zip(entries,records)):
        name=job['job_id']
        need(all(rec[k]==v for k,v in job.items()),f'Job order {name}')
        attempts=list(Path('logs').glob(name+'-*.start'))
        need(1<=len(attempts)<=2,f'Attempt count {name}')
        retry_count+=len(attempts)-1
        for path in attempts:
            start=read(path)
            need(start['attempt'] not in starts and start['job']==job and start['config']==plan_hash,
                 f'Attempt record {name}')
            starts.add(start['attempt'])
        if not rec['raw']:
            need(i>=2 and len(attempts)==2 and Path(f'predictions/{name}.failure').exists() and
                 not rec['natural'] and not rec['qc_pass'] and rec['npz'] is None, f'Missing record {name}')
            failure_count+=1
            continue
        path=Path('pilot' if i<2 else 'raw_outputs')/(name+'.json')
        need(str(path)==rec['raw'] and digest(path)==rec['raw_sha256'],f'Raw file mismatch {name}')
        if i>=2:
            raw_paths.add(path)
        raw=read(path)
        if i<2:
            pilots.append(raw['ids'])
        n=trajectory(job,rec,raw,plan_hash)
        attempt=raw['attempt']
        need(Path(f'logs/{name}-{attempt}.start') in attempts and attempt==rec['attempt'],f'Unknown run {name}')
        started=datetime.fromisoformat(raw['started'])
        finished=datetime.fromisoformat(raw['finished'])
        need((not previous or started>=previous) and finished>=started, f'Overlapping or reversed job {name}')
        previous=finished
        for k in range(512,n+1,512):
            cp=read(f'checkpoints/{name}-{attempt}-{k}.json')
            need(cp['ids']==raw['ids'][:k] and cp['job_id']==name and cp['attempt']==attempt and
                 cp['tokens']==k and 0<cp['seconds']<=raw['seconds'],f'Invalid prefix {name} at {k}')
            if k==8192:
                need(cp['seconds']==raw['seconds_8192']==rec['seconds_8192'],f'Prefix timing {name}')
                prefix_count+=1
    need(raw_paths==set(Path('raw_outputs').glob('*.json')),'Unrelated or missing raw outputs')
    need((pilots[0]==pilots[1])==pilot['replay_equal'],'Pilot replay mismatch')
    events=[json.loads(line) for line in Path('logs/events.jsonl').read_text().splitlines() if line.strip()]
    loads=[e for e in events if e['event']=='model_loaded']
    need(loads and all(e['device'].split(':')[0]=='mps' and e['precision']=='torch.bfloat16' and
                       e['revision']==MODEL and e['parameters']==7730531328 and e['runtime_limit']>=16384
                       for e in loads),'MPS loading evidence missing or inconsistent')
    equal='identical' if pilot['replay_equal'] else 'different'
    return (f'Both pilot records and all 72 panel dispositions reconciled. The pilot sequences were {equal}. '
            f'The ledger includes {retry_count} retries, {failure_count} panel infrastructure failures '
            f'and {prefix_count} verified 8,192-token checkpoints including pilots. '
            'Recorded model loads used BF16 on MPS.')


def scoring():
    # An early run must fail before reading any measured array or the key.
    seal=Path('manifests/blind_scores.json')
    stats=Path('manifests/statistics.json')
    need(seal.is_file() and stats.is_file(),'Sealed analyses required before outcome checks')
    first=read(seal)
    second=read(stats)
    need(second[str(seal)]==digest(seal),'Blind seal mismatch')
    must={'predictions/index.json','predictions/baselines.npz','data/blinded/measured.npz','metadata/panel.json'}
    for job in read('predictions/index.json'):
        must.update(job[k] for k in ('raw','npz') if job[k])
    for stage,_ in STAGES:
        must.update({f'analysis/{stage}/anonymous.json',f'analysis/{stage}/aggregate.npz'})
    need(set(first)==must,'Blind seal missing or contains extraneous inputs')
    check_files(first)
    check_files(second)
    # The operational workflow checks the independent parser, decoder and
    # references. Recheck them here when running this module standalone.
    run('scripts.verify_reference')
    run('scripts.check_reconstruction')
    run('src.statistics_pipeline','verify')
    import numpy as np
    # Verify the actual key, beyond a bijection. Every identity must match its
    # independently extracted original PIE row, even if an axis is inverted.
    import pyarrow.parquet as pq
    masked=Path('data/blinded/measured.npz')
    meta=read('metadata/gene_mapping.json')
    key_path=Path('data/mapping/key.json')
    need(meta['decision_sha256']==digest('metadata/decision.json') and
         meta['key_sha256']==digest(key_path) and meta['measured_sha256']==digest(masked),
         'Measured inputs differ from metadata lock')
    key=read(key_path)
    with np.load(masked) as z:
        ids=z['ids'].tolist()
        genes=z['genes'].tolist()
        values=z['values']
    panel=read('metadata/panel.json')
    targets=[d['target'] for d in panel]
    tab=pq.read_table('data/source/CVCL_0023.parquet',columns=['target','feature','log2_fold_change'],
                      filters=[('target','in',targets)]).to_pandas()
    tab.feature=tab.feature.str.upper()
    grid=tab.pivot(index='feature',columns='target',values='log2_fold_change')
    for i,name in enumerate(PANEL):
        sid=next(k for k in ids if key[k]==name)
        np.testing.assert_array_equal(values[ids.index(sid)],grid.loc[genes,targets[i]].to_numpy())
    rows=[]
    for stage,cutoff in STAGES:
        r=read(f'results/{stage}.json')
        need(r['drugs']==PANEL and r['cutoff']==cutoff and r['genes']==len(genes), 'Result axes')
        n=r['independently_checked_cells']
        need(n==12*(12-r['unscorable']),'Independent correlation count')
        for metric,count in [('permutation',math.factorial(12)),('within_class',64)]:
            hist=r[metric]['counts']
            need(len(hist)==13 and sum(hist)==count and all(x>=0 for x in hist),'Permutation totals')
            need(math.isclose(sum(hist[r['correct']:])/count,r[metric]['p']), 'Upper-tail probability')
        calls=[]
        for i,row in enumerate(r['matrix']):
            if all(x is None for x in row):
                calls.append(None)
            else:
                winners=[j for j,x in enumerate(row) if max(row)-x<=1e-12]
                calls.append(winners[0] if len(winners)==1 else None)
        need([PANEL[j] if j is not None else None for j in calls]==r['choices'],'First choice or ties')
        need(sum(i==j for i,j in enumerate(calls))==r['correct'] and
             sum(i//2==j//2 for i,j in enumerate(calls) if j is not None)==r['correct_class'],
             'Drug or class total')
        need(math.isclose(r['permutation']['expected'],sum(x is not None for x in calls)/12),'Chance expectation')
        need(len(set(r['baseline']['choices']))==1,'Drug-independent baseline varied across drugs')
        rows.append(f"{cutoff:,} tokens yielded {r['qc']['passed']}/72 eligible predictions, "
                    f"{n}/144 independently checked correlations and {r['correct']}/12 first-choice matches.")
    return ('Independent reconstruction and statistical replay completed. All 12 revealed rows matched '
            'their source measurements. Both null distributions account for 479,001,600 and 64 assignments, respectively. '
            +' '.join(rows))


def media():
    manifest=read('manifests/visuals.json')
    check_files(manifest['source_sha256'])
    check_files(manifest['files'])
    run('src.visuals','verify')
    for folder in ('figures/scientific',):
        for ext in ('svg','png','pdf'):
            paths=list(Path(folder).glob(f'[0-9][0-9]-*.{ext}'))
            need(len(paths)==7 and all(str(p) in manifest['files'] for p in paths),f'Figure inventory {folder} {ext}')
    return ('Verified all seven scientific figures. '
            f"Automated layout warnings recorded in the visual manifest total {len(manifest['warnings'])}. "
            'Review each warning and all contact sheets before sharing.')


def claim_checks():
    """Compare every manuscript table row and key narrative totals to source files."""
    import statistics
    primary,extended=[read(f'results/{s}.json') for s,_ in STAGES]
    pair_count=lambda x: sum(p['status']=='correct' for p in x['pairs'])
    f=lambda x,n: '—' if x is None else format(x,f'.{n}f')
    rows=[]
    for drug in read('metadata/panel.json'):
        rows.append([drug['name'],drug['group'],drug['pubchem_cid'],
                     ', '.join(p[5:] for p in drug['plates']),drug['target_ncells']])
    for r in primary['rows']:
        rows.append([r['drug'],r['choice'] or r['status'],f(r['rank'],1),f(r['similarity'],5),f(r['margin'],5)])
    for p in primary['pairs']:
        rows.append([p['a']+' / '+p['b'],f(p['correct_score'],5),f(p['swapped_score'],5),
                     f(p['margin'],5),p['status']])
    for result in [primary,extended]:
        rows.append([result['cutoff'],result['qc']['completed'],result['qc']['passed'],
                     result['correct'],result['correct_class'],pair_count(result)])
    for k in ['pearson','cosine','signed_overlap','jaccard','residual','exclude_contradictions',
              'exclude_duplicates','seed_101','seed_202','omit_source_0','omit_source_1','omit_source_2']:
        row=[k.replace('_',' ').capitalize()]
        for result in [primary,extended]:
            alt=result['sensitivity'][k]
            row.extend([alt['correct'],alt['unscorable']])
        rows.append(row)
    manuscript=Path('publication/report.md').read_text()
    actual=[[v.strip() for v in line.strip('|').split('|')]
            for line in manuscript.splitlines() if line.startswith('|')]
    bad=sum([str(v) for v in row] not in actual for row in rows)
    # A wording change may remove a match. Keep a review flag instead of
    # inferring that the underlying result changed.
    speed=statistics.median(r['tps'] for r in read('predictions/index.json') if r['raw'])
    expected=[f"{primary['correct']} correct drug identities out of 12",
              f"{primary['qc']['passed']} qualified at 8,192 tokens",
              f"{extended['qc']['passed']} at 12,000",
              f"p = {primary['permutation']['p']:.5g}",
              f"{speed:.2f} tokens"]
    missing=[s for s in expected if s not in manuscript]
    note=' Review every flagged item against the source before release.' if bad or missing else ''
    return (f'Matched {len(rows)-bad}/{len(rows)} expected manuscript table rows and '
            f'{len(expected)-len(missing)}/{len(expected)} numerical phrases in the manuscript.'
            +note+(' Expected phrases to check include '+', '.join(missing)+'.' if missing else ''))


def publication():
    for path in ('publication/report.md','publication/report.html'):
        text=Path(path).read_text()
        need('cellgemma' in text.lower(),f'Missing study title in {path}')
    import pymupdf
    from PIL import Image,ImageOps
    pages=[]
    with pymupdf.open('publication/report.pdf') as doc:
        need(len(doc)>0,'Empty study PDF')
        for page in doc:
            pix=page.get_pixmap(matrix=pymupdf.Matrix(.7,.7),alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            lo,hi=im.convert('L').getextrema()
            need(hi-lo>10,f'Blank page {page.number+1}')
            pages.append(ImageOps.contain(im,(360,480)))
        need(any('cellgemma' in p.get_text().lower() for p in doc),'Missing title in PDF')
    proof=Image.new('RGB',(1110,490*math.ceil(len(pages)/3)),'#dde3e0')
    for i,im in enumerate(pages):
        proof.paste(im,((i%3)*370+5,(i//3)*490+5))
    proof.save('reproducibility/publication-proof.png')
    qa=read('reproducibility/explorer-review/index-tests.json')
    need(qa['sha256']==digest('interactive_report/index.html') and qa['plan']==digest(PLAN)
         and qa['analysis']==digest('manifests/statistics.json'),'Stale offline explorer')
    need({r['width'] for r in qa['checks']}=={1440,390} and
         all(r['network_requests']==0 and r['page_errors']==0 and r['mode']=='results'
             for r in qa['checks']), 'Browser verification incomplete')
    return (f'The PDF rendered {len(pages)} nonblank pages. HTML and Markdown files were found. '
            'The desktop and mobile offline browser test records match the final explorer digest.')


def repository(preflight=False):
    ignored=Path('.gitignore').read_text().splitlines()
    for entry in ['.venv/','data/','logs/','checkpoints/','*.safetensors','*.gguf','raw_outputs/','.env*']:
        need(entry in ignored,f'Review published file exclusions for {entry}')
    signatures=re.compile(rb'(?:hf_[A-Za-z0-9]{28,}|gh[pousr]_[A-Za-z0-9]{30,}|'
                          rb'sk-(?:proj-)?[A-Za-z0-9_-]{35,}|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|'
                          rb'AKIA[A-Z\d]{16})')
    files=[]
    for folder in ('src','scripts','tests','publication','interactive_report','environment',
                   'reproducibility','metadata','manifests','results','figures'):
        if preflight and folder not in {'src','scripts','tests','metadata','environment'}:
            continue
        for path in Path(folder).rglob('*'):
            if path.name.startswith('.') or not path.is_file() or '__pycache__' in path.parts:
                continue
            if 'prompts' in path.parts or path.name in {'release.json','VALIDATION.md','PREFLIGHT.md'}:
                continue
            files.append(path)
    if not preflight:
        files.extend(p for p in Path('.').iterdir() if p.is_file() and not p.name.startswith('.'))
    for path in files:
        if path.suffix not in {'.png','.pdf','.mp4'}:
            need(not signatures.search(path.read_bytes()),f'Possible credential in {path}. Review privately.')
    return ('Common token and private-key patterns were absent from the scanned project text. '
            'This targeted check cannot guarantee the absence of all private content.')


def emit(path,body):
    """Atomically update the report and retain any earlier, different audit."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()==body:
            return
        prev=path.parent/'audit-history'/f'{path.stem}-{digest(path)}{path.suffix}'
        prev.parent.mkdir(exist_ok=True)
        if not prev.exists():
            os.link(path,prev)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(body)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name,path)


def inventory():
    files={}
    for folder in ('publication','interactive_report','results','figures','src','scripts','tests'):
        for p in Path(folder).rglob('*'):
            if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts:
                files[str(p)]=digest(p)
    for name in (PLAN,'uv.lock','experiment','manifests/model.json','manifests/blind_scores.json',
                 'manifests/statistics.json','manifests/visuals.json','metadata/decision.json',
                 'reproducibility/reconstruction.json','reproducibility/reference_audit.json',
                 'reproducibility/source_audit.json','reproducibility/explorer-review/index-tests.json'):
        files[str(name)]=digest(name)
    emit('manifests/release.json',(json.dumps(files,indent=2,sort_keys=True)+'\n').encode())
    check_files(read('manifests/release.json'))
    return f'The local release inventory records {len(files)} SHA-256 digests in `manifests/release.json`.'


def main(preflight=False):
    plan=read(PLAN)
    checks=[('Environment and design',lambda:source_inputs(plan)), ('Data provenance',provenance)]
    if not preflight:
        checks.extend([('Checkpoint',weights),('Generation ledger',lambda:ledger(plan)),
                       ('Reconstruction, masking and statistics',scoring),('Visual assets',media),
                       ('Publication files',publication),('Numerical cross-check',claim_checks)])
    checks.append(('Repository hygiene',lambda:repository(preflight)))
    if not preflight:
        checks.append(('File inventory',inventory))
    report=Path('reproducibility')/('PREFLIGHT.md' if preflight else 'VALIDATION.md')
    lines=['# MOSAIC | '+('Study input review' if preflight else 'End-of-study validation'),'',
           f'Plan SHA-256 `{digest(PLAN)}`.','']
    try:
        for name,check in checks:
            print('Checking',name,flush=True)
            result=check()
            lines.extend([f'## {name}','',result,''])
    except Exception as exc:
        lines.extend([f'## Incomplete audit at {name}','',
                      f'The checker stopped with {type(exc).__name__}. Inspect the local workflow log. '
                      'No later check has been certified.',''])
        raise
    else:
        if preflight:
            lines+=['This input review does not evaluate model weights, generation, treatment effects, '
                    'the identity mapping, results or publication readiness.','']
        else:
            lines+=['## Remaining review before release','',
                    'These checks do not certify every numerical statement or graphical mark. '
                    'Compare the manuscript to the two results files and comparison ledger. '
                    'Inspect the PDF contact sheet in `reproducibility/publication-proof.png`, the figure '
                    'proofs in `reproducibility/visual-review` and the browser screenshots. '
                    'Review reuse rights for PIE and any embedded measured values before external release.','',
                    'The single treated Encorafenib cell, pooled controls, additional MEK treatment plate, '
                    'unspecified stereochemistry and unresolved training overlap limit interpretation. '
                    'The results describe a fixed retrospective panel.','']
    finally:
        emit(report,'\n'.join(lines).encode())
    print('Wrote',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true',help='Inputs only. No weights, effects or labels.')
    main(parser.parse_args().preflight)
