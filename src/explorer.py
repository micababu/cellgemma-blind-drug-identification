"""Generate and test the offline MOSAIC study explorer. No model or inference dependency."""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path('interactive_report')
QA = Path('reproducibility/explorer-review')
TEMPLATE = Path(__file__).parent / 'templates' / 'explorer.html'


def load(path):
    return json.loads(Path(path).read_bytes())


def check(ok, error):
    if not ok:
        raise ValueError(error)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def design_data():
    from src.metadata_prep import REVS
    plan = load('manifests/experiment.json')
    panel = load('metadata/panel.json')
    conditions = load('metadata/conditions.json')
    counts = load('metadata/sample_counts.json')
    for path,sha in load('metadata/decision.json')['sha256'].items():
        check(digest(path)==sha, 'Metadata decision hash')
    sources = load('reproducibility/source_audit.json')['controls']
    check(all({k:obs[k] for k in row}==row for row,obs in zip(plan['profiles'],sources,strict=True)),
          'Source profile audit')
    expected = set(itertools.product([a['name'] for a in panel], range(3), (101, 202)))
    check(len(panel) == 12 and len(expected) == len(plan['jobs']) == 72, 'Design size')
    check(expected == {(j['drug'], j['source'], j['seed']) for j in plan['jobs']}, 'Planned runs')
    check(plan['assets']['metadata/panel.json'] == digest('metadata/panel.json'), 'Panel hash')
    for d in panel:
        conf = conditions['by_name'][d['name']][str(d['concentration'])]
        check(all(conf[k] == d[k] for k in ('target_ncells', 'ref_ncells', 'plates')), 'Counts')
    prompts = {}
    keep = ('drug','source','seed','input_tokens','max_new_tokens','job_id','prompt_hash')
    jobs = []
    for order, j in enumerate(plan['jobs'], 1):
        check(digest(j['prompt']) == j['prompt_hash'], 'Prompt checksum')
        p = load(j['prompt'])
        check(j['input_tokens'] == len(p['ids']) and
              j['input_tokens']+(j['max_new_tokens'] or 0) <= plan['context'], 'Prompt length')
        prompts[j['prompt_hash']] = p['text']
        jobs.append(dict({k:j[k] for k in keep}, order=order))
    check(len(prompts) == 36, 'Repeated seed prompts should agree')
    return dict(panel=panel, conditions=conditions, sources=sources, counts=counts,
                config={k:plan[k] for k in ('attention','precision','params','context','device',
                                             'revision','python','torch','transformers','order_seed')},
                jobs=jobs, prompts=prompts, pilot=plan['pilots'][0]['drug'],
                datasets={k.split('/')[-1]:v for k,v in REVS.items()},
                plan=digest('manifests/experiment.json'))


def pack(values):
    """Preserve float64 values bitwise without rounding all genes in a JSON encoder."""
    return base64.b64encode(np.asarray(values,'<f8').tobytes()).decode('ascii')


def results_data(panel):
    # This gate rechecks all blinded outputs and the revealed result seal before loading any labels.
    from src.visuals import load_results
    from src.statistics_pipeline import alignment
    p, e, diff, genes, y = load_results(panel)
    observed = [pack(row) for row in y]
    stages = []
    for stage, r in [('primary_8192',p), ('extended_12000',e)]:
        with np.load(f'analysis/{stage}/aggregate.npz') as data:
            check(np.array_equal(genes, data['genes']) and data['drugs'].tolist() == r['drugs'], 'Axes')
            arrays = [pack(row) if np.isfinite(row).all() else None for row in data['predicted']]
        out = {k:r[k] for k in ('correct','correct_class','top3','unscorable','ambiguous','matrix',
                   'rows','pairs','permutation','within_class','qc','cutoff','mrr','median_rank',
                   'seconds_per_usable_drug','seconds_per_correct','wrong_within_class','wrong_class')}
        out['predicted'] = arrays
        out['baseline'] = r['baseline']['correct']
        out['jobs'] = [{k:v for k,v in j.items() if k not in ('raw','npz','prompt','attempt')}
                       for j in r['jobs']]
        stages.append(out)
    calls = {}
    for job in e['jobs']:
        if not job['raw']:
            continue
        check(digest(job['raw']) == job['raw_sha256'], 'Raw hash')
        raw = load(job['raw'])
        item = dict(text=raw['text'])
        if job['qc_pass']:
            with np.load(job['npz']) as a:
                item['change'] = pack(a['change'][alignment(a['genes'], genes)])
        calls[job['job_id']] = item
    return dict(stages=stages, diff=diff, measured=observed, genes=genes.tolist(),
                calls=calls, seal=digest('manifests/statistics.json'))


def render(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',',':'))
    payload = payload.replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    return TEMPLATE.read_text().replace('<!--PAYLOAD-->',payload).encode()


def inspect(path, final):
    from playwright.sync_api import sync_playwright
    QA.mkdir(exist_ok=True, parents=True)
    records = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome',headless=True)
        for width, height in [(1440,1000), (390,844)]:
            page = browser.new_page(viewport=dict(width=width,height=height), offline=True)
            errors = []
            page.on('pageerror',lambda err:errors.append(str(err)))
            page.on('request',lambda req:errors.append(req.url) if req.url.startswith('http') else None)
            page.set_default_timeout(6000)
            page.goto(path.resolve().as_uri())
            page.wait_for_selector('#population button')
            shot = f"{'results' if final else 'design'}-{width}"
            page.screenshot(path=str(QA/f'{shot}.png'),full_page=True)
            def layout():
                check(page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'),
                      f'Page overflow at {width}px')
            layout()
            check(page.locator('#population button').count()==12, 'Treatment count')
            page.locator('[data-dose="0.05"]').click()
            check('1,069' in page.locator('#population button').first.inner_text(), 'Dose change')
            page.locator('[data-dose="0.5"]').click()
            page.locator('#population button').nth(5).click()
            check('Encorafenib' in page.locator('#identity').inner_text(), 'Treatment selection')
            page.locator('#source').select_option('2')
            page.locator('#seed').select_option('202')
            check('96_165_083-lib_1882' in page.locator('#sourceinfo').inner_text(), 'Profile switch')
            page.locator('#prompt summary').click()
            check('Drug name: Encorafenib' in page.locator('#prompt pre').inner_text(), 'Prompt mismatch')
            page.locator('#compound').select_option('11')
            check('Futibatinib' in page.locator('#prompt pre').inner_text(),'Drug switch')
            layout()
            if final:
                check(page.locator('.square').count()==144, 'Heatmap count')
                page.locator('.square').nth(26).click()
                check('Trametinib' in page.locator('#detail').inner_text(), 'Matrix row selection')
                page.locator('[data-cut="1"]').click()
                check('12,000' in page.locator('#summary').inner_text(), 'Cutoff change')
                symbol=page.evaluate('R.genes[0]')
                page.locator('#gene').fill(symbol)
                check(symbol in page.locator('#geneRows').inner_text(), 'Gene lookup')
                page.locator('#gene').fill('')
                page.locator('#next').click()
                page.locator('#run').select_option(index=1)
                page.locator('#runinfo summary').first.click()
                check(page.locator('#runinfo pre').is_visible(), 'Inspection failed')
                page.locator('#quality').select_option('fail')
                layout()
            check(not errors, str(errors))
            records.append(dict(width=width,height=height,screenshot=shot+'.png',network_requests=0,
                                page_errors=0,mode='results' if final else 'design'))
            page.close()
        browser.close()
    return records


def build(final=False):
    data = design_data()
    if final:
        data['results'] = results_data(data['panel'])
    dest = ROOT / ('index.html' if final else 'design.html')
    ROOT.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=ROOT, suffix='.html') as tmp:
        tmp.write(render(data));tmp.flush();os.fsync(tmp.fileno())
        records = inspect(Path(tmp.name), final)
        if dest.exists():
            check(dest.read_bytes()==Path(tmp.name).read_bytes(), f'Move previous version before replacing {dest}')
        else:
            os.link(tmp.name, dest)
    status = dict(path=str(dest),sha256=digest(dest),size=dest.stat().st_size,
                  checks=records,plan=data['plan'],analysis=data.get('results',{}).get('seal'))
    (QA/f'{dest.stem}-tests.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['design','all'])
    build(parser.parse_args().stage=='all')
