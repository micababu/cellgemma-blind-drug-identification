"""Post-run cross-check for the fixed 18 December panel, without study imports or model loading."""
import hashlib
import itertools
import json
import math
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr

def read(name):
    return json.loads(Path(name).read_bytes())

def verify():
    hashes = read('manifests/blind_scores.json')
    assert all(f'analysis/{label}/anonymous.json' in hashes for label in ('primary_8192','extended_12000'))
    assert sum(k.startswith('raw_outputs/') for k in hashes) == 72
    for name, hexdigest in {**hashes, **read('manifests/statistics.json')}.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == hexdigest, name
    key = read('data/mapping/key.json')
    drugs = [row['name'] for row in read('metadata/panel.json')]
    m = np.load('data/blinded/measured.npz')
    labels = [key[i] for i in m['ids']]
    measured = m['values'][[labels.index(d) for d in drugs]]
    assert measured.shape == (12,10601)
    b = np.load('predictions/baselines.npz')
    lookup = dict(zip(b['genes'],range(len(b['genes']))))
    ix = [lookup[g] for g in m['genes']]
    base = (b['baseline'].astype(float)-b['source'])[:,ix].mean(axis=0)
    assert drugs[np.argmax([spearmanr(base,y).statistic for y in measured])] == 'Binimetinib'
    jobs = read('predictions/index.json')
    assert len(jobs)==72 and len({j['job_id'] for j in jobs})==72
    data = {}
    for j in jobs:
        if j['qc_pass']:
            with np.load(j['npz']) as a:
                assert np.array_equal(a['genes'],b['genes'])
                data[j['job_id']] = np.array([a['change'][ix],a['residual'][ix]],float)
    print('Panel seconds', (max(datetime.fromisoformat(j['finished']) for j in jobs) -
                             min(datetime.fromisoformat(j['started']) for j in jobs)).total_seconds())
    print('Pooled speed',sum(j['tokens'] for j in jobs)/sum(j['seconds'] for j in jobs))
    for k in ['tps','decode_tps','tokens','seconds','peak_driver']:
        print(k,'median',np.median([j[k] for j in jobs]),'max',max(j[k] for j in jobs))
    for stage,cutoff in [('primary_8192',8192),('extended_12000',12000)]:
        r=read(f'results/{stage}.json')
        stored=np.load(f'analysis/{stage}/aggregate.npz')
        assert np.array_equal(stored['genes'], m['genes'])
        valid=[j for j in jobs if j['natural'] and j['tokens']<=cutoff and j['qc_pass']]
        assert len(valid)==r['qc']['passed']
        assert sum(min(j['tokens'],cutoff) for j in jobs)==r['qc']['tokens']
        secs=sum(j['seconds'] if j['tokens']<=cutoff else j['seconds_8192'] for j in jobs)
        assert abs(secs-r['qc']['seconds'])<1e-6
        scores=np.full((2,12,12),np.nan)
        for i,drug in enumerate(drugs):
            groups=[[data[j['job_id']] for j in valid if j['drug']==drug and j['source']==s] for s in range(3)]
            assert list(map(len,groups))==r['rows'][i]['contributions']
            if not all(groups):
                assert np.isnan(stored['predicted'][i]).all()
                continue
            total,residual=np.mean([np.mean(g,axis=0) for g in groups],axis=0)
            np.testing.assert_allclose(total,stored['predicted'][i],atol=1e-12,rtol=0)
            for k,v in enumerate((total,residual)):
                scores[k,i]=[spearmanr(v,y).statistic for y in measured]
        masked=read(f'analysis/{stage}/anonymous.json')
        positions=[key[s] for s in masked['ids']]
        order=[positions.index(d) for d in drugs]
        for x,t,metric in zip(scores,(r,r['sensitivity']['residual']),('spearman','residual')):
            np.testing.assert_allclose(x,np.array(masked['matrices'][metric],float)[:,order],atol=1e-12,rtol=0,equal_nan=True)
            if metric=='spearman':
                np.testing.assert_allclose(x,np.array(t['matrix'],float),atol=1e-12,rtol=0,equal_nan=True)
            wins=[None if np.isnan(row).all() else drugs[np.argmax(row)] for row in x]
            assert wins==t['choices']
            assert sum(a==b for a,b in zip(wins,drugs))==t['correct']
        assert r['choices'].count('Binimetinib')==6 and r['choices'].count(None)==6
        assert r['baseline']['choices']==['Binimetinib']*12
        assert r['permutation']['counts']==[6*math.factorial(11)]*2+[0]*11
        swaps=[0]*13
        for perm in itertools.product((0,1),repeat=6):
            count=sum(d==drugs[i^perm[i//2]] for i,d in enumerate(r['choices']))
            swaps[count]+=1
        assert swaps==r['within_class']['counts']
        for i,row in enumerate(scores[0]):
            if np.isfinite(row).all():
                assert rankdata(-row)[i]==r['ranks'][i]
                assert [drugs[k] for k in np.argsort(-row)[:3]]==r['rows'][i]['top3']
        for i,pair in enumerate(r['pairs']):
            x=scores[0,2*i:2*i+2,2*i:2*i+2]
            if np.isfinite(x).all():
                assert abs(x.trace()-x[:,::-1].trace()-pair['margin'])<1e-12
            else:
                assert pair['status']=='missing'
        example=read('reproducibility/visual-review/signature-values.json')
        if cutoff==8192:
            which=np.argsort(-np.abs(measured[2]))[:8]
            assert example['genes']==m['genes'][which].tolist()
            np.testing.assert_allclose(example['measured'],measured[2,which],atol=1e-12,rtol=0)
            np.testing.assert_allclose(example['predicted'],stored['predicted'][2,which],atol=1e-12,rtol=0)
        print(stage,len(valid),'usable',np.isfinite(scores[0]).sum(),'eligible comparisons verified.',secs,'seconds')
if __name__=='__main__':
    verify()
