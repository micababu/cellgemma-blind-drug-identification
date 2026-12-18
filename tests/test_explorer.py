"""Offline and masking barriers. These tests never load measured values or create a prediction."""
from pathlib import Path
import numpy as np
import pytest
import src.explorer as x


def test_seal_required(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError,match='statistics.json'):
        x.results_data([])
    assert not list(tmp_path.iterdir())


def test_binary_encoding():
    a=np.array([np.finfo(float).tiny,0.,np.pi,-1e-12],float)
    b=np.frombuffer(x.base64.b64decode(x.pack(a)),dtype='<f8')
    np.testing.assert_array_equal(a,b)


def test_web_shell_empty(tmp_path,monkeypatch):
    """Exercise all missing-data paths in a temporary page. No study results or measurements."""
    from src.statistics_pipeline import summarize_matrix,convert,compare,qc_summary
    if not Path('reproducibility/source_audit.json').exists():
        pytest.skip('Study preflight needed')
    design=x.design_data()
    panel=[a['name'] for a in design['panel']]
    stages=[]
    for cutoff in [8192,12000]:
        unavailable=convert(summarize_matrix(np.full((12,12),np.nan),panel))
        for row in unavailable['rows']:row['contributions']=[0,0,0]
        jobs=[dict(j,eligible=False,tokens=0,analyzed_tokens=0,analyzed_seconds=None,
                   qc_pass=False,natural=False,termination='unavailable',duplicates=None,
                   contradictions=None,similarity=None,seconds=None) for j in design['jobs']]
        unavailable.update(cutoff=cutoff,predicted=[None]*12,jobs=jobs,qc=qc_summary(jobs,cutoff))
        stages.append(unavailable)
    design['results']=dict(stages=stages,calls={},measured=[None]*12,genes=['EMPTY'+str(i) for i in range(13)],
                           diff=compare(*stages),seal='LAYOUT TEST ONLY')
    file=tmp_path/'empty.html'
    file.write_bytes(x.render(design))
    monkeypatch.setattr(x,'QA',tmp_path/'screenshots')
    records=x.inspect(file,True)
    assert len(records)==2
