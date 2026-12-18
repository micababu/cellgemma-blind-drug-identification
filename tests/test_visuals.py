"""Renderer checks only. Missing rows exercise layout and no-call handling without model inference."""
from math import factorial
import numpy as np
from PIL import Image
import pytest
import src.visuals as v
from src.statistics_pipeline import summarize_matrix,convert

def test_output_barrier(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError,match='statistics.json'):
        v.load_results([])
    assert not list(tmp_path.iterdir())

def test_immutability(tmp_path):
    p=tmp_path/'file'
    v.publish(p,b'abc')
    v.publish(p,b'abc')
    with pytest.raises(ValueError,match='differs'):v.publish(p,b'def')
    assert p.read_bytes()==b'abc'
    v.OUTPUTS.clear()

def test_design_export(tmp_path,monkeypatch):
    if not v.Path('manifests/experiment.json').exists():pytest.skip('Study plan unavailable')
    monkeypatch.setattr(v,'FIG',tmp_path/'paper')
    monkeypatch.setattr(v,'QA',tmp_path/'proofs')
    v.first();v.first()
    assert Image.open(v.FIG/'01-design.png').size==(3200,3266)
    assert not v.WARNINGS
    v.OUTPUTS.clear()

def test_missing_layout():
    """Only blank rows, only in memory. Confirm the figure functions do not impute missing data."""
    if not v.Path('metadata/panel.json').exists():pytest.skip('Panel unavailable')
    panel=v.read('metadata/panel.json')
    blank=convert(summarize_matrix(np.full((12,12),np.nan),[x['name'] for x in panel]))
    assert blank['unscorable']==12 and blank['permutation']['counts'][0]==factorial(12)
    blank.update(drugs=[a['name'] for a in panel],genes=0,jobs=[],qc=dict(passed=0,completed=0,tokens=0,seconds=None),
                 baseline={'correct':0},seconds_per_usable_drug=None)
    diff=dict(continued=0,recovered=0,additional_seconds=None,additional_tokens=0,minutes_per_recovered=None)
    for plot in [v.matching(blank),v.pairs(panel,blank),
                 v.chance(blank),v.extension(blank,blank,diff),
                 v.performance(blank),v.signature(None)]:
        plot.verify()
        plot.close()
    assert not v.WARNINGS
