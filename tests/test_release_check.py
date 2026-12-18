"""Adversarial tests for audit guards. No model calls or treatment effects."""
import pytest

from scripts import release_check as qa


def test_preseal_access_blocked(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(qa, 'read', lambda _: pytest.fail('A file was opened before the seal existed'))
    with pytest.raises(ValueError,match='Sealed analyses'):
        qa.scoring()


def test_audit_history(tmp_path):
    path=tmp_path/'review.md'
    qa.emit(path,b'pass')
    qa.emit(path,b'pass')
    assert not (tmp_path/'audit-history').exists()
    qa.emit(path,b'fail')
    [previous]=(tmp_path/'audit-history').iterdir()
    assert previous.read_bytes()==b'pass' and path.read_bytes()==b'fail'


@pytest.mark.parametrize('n,stop,reason', [
    (8192,106,'at_8192'),(12000,1,'at_12000'),(12000,8,'truncated_12000')])
def test_boundary_evidence(n,stop,reason):
    # Abstract integer sequences exercise control flow only.
    j={'job_id':'boundary-check'}
    evidence=dict(**j,revision=qa.MODEL,plan_hash='unit',
        parameters=dict(qa.PARAMS, max_new_tokens=12000),ids=[8]*(n-1)+[stop],tokens=n,
        natural=stop in (1,106),termination=reason,qc_pass=False,ttft=1,seconds=50,
        tps=n/50,seconds_8192=50 if n==8192 else 40,peak_driver=2,peak_rss=3,
        samples=[dict(driver=2,rss=3)])
    assert qa.trajectory(j,evidence,evidence,'unit')==n
    altered=dict(evidence,parameters=dict(evidence['parameters'],forced_eos_token_id=1))
    with pytest.raises(ValueError,match='sampling'):
        qa.trajectory(j,evidence,altered,'unit')
    with pytest.raises(ValueError,match='timing'):
        qa.trajectory(j,evidence,dict(evidence,seconds_8192=None),'unit')
    with pytest.raises(ValueError,match='Unexpected run'):
        qa.trajectory(j,evidence,evidence,'other')
