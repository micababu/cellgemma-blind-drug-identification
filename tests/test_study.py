import pytest
from src.study import budget, classify, write, read, execute, paths, attempts, PARAMS


def test_boundaries():
    assert [budget(k) for k in (4384, 4385, 8192, 8193, 19999)] == [
        12000,
        8192,
        8192,
        None,
        None,
    ]
    assert budget(4384, 12000) is None
    for n, label in [
        (1, "before_8192"),
        (8192, "at_8192"),
        (8193, "late"),
        (12000, "at_12000"),
    ]:
        for end in (1, 106):
            ids = [44] * (n - 1) + [end]
            assert classify(ids, 12000) == (True, label)
            assert not classify(ids, 12000, True)[0]
    assert classify([42] * 12000, 12000) == (False, "truncated_12000")
    assert not classify([42] * 8192, 8192)[0]
    for ids in [[], [1, 2], [4] * 3, [4] * 12001]:
        with pytest.raises(ValueError):
            classify(ids, 12000)


def test_atomic(tmp_path):
    p = tmp_path / "a"
    write(p, {"x": 1})
    write(p, {"x": 1})
    with pytest.raises(ValueError):
        write(p, {"x": 2})
    assert read(p) == {"x": 1}


def test_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write("manifests/experiment.json", {})
    j = {"job_id": "test", "max_new_tokens": 12000, "seed": 202}
    write("logs/test-interrupted.start", j)

    def interrupted(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr("src.study.generate", interrupted)
    execute(None, None, j, {})
    assert len(attempts(j)) == 2 and paths(j)[1].with_suffix(".failure").exists()
    execute(None, None, j, {})
    assert len(attempts(j)) == 2
    j["job_id"] = "preserved"
    write(paths(j)[0], {"immutable": True})
    execute(None, None, j, {})
    assert not attempts(j)


def test_effective():
    from transformers import GenerationConfig

    gc = GenerationConfig(max_new_tokens=12000, **PARAMS)
    assert (
        gc.max_new_tokens == 12000
        and not gc.forced_eos_token_id
        and not gc.min_new_tokens
    )
    assert (
        gc.eos_token_id == [1, 106] and gc.top_k == 64 and gc.do_sample and gc.use_cache
    )
