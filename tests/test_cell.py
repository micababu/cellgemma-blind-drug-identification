"""Conformance tests using Google's bundled controls and a CPU-only decoder.

Small parser and tensor fixtures below are never generated predictions, and do
not enter any study file. Running these tests does not load a language model.
"""
from pathlib import Path
import numpy as np
import pytest
import torch

from src.cell import Tahoe, clean, decoder_inputs


@pytest.fixture(scope="module")
def tahoe():
    if not Path("data/model").exists():
        pytest.skip("Run ./experiment setup for Google checkpoint tests")
    return Tahoe()


def test_cleaning_preserves_order_and_recomputes_directional_ranks():
    idx = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
    qc = clean('+a +A -B -a +C -D -B +MISSING unsigned ++bad -', idx)
    assert qc['cleaned'] == ['-B', '+C', '-D']
    assert qc['duplicate_entries'] == ['+A', '-B']
    assert qc['contradictory_genes'] == ['A']
    assert qc['unknown'] == ['+MISSING']
    assert qc['malformed'] == ['unsigned', '++bad', '-']
    ids, features = decoder_inputs(qc['cleaned'], idx)
    assert ids == [2, 1, 3]
    assert features.shape == (3, 12)
    np.testing.assert_array_equal(features[:, :4], [[1, 0, 1, 2], [0, 0, 1, 2], [0, 1, 1, 2]])
    np.testing.assert_array_equal(features[:, 4:], [[0] * 7 + [1]] * 3)


def test_control_identity_and_nonnegative_mean_baseline(tahoe):
    assert [p['cell_id'] for p in tahoe.profiles] == [
        '95_006_105-lib_1873', '96_177_108-lib_1873', '96_165_083-lib_1882']
    assert len({p['source_sha256'] for p in tahoe.profiles}) == 3
    assert {p['cell_line_id'] for p in tahoe.profiles} == {'CVCL_0023'}
    assert len(tahoe.genes) == len(set(tahoe.genes)) == 19720
    for i in range(3):
        q, a = tahoe.decode(i, '', False)
        assert not q['pass']
        assert np.isfinite(a['source']).all()
        np.testing.assert_array_equal(a['baseline'], np.maximum(0, a['source'] + a['mean_shift']))
        np.testing.assert_array_equal(a['genes'], tahoe.genes)
    with pytest.raises(ValueError):
        tahoe.decode(-1, '', False)


def test_exact_prompt_round_trip_and_structure(tahoe):
    from transformers import AutoTokenizer
    token = AutoTokenizer.from_pretrained('data/model', local_files_only=True)
    for i in range(3):
        p = tahoe.prompt(i, 'Example', 'OCC', 0.5)
        assert p.startswith('<bos><|turn>user\nExamine how')
        assert p.endswith('\nTarget: <turn|>\n<|turn>model\n')
        assert '\n\nDrug name: Example\nDrug SMILES: CCO\nConcentration: 0.5 uM\n\n' in p
        for label in ('Source: ', 'Mean Global prediction: '):
            genes = p.split('\n' + label)[-1].splitlines()[0].split()
            assert len(genes) == len(set(genes)) == 1000
        ids = token.encode(p, add_special_tokens=False)
        assert ids.count(token.bos_token_id) == 1
        assert token.decode(ids) == p
        assert token.eos_token_id == 1 and token.convert_tokens_to_ids('<turn|>') == 106
    with pytest.raises(ValueError):
        tahoe.prompt(0, 'Example', 'OCC', np.nan)
    with pytest.raises(ValueError):
        tahoe.prompt(0, 'Example\nHint: test', 'OCC', 0.5)
    with pytest.raises(ValueError):
        tahoe.prompt(0, 'Example', 'OCC CCC', 0.5)


@pytest.mark.parametrize('text,natural', [
    ('', True), ('+ABCXYZ12345', True), ('+GAPDH -GAPDH', True), ('+GAPDH', False)])
def test_no_false_success(tahoe, text, natural):
    qc, v = tahoe.decode(1, text, natural)
    assert not qc['pass']
    assert set(v) == {'genes', 'source', 'baseline', 'mean_shift'}


def test_decoder_equations_independently(tahoe):
    """NumPy calculation in float64 using the original safetensors weights."""
    from safetensors.numpy import load_file
    w = load_file('data/model/decoders/tahoe/model.safetensors')
    qc, v = tahoe.decode(0, '-GAPDH +FGR +DPM1 -CFH +FGR +SCYL3 -SCYL3', True)
    assert qc['pass'] and qc['duplicates'] == qc['contradictions'] == 1
    assert not tahoe.decoder.training
    idx = [tahoe.genes.index(g) for g in ('FGR', 'DPM1', 'GAPDH', 'CFH')]
    ctrl = v['baseline'][idx].astype('float64')
    z = np.array([[flag, rank, 2, 2] + [0] * 7 + [1, val]
                  for flag, rank, val in zip([1, 1, 0, 0], [0, 1, 0, 1], ctrl)])
    z = (z - w['bn0.running_mean']) / np.sqrt(w['bn0.running_var'] + 1e-5)
    z = z * w['bn0.weight'] + w['bn0.bias']
    for i in (1, 3, 5, 7):
        z = z @ w[f'mlp.{i}.weight'].T + w[f'mlp.{i}.bias']
        if i < 7:
            z = np.maximum(0, z)
    expected = np.zeros_like(v['source'])
    for j, b, x in zip(idx, ctrl, z.ravel()):
        safe = b + (1e-6 if x < 0 else -1e-6)
        expected[j] = (x if x > 0 else safe * np.expm1(min(x / safe, 88))) + 1e-6
    np.testing.assert_allclose(v['residual'], expected, atol=1e-6, rtol=1e-5)
    np.testing.assert_array_equal(v['expression'], v['baseline'] + v['residual'])
    np.testing.assert_array_equal(v['change'], v['expression'] - v['source'])


def test_detect_invalid_decoder_values(tahoe, monkeypatch):
    for bad in [torch.tensor([[np.nan]]), torch.zeros((2, 1))]:
        monkeypatch.setattr(tahoe.decoder, 'forward', lambda *args: bad)
        qc, v = tahoe.decode(0, '+TSPAN6', True)
        assert not qc['pass'] and 'change' not in v


def test_asset_mismatch(tmp_path):
    (tmp_path / 'README.md').write_text('unexpected revision')
    with pytest.raises(ValueError, match='Checkpoint asset mismatch'):
        Tahoe(tmp_path)


@pytest.mark.skipif(not Path("data/model").exists(), reason="Run ./experiment setup for configuration checks")
def test_transformers_effective_sampling_controls():
    """Exercise installed generation defaults and length resolution without inference."""
    from types import SimpleNamespace
    from transformers import AutoConfig, GenerationConfig, Gemma4ForCausalLM
    from src.study import PARAMS
    proxy = SimpleNamespace(
        config=AutoConfig.from_pretrained('data/model', local_files_only=True),
        generation_config=GenerationConfig.from_pretrained('data/model', local_files_only=True),
        forward=Gemma4ForCausalLM.forward,
        prepare_inputs_for_generation=Gemma4ForCausalLM.prepare_inputs_for_generation,
    )
    for n, cap in [(4156, 12000), (4384, 12000), (4385, 8192)]:
        requested = GenerationConfig(max_new_tokens=cap, **PARAMS)
        gc, kwargs = Gemma4ForCausalLM._prepare_generation_config(proxy, requested)
        Gemma4ForCausalLM._validate_model_kwargs(proxy, kwargs)
        gc = Gemma4ForCausalLM._prepare_generated_length(
            proxy, gc, True, True, 'input_ids', n, None)
        assert gc.max_length == n + cap <= 16384
        assert gc.min_length == n and gc.min_new_tokens == 0
        assert gc.forced_eos_token_id is None and gc.eos_token_id == [1, 106]
        assert gc.use_cache and gc.do_sample and gc.num_beams == 1
        assert (gc.temperature, gc.top_k, gc.top_p) == (0.7, 64, 0.95)


def test_postrun_verifier_parser_and_vector(tahoe):
    from scripts.check_reconstruction import parse, reference, load_file
    w = {k:v.astype('float64') for k,v in load_file(
        'data/model/decoders/tahoe/model.safetensors').items()}
    text = '-GAPDH +FGR +DPM1 -CFH +FGR +SCYL3 -SCYL3 +unknownXYZ BAD'
    qc, v = tahoe.decode(1, text, True)
    clean, dup, conflicts, malformed, unknown = parse(text, tahoe.index)
    assert (clean, dup, conflicts, malformed, unknown) == (
        qc['cleaned'], qc['duplicates'], qc['contradictory_genes'], qc['malformed'], qc['unknown'])
    calculated = reference(clean, tahoe.index, v['baseline'], w)
    np.testing.assert_allclose(v['residual'], calculated, rtol=2e-5, atol=3e-6)
