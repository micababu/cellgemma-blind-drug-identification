"""Tahoe-specific CellGemma prompts and continuous reconstruction.

Architecture and feature semantics adapted from Google CellGemma (Apache 2.0),
https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76.
Study-specific changes include QC, profile selection and explicit failure handling.
No access to treatment measurements, answer key or generation machinery.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from rdkit import Chem
from safetensors.torch import load_file
import torch
from torch import nn

# Allow decoder runs independently of the large language model shard files.
_SHA256 = {
    'README.md': 'e78ea820377cfb6546257212ff3fbdad346fdb17fe35ede575d5e2573e489663',
    'controls_sample.json': '3b8508d709bff931693c7b917a8bee043f42a37cd3e4fe1d0d99ded6516dd935',
    'decoders/tahoe/config.json': 'd424d3f4e6637258a8dc82788c0d508d5cda845ce1c8eb2e77f368205a9714ce',
    'decoders/tahoe/mean_delta_global.json': 'a1aede845f37e3273573fcbc54173c479289d1486172c8796ca3c7063fba8407',
    'decoders/tahoe/model.safetensors': '69715e94f9bb6b8f730ead78c64cd1236086784f7f8572ce6aa0fa6e0f6754a0',
}


class ExpressionDecoder(nn.Module):
    """Google's Tahoe decoder with the original state-dict keys and activation."""

    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        width = input_dim + 1
        self.bn0 = nn.BatchNorm1d(width)
        modules = [self.bn0]
        for hidden in hidden_dims:
            modules.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        self.mlp = nn.Sequential(*modules, nn.Linear(width, 1))

    def forward(self, features, baseline):
        control = baseline.reshape(-1, 1)
        x = self.mlp(torch.cat((features, control), dim=1))
        eps = 1e-6
        safe = control - torch.where(x >= 0, eps, -eps)
        negative = safe * (torch.exp((x / safe).clamp(max=88.0)) - 1.0)
        return torch.where(x > 0, x, negative) + eps


def clean(text, index):
    """Keep the original order, suppress repeated signs, drop conflicts entirely."""
    first = {}
    seen = set()
    duplicates, unknown, malformed = [], [], []
    conflicts = set()
    for raw in text.split():
        if not re.fullmatch(r'[+-][a-zA-Z0-9][a-zA-Z0-9.-]*', raw):
            malformed.append(raw)
            continue
        sign, gene = raw[0], raw[1:].upper()
        if gene not in index:
            unknown.append(raw)
            continue
        if (sign, gene) in seen:
            duplicates.append(sign + gene)
        seen.add((sign, gene))
        if first.setdefault(gene, sign) != sign:
            conflicts.add(gene)
    cleaned = [s + g for g, s in first.items() if g not in conflicts]
    return dict(cleaned=cleaned, malformed=malformed, unknown=unknown,
                duplicate_entries=duplicates, duplicates=len(duplicates),
                contradictory_genes=sorted(conflicts), contradictions=len(conflicts),
                n_up=sum(x.startswith('+') for x in cleaned),
                n_down=sum(x.startswith('-') for x in cleaned))


def decoder_inputs(cleaned, index):
    """Build the mean-global task inputs in signed-group order, with zero-based ranks."""
    up = [index[x[1:]] for x in cleaned if x.startswith('+')]
    down = [index[x[1:]] for x in cleaned if x.startswith('-')]
    features = np.zeros((len(cleaned), 12), dtype=np.float32)
    features[:len(up), 0] = 1
    features[:, 1] = [*range(len(up)), *range(len(down))]
    features[:, 2:4] = len(up), len(down)
    features[:, -1] = 1
    return up + down, features


class Tahoe:
    def __init__(self, model_dir='data/model'):
        root = Path(model_dir)
        for name, expected in _SHA256.items():
            with (root / name).open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                    raise ValueError(f'Checkpoint asset mismatch: {name}')
        # Read the exact preamble as a string literal, never run downloaded code.
        readme = (root / 'README.md').read_text(encoding='utf-8')
        self.preamble = ast.literal_eval(
            re.search(r'^PREAMBLE = (\(.*?^\))', readme, re.M | re.S).group(1)
        )
        controls = json.loads((root / 'controls_sample.json').read_bytes())['tahoe']
        if (controls['cell_line'], controls['cell_line_id']) != ('A549', 'CVCL_0023'):
            raise ValueError('Expected Tahoe A549 controls')
        self.genes = [g.upper() for g in controls['genes']]
        self.index = {g: i for i, g in enumerate(self.genes)}
        decoder_dir = root / 'decoders/tahoe'
        means = json.loads((decoder_dir / 'mean_delta_global.json').read_bytes())
        shift = {g.upper(): value for g, value in means.items()}
        if (len(self.genes) != len(self.index) or len(shift) != len(means)
                or shift.keys() != self.index.keys()):
            raise ValueError('Missing or ambiguous gene in Tahoe control or mean shift')
        self.mean_shift = np.array([shift[g] for g in self.genes], dtype=np.float32)
        if not np.isfinite(self.mean_shift).all():
            raise ValueError('Nonfinite mean shift')
        self.profiles, self.sources, self.baselines = [], [], []
        for i, cell in enumerate(controls['cells']):
            source = np.asarray(cell['expression'], dtype=np.float32)
            if (source.shape != self.mean_shift.shape or not np.isfinite(source).all()
                    or source.min() < 0 or not source.any() or not cell['cell_id']):
                raise ValueError(f'Malformed control at index {i}')
            if any(cell['cell_id'] == p['cell_id'] or np.array_equal(source, s)
                   for p, s in zip(self.profiles, self.sources)):
                continue
            if self.top_genes(source) != cell['prompt_sentence']:
                raise ValueError(f'Top-gene order diverges from bundled control {i}')
            self.profiles.append(dict(
                index=i, cell_id=cell['cell_id'], cell_line=controls['cell_line'],
                cell_line_id=controls['cell_line_id'], genes=len(self.genes),
                expressed_genes=int(np.count_nonzero(source)),
                source_sha256=hashlib.sha256(source.astype('<f4').tobytes()).hexdigest(),
            ))
            self.sources.append(source)
            self.baselines.append(np.maximum(0.0, source + self.mean_shift))
            if len(self.profiles) == 3:
                break
        if len(self.profiles) != 3:
            raise ValueError('Fewer than three distinct A549 profiles')
        config = json.loads((decoder_dir / 'config.json').read_bytes())
        with torch.random.fork_rng(devices=[]):
            self.decoder = ExpressionDecoder(**config).float().cpu().eval()
        self.decoder.load_state_dict(load_file(decoder_dir / 'model.safetensors'), strict=True)
        self.decoder.requires_grad_(False)

    def top_genes(self, vector):
        order = np.argsort(vector)[::-1]
        return ' '.join(self.genes[i] for i in order[vector[order] > 0][:1000])

    def prompt(self, profile: int, name: str, smiles: str, concentration_um: float):
        if profile not in range(3):
            raise ValueError('Invalid source profile')
        if not name.strip() or any(c in name for c in '\r\n<>'):
            raise ValueError('Invalid compound name')
        if not np.isfinite(concentration_um) or concentration_um <= 0:
            raise ValueError('Invalid concentration')
        if not smiles or re.search(r'\s', smiles):
            raise ValueError('Invalid SMILES')
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError('Invalid molecular structure')
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        return (
            f'<bos><|turn>user\n{self.preamble}\n\n'
            f'Drug name: {name.strip()}\nDrug SMILES: {canonical}\n'
            f'Concentration: {float(concentration_um)} uM\n\n'
            f'Source: {self.top_genes(self.sources[profile])}\n\n'
            f'Mean Global prediction: {self.top_genes(self.baselines[profile])}\n'
            'Target: <turn|>\n<|turn>model\n'
        )

    @torch.inference_mode()
    def decode(self, profile: int, text: str, natural: bool):
        """Only decode full natural completions. Invalid returns contain baseline inputs."""
        if profile not in range(3):
            raise ValueError('Invalid source profile')
        baseline = self.baselines[profile]
        source = self.sources[profile]
        vectors = dict(genes=np.asarray(self.genes), source=source.copy(),
                       mean_shift=self.mean_shift.copy(), baseline=baseline.copy())
        qc = clean(text, self.index)
        qc['pass'] = False
        if not natural or not qc['cleaned']:
            qc['reason'] = 'not_natural' if not natural else 'no_valid_entries'
            return qc, vectors
        indices, features = decoder_inputs(qc['cleaned'], self.index)
        residual = np.zeros_like(baseline)
        deltas = self.decoder(torch.from_numpy(features), torch.from_numpy(baseline[indices]))
        if deltas.shape != (len(indices), 1):
            qc['reason'] = 'decoder_dimension'
            return qc, vectors
        residual[indices] = deltas.numpy()[:, 0]
        expression = baseline + residual
        change = expression - source
        if not all(np.isfinite(v).all() for v in (residual, expression, change)):
            qc['reason'] = 'nonfinite_reconstruction'
            return qc, vectors
        vectors.update(residual=residual, expression=expression, change=change)
        qc['pass'] = True
        qc['reason'] = 'ok'
        return qc, vectors
