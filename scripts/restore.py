"""Restore public evidence under a separate directory and verify pinned downloads."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / 'published'
ARCHIVES = PUBLISHED / 'evidence'


def digest(path):
    with path.open('rb') as f:
        checksum = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            checksum.update(block)
        return checksum.hexdigest()


def recover(path, expected, copy):
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f'Existing file differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        copy(tmp)
        tmp.flush()
        if digest(Path(tmp.name)) != expected:
            raise ValueError(f'Checksum failed: {path}')
        os.link(tmp.name, path)


def restore(dest):
    renderer = ROOT / 'src/visuals.py'
    recover(dest / 'src/visuals.py', digest(renderer), lambda out: out.write(renderer.read_bytes()))
    manifest = json.loads((ARCHIVES / 'files.json').read_bytes())
    for name in ('inputs', 'predictions', 'generations'):
        with tarfile.open(ARCHIVES / (name + '.tar.xz'), 'r:xz') as tar:
            for item in tar:
                if (not item.isfile() or not (dest / item.name).resolve().is_relative_to(dest)
                        or item.name not in manifest):
                    raise ValueError(item.name)
                with tar.extractfile(item) as src:
                    recover(dest / item.name, manifest.pop(item.name),
                            lambda out: shutil.copyfileobj(src, out))
    if manifest:
        raise ValueError('Missing archived files')
    for folder in ('metadata','manifests','results','reproducibility'):
        for p in (PUBLISHED / folder).iterdir():
            if p.suffix == '.json' or p.name == 'eligibility.md':
                recover(dest / folder / p.name, digest(p), lambda out: out.write(p.read_bytes()))
    print('Archived inputs, predictions, pilots and checksums verified.', flush=True)


def fetch(record, dest, cache):
    target = dest / record['path']
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        if cache and (cache / record['path']).is_file():
            source = cache / record['path']
            if digest(source) != record['sha256']:
                raise ValueError(f'Incorrect cached file: {source}')
            target.symlink_to(source)
        else:
            part = target.with_name(target.name + '.part')
            if not part.exists() or part.stat().st_size < record['size']:
                subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors',
                                '-C','-','-o',str(part),record['url']], check=True)
            if part.stat().st_size != record['size'] or digest(part) != record['sha256']:
                raise ValueError(f'Check incomplete download: {part}')
            os.link(part,target)
            part.unlink()
    if target.stat().st_size != record['size'] or digest(target) != record['sha256']:
        raise ValueError(f'Asset mismatch: {target}')
    print('Verified', record['path'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['archive','replay','data','model','gguf','all'])
    parser.add_argument('--dest',type=Path,default=ROOT / 'replication')
    parser.add_argument('--cache',type=Path,help='Link matching files from an existing study directory.')
    args = parser.parse_args()
    dest = args.dest.resolve()
    if dest == ROOT or dest.is_relative_to(PUBLISHED):
        raise ValueError('Use a separate destination for the replay.')
    dest.mkdir(parents=True,exist_ok=True)
    if args.mode in ('archive','replay','all','data'):
        restore(dest)
    needed = {'data/source/CVCL_0023.parquet','data/model/controls_sample.json','data/model/tokenizer.json'}
    for record in json.loads((PUBLISHED / 'downloads.json').read_bytes()):
        if (args.mode == 'all' or record['group'] == args.mode
                or (args.mode == 'replay' and record['path'] in needed)):
            fetch(record, dest, args.cache.resolve() if args.cache else None)
    if args.mode in ('replay','all'):
        env = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE='1')
        for cmd in (['src.measured'], ['scripts.check_reconstruction'],
                    ['src.statistics_pipeline','verify'], ['src.visuals','all'],
                    ['src.visuals','verify'], ['scripts.independent_panel_check']):
            subprocess.run([sys.executable,'-m',*cmd],cwd=dest,env=env,check=True)
        print('Replayed both cutoffs without sampling the language model.')


if __name__ == '__main__':
    main()
