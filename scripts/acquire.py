"""Fetch Google checkpoint and Tahoe decoder by immutable revision, verify Hub object ids."""

import concurrent.futures, json, hashlib, subprocess, datetime, pathlib, os

P = pathlib.Path
REV = "6212145e0131d3744171739ea5232afc6aaa7c76"


def curl(url, path):
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-all-errors",
            "-C",
            "-",
            "-o",
            str(path),
            url,
        ],
        check=True,
    )


def fetch(obj):
    name = obj["rfilename"]
    path = P("data/model") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/google/cellgemma-e4b/resolve/{REV}/{name}"
    part = P(str(path) + ".part")
    if not path.exists() and (not part.exists() or part.stat().st_size < obj["size"]):
        curl(url, part)
    src = path if path.exists() else part
    size = src.stat().st_size
    if size != obj["size"]:
        raise ValueError((name, size, obj["size"]))
    with src.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if "lfs" in obj:
        ok = sha == obj["lfs"]["sha256"]
    else:
        ok = (
            hashlib.sha1(f"blob {size}\0".encode() + src.read_bytes()).hexdigest()
            == obj["blobId"]
        )
    if not ok:
        raise ValueError(name)
    if src == part:
        os.rename(src, path)
    print("verified", path, sha, flush=True)
    return dict(
        path=str(path),
        url=url,
        size=size,
        sha256=sha,
        acquired=datetime.datetime.fromtimestamp(
            path.stat().st_mtime, datetime.UTC
        ).isoformat(),
    )


if __name__ == "__main__":
    manifest = P("metadata/model_files.json")
    if not manifest.exists():
        curl(
            f"https://huggingface.co/api/models/google/cellgemma-e4b/revision/{REV}?blobs=true",
            manifest,
        )
    info = json.loads(manifest.read_text())
    assert info["sha"] == REV
    files = [
        f
        for f in info["siblings"]
        if (not f["rfilename"].startswith("decoders/") or "/tahoe/" in f["rfilename"])
        and f["rfilename"] not in ["kg_sentences.json", ".gitattributes"]
    ]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        records = list(pool.map(fetch, files))
    target = P("manifests/model.json")
    if target.exists():
        previous = json.loads(target.read_text())
        for batch in (previous, records):
            for r in batch:
                r.pop("acquired", None)
        if previous != records:
            raise ValueError("Model source manifest mismatch")
    else:
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2))
        tmp.replace(target)
