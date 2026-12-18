"""One serial MPS worker. No measured treatment data or identity map is read here."""

from __future__ import annotations
import argparse, datetime as dt, fcntl, hashlib, io, json, os, platform, random
import subprocess, tempfile, traceback, uuid
from pathlib import Path as P
from statistics import mean
from src.progress import snapshot
from time import perf_counter

REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
PARAMS = dict(
    temperature=0.7,
    top_k=64,
    top_p=0.95,
    do_sample=True,
    num_beams=1,
    use_cache=True,
    forced_eos_token_id=None,
    min_length=0,
    min_new_tokens=0,
    pad_token_id=0,
    bos_token_id=2,
    eos_token_id=[1, 106],
    return_dict_in_generate=False,
)
STOPS = PARAMS["eos_token_id"]
PLAN = P("manifests/experiment.json")
LIVE = P("logs/status.json")


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def read(path):
    return json.loads(P(path).read_bytes())


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(path, obj, mutable=False):
    path = P(path)
    buf = (
        obj
        if isinstance(obj, bytes)
        else (
            json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
        ).encode()
    )
    if not mutable and path.exists():
        require(path.read_bytes() == buf, f"Conflicting immutable record {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    try:
        if mutable:
            os.replace(f.name, path)
        else:
            os.link(f.name, path)
    finally:
        P(f.name).unlink(missing_ok=True)


def npz(path, **arrays):
    import numpy as np

    b = io.BytesIO()
    np.savez_compressed(b, **arrays)
    write(path, b.getvalue())


def log(event, **values):
    row = dict(at=now(), event=event, **values)
    print(json.dumps(row), flush=True)
    with open("logs/events.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def budget(length, runtime=16384):
    available = min(16384, runtime) - length
    return next((n for n in (12000, 8192) if n <= available), None)


def classify(ids, limit, forced=False):
    if limit is None:
        return False, "context_ineligible"
    require(
        0 < len(ids) <= limit and not any(i in STOPS for i in ids[:-1]),
        "Impossible trajectory",
    )
    n = len(ids)
    if ids[-1] not in STOPS or forced:
        require(forced or n == limit, "Premature termination")
        return False, "forced" if forced else (
            "truncated_12000" if n == 12000 else "context_8192"
        )
    return True, (
        "before_8192"
        if n < 8192
        else "at_8192"
        if n == 8192
        else "late"
        if n < 12000
        else "at_12000"
    )


def prepare(t, tok):
    import torch, transformers

    panel = read("metadata/panel.json")
    pilot = read("metadata/pilot.json")
    require(
        len(panel) == len({r["name"] for r in panel}) == 12
        and pilot["drug"] not in {r["drug"] for r in panel},
        "Panel",
    )
    require(len({r["concentration"] for r in panel + [pilot]}) == 1, "Dose")
    require(
        [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")] == STOPS
        and tok.bos_token_id == 2,
        "Tokenizer",
    )
    cfg = read("data/model/config.json")
    require(
        cfg["model_type"] == "gemma4_text" and cfg["dtype"] == "bfloat16",
        "Architecture",
    )
    limit = min(cfg["max_position_embeddings"], 16384)

    def job(r, s, seed, name):
        text = t.prompt(s, r["drug"], r["smiles"], r["concentration"])
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        require(
            ids.count(2) == 1
            and ids[0] == 2
            and ids.count(106) == 1
            and tok.decode(ids) == text,
            "Prompt integrity",
        )
        path = f"manifests/prompts/{name}.json"
        write(path, dict(text=text, ids=ids))
        return dict(
            job_id=name,
            drug=r.get("name", r["drug"]),
            compound_id=r["id"],
            seed=seed,
            source=s,
            concentration=r["concentration"],
            input_tokens=len(ids),
            prompt=path,
            prompt_hash=sha(path),
            max_new_tokens=budget(len(ids), limit),
        )

    jobs = [
        job(r, s, seed, f"D{i:02d}-P{s}-S{seed}")
        for i, r in enumerate(panel, 1)
        for s in range(3)
        for seed in [101, 202]
    ]
    random.Random(20261218).shuffle(jobs)
    pilots = [job(pilot, 0, 42, f"pilot-{i}") for i in (1, 2)]
    require(
        pilots[0]["max_new_tokens"] == 12000
        and pilots[0]["prompt_hash"] == pilots[1]["prompt_hash"],
        "Pilot budget",
    )
    plan = dict(
        jobs=jobs,
        pilots=pilots,
        revision=REV,
        profiles=t.profiles,
        params=PARAMS,
        context=limit,
        assets={
            f: sha(f)
            for f in [
                "metadata/panel.json",
                "metadata/pilot.json",
                "metadata/model_files.json",
                "src/cell.py",
                "uv.lock",
                "data/model/tokenizer.json",
                "data/model/config.json",
            ]
        },
        order_seed=20261218,
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        device="mps",
        precision="bfloat16",
        attention="eager",
    )
    write(PLAN, plan)
    npz(
        "predictions/baselines.npz",
        genes=t.genes,
        source=t.sources,
        baseline=t.baselines,
    )
    lengths = [j["input_tokens"] for j in jobs]
    log(
        "preflight",
        full_budget=sum(j["max_new_tokens"] == 12000 for j in jobs),
        shortest=min(lengths),
        longest=max(lengths),
        pilot_length=pilots[0]["input_tokens"],
        plan_sha256=sha(PLAN),
    )
    return plan


def check_weights():
    records = read("manifests/model.json")
    ref = read("metadata/model_files.json")
    require(ref["sha"] == REV, "Wrong revision")
    expected = {
        x["rfilename"]: x
        for x in ref["siblings"]
        if (not x["rfilename"].startswith("decoders/") or "/tahoe/" in x["rfilename"])
        and x["rfilename"] not in ["kg_sentences.json", ".gitattributes"]
    }
    require(
        {x["path"] for x in records} == {"data/model/" + n for n in expected},
        "Incomplete model",
    )
    for item in records:
        name = item["path"].split("/", 2)[2]
        require(
            sha(item["path"])
            == item["sha256"]
            == expected[name].get("lfs", {}).get("sha256", item["sha256"]),
            name,
        )


def memory():
    import psutil, torch

    return dict(
        driver=torch.mps.driver_allocated_memory(),
        allocated=torch.mps.current_allocated_memory(),
        rss=psutil.Process().memory_info().rss,
        available=psutil.virtual_memory().available,
    )


def pressure():
    return (
        subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
        .strip()
        .splitlines()[-1]
    )


def load_model():
    import torch
    from transformers import AutoModelForCausalLM

    start = perf_counter()
    model, info = AutoModelForCausalLM.from_pretrained(
        "data/model",
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    require(
        not any(
            info.get(k)
            for k in [
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            ]
        ),
        str(info),
    )
    model.to("mps").eval()
    torch.mps.synchronize()
    require(
        all(
            p.device.type == "mps" and p.dtype == torch.bfloat16
            for p in model.parameters()
        ),
        "Device/precision",
    )
    require(model.config._attn_implementation == "eager", "Attention")
    log(
        "model_loaded",
        seconds=perf_counter() - start,
        device=str(model.device),
        precision=str(model.dtype),
        parameters=model.num_parameters(),
        memory=memory(),
        pressure=pressure(),
        revision=REV,
        inherited=json.loads(model.generation_config.to_json_string()),
        runtime_limit=model.config.max_position_embeddings,
    )
    return model


class Observer:
    def __init__(self, j, attempt, ids, progress):
        self.j = j
        self.attempt = attempt
        self.prompt = ids
        self.progress = progress
        self.ids = []
        self.first = None
        self.check = None
        self.samples = []
        self.start = perf_counter()

    def put(self, tokens):
        x = tokens.reshape(-1).tolist()
        if self.prompt is not None:
            require(self.prompt == x, "Unexpected prompt stream")
            self.prompt = None
            return
        require(len(x) == 1, "Expected one token")
        self.ids += x
        n = len(self.ids)
        elapsed = perf_counter() - self.start
        if n == 1:
            self.first = elapsed
        if n == 8192:
            self.check = elapsed
        if n == 1 or n % 64 == 0:
            sample = dict(tokens=n, elapsed=elapsed, **memory())
            self.samples.append(sample)
            if n == 1 or n % 512 == 0:
                self.pressure = pressure()
            state = dict(
                **self.progress,
                **self.j,
                attempt=self.attempt,
                at=now(),
                tokens=n,
                seconds=elapsed,
                tps=n / elapsed,
                memory=sample,
                pressure=self.pressure,
            )
            write(LIVE, state, True)
            write("STATUS.html", snapshot(state), True)
            if n % 512 == 0:
                write(
                    f"checkpoints/{self.j['job_id']}-{self.attempt}-{n}.json",
                    dict(**state, ids=self.ids),
                )

    def end(self):
        pass


def generate(model, tok, j, attempt, progress):
    import torch
    from transformers import GenerationConfig

    prompt = read(j["prompt"])
    ids = tok(
        prompt["text"], add_special_tokens=False, truncation=False, return_tensors="pt"
    ).to("mps")
    n = ids.input_ids.shape[1]
    limit = j["max_new_tokens"]
    require(
        prompt["ids"] == ids.input_ids[0].tolist()
        and n == j["input_tokens"]
        and limit == budget(n, model.config.max_position_embeddings),
        "Runtime prompt changed",
    )
    gc = GenerationConfig(max_new_tokens=limit, **PARAMS)
    effective, kwargs = model._prepare_generation_config(gc)
    model._validate_model_kwargs(kwargs)
    require(
        all(getattr(effective, k) == v for k, v in PARAMS.items())
        and effective.max_new_tokens == limit,
        "Changed defaults",
    )
    require(
        gc.forced_eos_token_id is None
        and gc.max_new_tokens == limit
        and gc.min_length == 0,
        "Effective config",
    )
    torch.manual_seed(j["seed"])
    torch.mps.manual_seed(j["seed"])
    torch.mps.synchronize()
    start = now()
    obs = Observer(j, attempt, prompt["ids"], progress)
    with torch.inference_mode():
        out = model.generate(**ids, generation_config=gc, streamer=obs)
    suffix = out[0, n:].cpu().tolist()
    seconds = perf_counter() - obs.start
    require(suffix == obs.ids, "Stream != output")
    natural, reason = classify(suffix, limit)
    obs.samples.append(dict(tokens=len(suffix), elapsed=seconds, **memory()))
    return dict(
        **j,
        attempt=attempt,
        started=start,
        finished=now(),
        plan_hash=sha(PLAN),
        revision=REV,
        parameters=json.loads(effective.to_json_string(use_diff=False)),
        seconds=seconds,
        seconds_8192=obs.check,
        ttft=obs.first,
        prefill_tps=n / obs.first,
        tps=len(suffix) / seconds,
        decode_tps=(len(suffix) - 1) / (seconds - obs.first)
        if len(suffix) > 1
        else None,
        samples=obs.samples,
        peak_driver=max(s["driver"] for s in obs.samples),
        peak_rss=max(s["rss"] for s in obs.samples),
        natural=natural,
        termination=reason,
        tokens=len(suffix),
        ids=suffix,
        text=tok.decode(suffix, skip_special_tokens=True).strip(),
        raw_text=tok.decode(suffix, skip_special_tokens=False),
    )


def paths(j):
    name = j["job_id"]
    pilot = name.startswith("pilot-")
    return (
        P("pilot" if pilot else "raw_outputs") / (name + ".json"),
        P("pilot" if pilot else "predictions") / name,
    )


def validate_raw(j, raw, tok):
    require(
        all(raw[k] == v for k, v in j.items())
        and raw["plan_hash"] == sha(PLAN)
        and raw["revision"] == REV,
        "Mixing runs",
    )
    require(sha(j["prompt"]) == j["prompt_hash"], "Changed prompt")
    require(
        raw["tokens"] == len(raw["ids"])
        and (raw["natural"], raw["termination"])
        == classify(raw["ids"], j["max_new_tokens"]),
        "Stop mismatch",
    )
    require(
        tok.decode(raw["ids"], skip_special_tokens=True).strip() == raw["text"],
        "Decoded token mismatch",
    )
    if raw["tokens"] >= 8192:
        cp = read(f"checkpoints/{j['job_id']}-{raw['attempt']}-8192.json")
        require(
            cp["ids"] == raw["ids"][:8192] and raw["seconds_8192"] == cp["seconds"],
            "Checkpoint mismatch",
        )


def decode(j, t, tok):
    path, base = paths(j)
    if not path.exists():
        reason = (
            "context_ineligible"
            if not j["max_new_tokens"]
            else "infrastructure_failure"
        )
        require(
            reason == "context_ineligible" or base.with_suffix(".failure").exists(),
            "Missing raw file",
        )
        return dict(
            **j,
            tokens=0,
            raw=None,
            npz=None,
            natural=False,
            qc_pass=False,
            reason=reason,
            termination=reason,
            duplicates=0,
            contradictions=0,
            seconds=None,
            seconds_8192=None,
        )
    raw = read(path)
    validate_raw(j, raw, tok)
    seal = base.with_suffix(".sha256")
    write(seal, dict(raw_sha256=sha(path)))
    qc, arrays = t.decode(j["source"], raw["text"], raw["natural"])
    write(base.with_suffix(".qc.json"), qc)
    vector_path = None
    if qc["pass"]:
        vector_path = str(base.with_suffix(".npz"))
        npz(vector_path, **arrays)
    rec = {
        k: raw[k]
        for k in (
            "tokens",
            "natural",
            "seconds",
            "seconds_8192",
            "tps",
            "decode_tps",
            "ttft",
            "prefill_tps",
            "peak_driver",
            "peak_rss",
            "started",
            "finished",
            "termination",
            "attempt",
        )
    }
    rec.update(
        j,
        raw=str(path),
        raw_sha256=sha(path),
        npz=vector_path,
        qc_pass=qc["pass"],
        **{k: qc[k] for k in ("duplicates", "contradictions", "reason")},
    )
    write(base.with_suffix(".record.json"), rec)
    return rec


def attempts(j):
    return sorted(P("logs").glob(j["job_id"] + "-*.start"))


def execute(model, tok, j, progress):
    path, base = paths(j)
    if (
        path.exists()
        or base.with_suffix(".failure").exists()
        or j["max_new_tokens"] is None
    ):
        return
    while len(attempts(j)) < 2:
        num = len(attempts(j)) + 1
        attempt = uuid.uuid4().hex
        name = f"logs/{j['job_id']}-{attempt}"
        if num == 2:
            log("infrastructure_retry", job=j, previous=str(attempts(j)[0]))
        write(name + ".start", dict(at=now(), attempt=attempt, config=sha(PLAN), job=j))
        log("starting", job=j, attempt=attempt, **progress)
        try:
            raw = generate(model, tok, j, attempt, progress)
        except Exception as e:
            write(name + ".error", dict(at=now(), exception=traceback.format_exc()))
            log("generation_error", job=j["job_id"], error=str(e), attempt=attempt)
            if isinstance(
                e, (ValueError, TypeError, NotImplementedError)
            ) or "does not support" in str(e):
                raise
            continue
        write(path, raw)
        return
    write(base.with_suffix(".failure"), dict(starts=[str(p) for p in attempts(j)]))


def pilot_summary(pilots):
    require(
        len(pilots) == 2 and all(j["raw"] for j in pilots), "Technical pilot incomplete"
    )
    a, b = [read(j["raw"]) for j in pilots]
    summary = dict(
        replay_equal=a["ids"] == b["ids"],
        pilot_jobs=pilots,
        fastest_observed_hours=min(j["seconds"] for j in pilots) * 72 / 3600,
        typical_hours=mean(j["seconds"] for j in pilots) * 72 / 3600,
        ceiling_hours=864000 / min(j["tps"] for j in pilots) / 3600,
        ceiling_investigation=[
            dict(
                job=j["job_id"],
                last_token=j["ids"][-1],
                stop_ids=STOPS,
                unique_last_512=len(set(j["ids"][-512:])),
                final_text=j["text"][-180],
                limit=j["parameters"].get("max_new_tokens"),
            )
            for j in [a, b]
            if not j["natural"]
        ],
    )
    write("pilot/summary.json", summary)
    log(
        "pilot_checked",
        replay=summary["replay_equal"],
        typical_hours=summary["typical_hours"],
        ceiling_hours=summary["ceiling_hours"],
        qc=[j["qc_pass"] for j in pilots],
    )
    return summary


def run(action):
    import torch
    from transformers import AutoTokenizer
    from src.cell import Tahoe

    torch.set_num_threads(4)
    t = Tahoe()
    tok = AutoTokenizer.from_pretrained(
        "data/model", local_files_only=True, trust_remote_code=False
    )
    plan = prepare(t, tok)
    if action == "prepare":
        return
    if action not in ("decode",):
        require(
            platform.machine() == "arm64" and torch.backends.mps.is_available(),
            "MPS required",
        )
        check_weights()
    if action == "validate":
        return
    model = None
    for phase, jobs in [("pilot", plan["pilots"]), ("main", plan["jobs"])]:
        records = []
        for i, j in enumerate(jobs):
            path, base = paths(j)
            if (
                action not in ("decode", "verify")
                and not path.exists()
                and not base.with_suffix(".failure").exists()
                and j["max_new_tokens"]
            ):
                if model is None:
                    model = load_model()
                progress = dict(
                    phase=phase,
                    completed=i,
                    remaining=len(jobs) - i,
                    qc_passed=sum(r["qc_pass"] for r in records),
                    natural_stops=sum(r["natural"] for r in records),
                    estimated_seconds_left=mean(
                        r["seconds"] for r in records if r["seconds"]
                    )
                    * (len(jobs) - i)
                    if any(r["seconds"] for r in records)
                    else None,
                )
                execute(model, tok, j, progress)
            try:
                rec = decode(j, t, tok)
            except Exception:
                log(
                    "reconstruction_error",
                    job=j["job_id"],
                    trace=traceback.format_exc(),
                )
                if phase == "pilot" or action in ("decode", "verify"):
                    raise
                continue
            records.append(rec)
            log("checked", phase=phase, completed=i + 1, record=rec)
            if rec["reason"] == "infrastructure_failure" and (
                phase == "pilot"
                or sum(r["reason"] == "infrastructure_failure" for r in records) > 1
            ):
                raise RuntimeError(
                    "Investigate recurring infrastructure failure before further generation"
                )
            if phase == "main" and (i + 1 in [6, 12] or (i + 1) % 12 == 0):
                log(
                    "milestone",
                    completed=i + 1,
                    passes=sum(r["qc_pass"] for r in records),
                )
        require(
            len(records) == len(jobs),
            "Inspect decoder failures and use decode to reconstruct",
        )
        if phase == "pilot":
            pilot_summary(records)
            if action == "pilot":
                return
        else:
            write("predictions/index.json", records)
            write(
                LIVE,
                dict(
                    at=now(),
                    phase="inference_complete",
                    completed=72,
                    qc_passed=sum(r["qc_pass"] for r in records),
                ),
                True,
            )
            write("STATUS.html", snapshot(read(LIVE)), True)
            log("inference_complete", index_sha256=sha("predictions/index.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "validate",
            "run",
            "resume",
            "pilot",
            "verify",
            "decode",
            "status",
        ],
    )
    action = parser.parse_args().action
    if action == "status":
        print(
            json.dumps(read(LIVE), indent=2)
            if LIVE.exists()
            else "No streamed tokens yet"
        )
        if P("logs/workflow.log").exists():
            print(
                "\n".join(P("logs/workflow.log").read_text()[-1500:].splitlines()[-4:])
            )
        return
    lock = open("logs/study.lockfile", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    log(
        "session",
        session=uuid.uuid4().hex,
        pid=os.getpid(),
        action=action,
        code=sha(__file__),
    )
    try:
        run(action)
    except BaseException:
        log("stopped", trace=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
