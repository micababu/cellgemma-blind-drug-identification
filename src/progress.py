"""Small self-refreshing offline status snapshot, containing no treatment responses."""

from pathlib import Path
from datetime import datetime
import html, json


def snapshot(state):
    esc = html.escape
    phase = state["phase"]
    stamp = (
        datetime.fromisoformat(state["at"])
        .astimezone()
        .strftime("%Y-%m-%d %H:%M:%S %Z")
    )
    if phase in ["main", "pilot"]:
        n = state["completed"]
        total = 2 if phase == "pilot" else 72
        title = "Technical pilot" if total == 2 else "Blind drug identification"
        eta = state["estimated_seconds_left"]
        if eta is None and phase == "main" and Path("pilot/summary.json").exists():
            eta = (
                3600
                * json.loads(Path("pilot/summary.json").read_text())["typical_hours"]
            )
        eta = (
            "Pending completed jobs"
            if not eta
            else f"{max(0, eta - state['seconds']) / 3600:.2f} h from this update"
        )
        content = f"""<h2>{n} of {total} jobs complete</h2><progress max="{total}" value="{n}"></progress>
        <p>{state["natural_stops"]} natural stops · {state["qc_passed"]} usable at full budget</p>
        <h3>{esc(state["drug"])}</h3><p>Profile {state["source"]} · Seed {state["seed"]} · {state["input_tokens"]:,} input tokens</p>
        <strong>{state["tokens"]:,}</strong> of up to {state["max_new_tokens"]:,} new tokens
        <progress max="{state["max_new_tokens"]}" value="{state["tokens"]}"></progress>
        <p>8,192 is a checkpoint. A natural stop can occur earlier.</p>
        <dl><dt>Throughput</dt><dd>{state["tps"]:.2f} tokens/s</dd><dt>Time on this draw</dt><dd>{state["seconds"]:.1f} s</dd>
        <dt>Metal driver allocation</dt><dd>{state["memory"]["driver"] / 2**30:.2f} GiB</dd>
        <dt>System memory available</dt><dd>{state["memory"]["available"] / 2**30:.2f} GiB</dd>
        <dt>Estimated remaining in phase</dt><dd>{eta}</dd></dl>"""
    else:
        title = "Generation complete"
        content = f"""<h2>{state["completed"]} study jobs recorded</h2><p>{state["qc_passed"]} usable at full budget.</p>
        <p>See <a href="logs/workflow.log">the workflow log</a> for statistical analysis and file checks. The <a href="interactive_report/index.html">results explorer</a> becomes available after statistical verification.</p>"""
    return f"""<!doctype html><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><title>MOSAIC · Study status</title>
    <style>body{{margin:6vh auto;max-width:680px;background:#F5F0E8;color:#122F2D;font:17px/1.5 -apple-system,Arial,sans-serif;padding:0 6vw}}h1,h2,h3,strong{{font:normal clamp(32px,5vw,47px) Georgia,serif;margin:25px 0 12px}}h2,h3{{font-size:29px}}a,header,strong{{color:#006D5F}}header{{padding-bottom:14px;border-bottom:1px solid;font-weight:700}}progress{{width:100%;accent-color:#006D5F;display:block;margin:10px 0}}dl{{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid #006D5F;padding:14px 0;gap:8px}}dd{{margin:0;text-align:right}}footer{{font-size:14px}}</style>
    <header>MOSAIC &nbsp; / &nbsp; CELLGEMMA E4B &nbsp; · &nbsp; BF16</header><h1>{title}</h1>{content}
    <footer>Last recorded {stamp}. This page refreshes every 30 seconds. If the timestamp stops advancing, check the <a href="logs/workflow.log">workflow log</a>.</footer>""".encode()
