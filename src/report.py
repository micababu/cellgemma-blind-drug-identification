"""Generate manuscript only after immutable results are independently checked."""

from pathlib import Path as P
import datetime, html, statistics, sys
from playwright.sync_api import sync_playwright
from src.study import read, write, require
from src.statistics_pipeline import check_digests, REPORT, SEAL
import pymupdf
from PIL import Image

REFS = [
    (
        "CellGemma Team. Predicting transcriptional responses to diverse perturbations with CellGemma. Google DeepMind, 2026. Table M.4 and methods M.2.",
        "https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf",
    ),
    (
        "Google. CellGemma E4B checkpoint, tokenizer, Tahoe controls and expression decoder.",
        "https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76",
    ),
    (
        "Zhang J, et al. Tahoe-100M. Mapping drug-induced molecular phenotypes at single-cell resolution. Cell. 2026.",
        "https://doi.org/10.1016/j.cell.2026.08.035",
    ),
    (
        "Tahoe Bio. Tahoe-100M experimental metadata.",
        "https://huggingface.co/datasets/tahoebio/Tahoe-100M/tree/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata",
    ),
    (
        "Arc Institute. PIE Tahoe-100M, A549 differential expression.",
        "https://doi.org/10.57967/hf/11209",
    ),
    (
        "Google. CellGemma prediction templates and generation guidance.",
        "https://gemma.ai/models/cellgemma/inference/",
    ),
    (
        "Google. Two-stage CellGemma example implementation.",
        "https://huggingface.co/spaces/google/cellgemma/blob/328fef021e6f56f780da3a6f27a67b7c7a2c3d1d/engine.py",
    ),
    (
        "Hugging Face. GenerationConfig and generation methods.",
        "https://huggingface.co/docs/transformers/main/en/main_classes/text_generation",
    ),
    ("Google. CellGemma model card.", "https://gemma.ai/models/cellgemma/model-card/"),
    (
        "CellGemma community. Discussion of held-out IDs and missing split definitions.",
        "https://huggingface.co/google/cellgemma-e4b/discussions/1",
    ),
    (
        "NCBI. PubChem. Compound records are identified by CID in the cohort table.",
        "https://pubchem.ncbi.nlm.nih.gov/",
    ),
    (
        "Arc Institute. PIE reference file schema and processing methods.",
        "https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/blob/0d5089a2b4f13239383f135ef8e2db2462a00808/README.md",
    ),
]


def f(x, n=3):
    return "—" if x is None else f"{x:.{n}f}"


def stamp(s):
    return datetime.datetime.fromisoformat(s)


def paircount(r):
    return sum(x["status"] == "correct" for x in r["pairs"])


def chapter(title, *items):
    return title, items


def common():
    plan = read("manifests/experiment.json")
    panel = read("metadata/panel.json")
    genes = read("metadata/gene_mapping.json")["common_in_decoder"]
    counts = read("metadata/sample_counts.json")
    assert (
        genes == 10601
        and counts["total_controls"] == 60135
        and len(counts["controls_by_plate"]) == 14
    )
    return [
        chapter(
            "Twelve compounds in one cell line",
            "The question is whether a drug-specific prediction can distinguish one measured transcriptional response from eleven competing responses. A second question is whether it can distinguish two inhibitors of the same target family. A third concerns the cost of allowing longer outputs [1,2].",
            "We selected A549 (CVCL_0023) and froze eligibility from metadata before reading effects [3–5]. All drugs had measurements at 0.05, 0.5 and 5 µM. The prespecified middle dose gave a common plate 2. PIE pools additional plate 11 observations for both MEK inhibitors. DMSO controls total 60,135 across 14 plates.",
            [["Compound", "Class", "PubChem CID", "Plate", "Treated cells"]]
            + [
                [
                    r["name"],
                    r["group"],
                    r["pubchem_cid"],
                    ", ".join(p[5:] for p in r["plates"]),
                    r["target_ncells"],
                ]
                for r in panel
            ],
            "PubChem identity checks confirmed the deposited connectivity for all compounds [11]. Seven structures leave stereochemistry unspecified. RDKit canonicalization preserved these uncertainties. We used the active ixazomib record. A pharmacological pair is a design stratum and implies no equivalence in potency or selectivity.",
            "Encorafenib has only one treated cell. Its measured profile offers no estimate of cell-to-cell variation. Pemigatinib has 38 cells. We retained both and made no selection by effect strength. A noisy competitor can alter every ranking.",
        ),
        chapter(
            "From an input profile to a drug signature",
            f"Google’s CellGemma E4B runs locally in BF16 with eager attention on an Apple M5 Max, 40 GPU cores and 64 GiB unified memory. The study runtime uses macOS 27.2, Python {plan['python']}, PyTorch {plan['torch']} and Transformers {plan['transformers']}. The official text model has 42 layers. Its separate Tahoe decoder runs in CPU float32 [1,2].",
            "The first three distinct bundled A549 profiles link to plate 12 DMSO records. They are processed model inputs. Two share a sample. We kept Google’s normalized log1p expression values. The shared baseline clips source plus the Tahoe global shift at zero. Each prompt included the drug name, deposited structure, dose and top 1,000 positive genes for source and baseline, without class labels [6,7].",
            "Each drug used the same three profiles and two matched seeds (101 and 202). A seeded shuffle (20261218) ordered 72 serial draws. Two separate 4EGI-1 pilot calls use profile 0 and seed 42. The pilot retained the deposited unspecified geometry because the PubChem name lookup and Tahoe CID disagree on the isomer.",
            "Sampling uses temperature 0.7, top-k 64, top-p 0.95, one beam and KV caching. Every input fit the 16,384-token study context with a 12,000-token allowance. The 8,192 checkpoint does not interrupt a continuing draw. An EOS or end-of-turn token at either exact boundary counts as natural completion. There is no forced stop token [8].",
            "After excluding incomplete generations, we removed malformed entries, unknown symbols and genes with conflicting signs. We kept the first occurrence of each remaining signed gene. A valid list needs at least one entry. The decoder uses recomputed within-sign ranks, sign counts, task indicator and baseline expression. We check finite vectors and subtract source from baseline plus residual to obtain predicted total change.",
            "We average eligible seeds within each source, then weight sources equally. A missing source makes the drug unscorable. The drug is the unit of analysis. Source profiles and sampling seeds do not supply independent biological replicates.",
        ),
    ]


def methods():
    return chapter(
        "Matching and statistical inference",
        "We used the A549 differential expression file from Arc Institute PIE, which reports treated-versus-DMSO log₂ fold change after CP10k normalization and a 5 CPM inclusion threshold [5,12]. The exact uppercase symbol intersection across all twelve conditions and the 19,720-gene decoder vocabulary yielded 10,601 unambiguous genes. We applied no additional significance or effect-size threshold and did not fill missing measurements.",
        "A seeded shuffle (20261219) assigned opaque signature IDs. The model never received treatment responses or the answer key. Scoring used all twelve candidates for every eligible prediction. The analysis hashes prediction files and anonymous scores before reading the identity map. Computational masking does not prevent an analyst with filesystem access from reconstructing the answer key.",
        "For each predicted change, we compute float64 Spearman correlations using average ranks. A unique maximum gives one independent call. A tie within 10⁻¹² gives no call. Missing predictions count as unmatched. The primary endpoint is correct first choices out of all twelve at 8,192 tokens. Top-three counts require the worst tied rank to be at most three. Median rank uses available midranks. Missing predictions contribute zero to mean reciprocal rank.",
        "The exact upper-tail test fixes the calls and reassigns the twelve measured labels. Bitmask dynamic programming counts all 479,001,600 assignments. Inclusion–exclusion checks the result independently. Expected hits equal the number of unique first choices divided by twelve, counting rows separately even when their choices coincide. A second null enumerates the 64 label assignments within pairs.",
        "These tests assume exchangeability under their respective null hypotheses. Shared target classes, unequal cell counts and pooled plates limit that interpretation. The panel was fixed in advance and cannot represent a random sample of drugs. Secondary analyses are exploratory, without multiplicity adjustment.",
        "Our shared baseline uses the average of baseline minus source over all three profiles for every drug. Identical predictions cannot discriminate among compounds. Differences in normalization make the predicted and measured magnitudes incomparable. This rank-based endpoint differs from Google’s Pearson delta evaluations [1,9].",
    )


def conclusions():
    return chapter(
        "Scope and reproducibility",
        "The study is retrospective. CellGemma used Tahoe during development. The public split descriptions do not establish whether these compounds, A549 contexts or dose combinations were withheld [1,9,10]. Community reconstructions cannot establish exclusion. Masking the response labels at scoring time cannot remove training overlap.",
        "The source profiles come from a different plate than the common treatment plate, and their linked controls may contribute to the pooled reference. The shared background signal, stereochemical uncertainty and sparse treatment conditions complicate attribution. Neither a favorable nor an unfavorable match establishes clinical efficacy, mechanism or prospective discovery.",
        "To reproduce the study in a clean checkout, use ./experiment setup, ./experiment validate and ./experiment run. Monitor with ./experiment status and restart interrupted work with ./experiment resume. Recreate downstream calculations with ./experiment decode, ./experiment analyze and ./experiment report. Run ./experiment verify to check the outputs.",
        "The project records dependency versions in uv.lock, hardware in environment/hardware.txt and input hashes in metadata/decision.json and manifests/experiment.json. The reference hash audit is in reproducibility/reference_audit.json. The statistical pipeline checks every available correlation separately with SciPy.",
        "Model revision 6212145e0131d3744171739ea5232afc6aaa7c76. Tahoe revision 349e2a55f5538a3e73b32a06c6bdd8e9e87011e8. PIE revision 0d5089a2b4f13239383f135ef8e2db2462a00808. The separate LM Studio GGUF installation is excluded from all study calculations.",
        "Sources for numerical checks include metadata/panel.json, metadata/gene_mapping.json, pilot/summary.json, predictions/index.json, results/primary_8192.json, results/extended_12000.json and results/comparison.json. Replaying a saved output is distinct from reproducing a stochastic trajectory on different hardware or software.",
    )


def build(a, b, c):
    p = a["permutation"]
    pilot = read("pilot/summary.json")
    jobs = [j for j in b["jobs"] if j["raw"]]
    speed = statistics.median(j["tps"] for j in jobs)
    peak = max(j["peak_driver"] for j in jobs) / 2**30
    wall = (
        max(stamp(j["finished"]) for j in jobs) - min(stamp(j["started"]) for j in jobs)
    ).total_seconds() / 3600
    pair = paircount(a)
    direction = (
        "increased"
        if b["correct"] > a["correct"]
        else "decreased"
        if b["correct"] < a["correct"]
        else "did not change"
    )
    claim = f"Allowing 12,000 tokens {direction} the correct identification count ({a['correct']} at the primary cutoff, {b['correct']} with extension)."
    abstract = f"In a retrospective A549 benchmark, CellGemma predictions led to {a['correct']} correct drug identities out of 12 at the primary cutoff. Random reassignment gave an expectation of {p['expected']:.2f} (exact upper-tail p = {p['p']:.5g}). A drug-independent baseline matched {a['baseline']['correct']}. Of 72 planned outputs, {a['qc']['passed']} qualified at 8,192 tokens and {b['qc']['passed']} at 12,000. {claim}"
    # Include the observed panel interpretation only when the exact published result applies.
    fixed = all(
        r["choices"] == [None,None,"Binimetinib",None,*["Binimetinib"]*5,None,None,None]
        and r["baseline"]["choices"] == ["Binimetinib"]*12
        and [d for d,hit in zip(r["drugs"],r["sensitivity"]["residual"]["choices"]) if hit==d]
            == ["Trametinib","Dabrafenib","Capivasertib","Ipatasertib"]
        for r in (a,b)
    ) and c["recovered_ids"] == ["D08-P0-S202"] and a["ranks"][7]==10 and b["ranks"][7]==9
    finding = ("Six drugs lacked a usable prediction from at least one starting profile. All six scorable drugs selected Binimetinib at both the 8,192- and 12,000-token cutoffs."
               if fixed else f"There were {a['unscorable']} unscorable drugs at the primary cutoff.")
    baseline = ("The shared baseline chose Binimetinib for all twelve drugs. Its only hit came from Binimetinib’s own row, which CellGemma could not score. Both methods scored 0/6 on the same six rows."
                if fixed else f"The baseline matched {a['baseline']['correct']} of 12.")
    intro = chapter(
        "Can a predicted signature identify the drug?",
        "Michał Babula  /  MOSAIC  /  Independent exploratory computational study",
        "Abstract",
        abstract,
        finding,
        f"The strongest match belonged to the correct class for {a['correct_class']} of 12 drugs. In a separate comparison, {pair} of six pairs favored the correct assignment. Only {sum(x['status']!='missing' for x in a['pairs'])} pairs could be scored.",
        "Introduction",
        "A drug effect may resemble a generic response to chemical treatment. Recovering a compound’s identity requires discriminating its signature from alternatives, including a drug that shares its target family. We asked whether the predicted pattern contains enough information for this narrower task.",
        "We compared model-generated changes with experimentally measured changes from a single cell line. The matching software ranked responses. The model had no access to the anonymous measurements during generation.",
        "Interpretation",
        "The test describes this fixed panel. Possible training overlap and sparse reference measurements limit inference about other compounds, model generalization or therapeutic effects.",
    )
    results = chapter(
        "Independent first choices",
        f"The primary analysis yielded {a['unscorable']} unscorable rows and {a['ambiguous']} ambiguous calls. The correct drug fell within the top three for {a['top3']}/12. Median available rank was {f(a['median_rank'], 1)} and mean reciprocal rank was {f(a['mrr'])}.",
        [["Prediction", "First choice", "True rank", "True ρ", "Top gap"]]
        + [
            [
                v["drug"],
                v["choice"] or v["status"],
                f(v["rank"], 1),
                f(v["similarity"], 5),
                f(v["margin"], 5),
            ]
            for v in a["rows"]
        ],
        "The gap is the strongest minus second-strongest correlation. Dashes indicate missing values. A candidate can win more than one row.",
        f"The observed count differed from its conditional random expectation by {p['difference']:+.3f}. {baseline}",
        f"Among the {12-a['unscorable']-a['ambiguous']} calls, {a['wrong_within_class']} selected the wrong drug within the correct class and {a['wrong_class']} selected a different class. The exact test restricted to within-pair swaps yielded p = {a['within_class']['p']:.5g} for the first-choice count.",
    )
    pairs = chapter(
        "Pair discrimination and cost of extension",
        "The margin equals the sum of correctly paired correlations minus the sum after swapping the two labels. This assignment comparison can favor the correct pairing even when neither drug ranks first overall.",
        [["Pair", "Correct sum", "Swapped sum", "Margin", "Outcome"]]
        + [
            [
                r["a"] + " / " + r["b"],
                f(r["correct_score"], 5),
                f(r["swapped_score"], 5),
                f(r["margin"], 5),
                r["status"],
            ]
            for r in a["pairs"]
        ],
        [["Cutoff", "Natural", "QC pass", "Hits", "Class hits", "Pairs favored"]]
        + [
            [
                s["cutoff"],
                s["qc"]["completed"],
                s["qc"]["passed"],
                s["correct"],
                s["correct_class"],
                paircount(s),
            ]
            for s in [a, b]
        ],
        f"Of {c['continued']} continuing draws, {c['additional_completed']} ended naturally after the primary checkpoint. The number of late completions failing quality checks was {c['additional_qc_failed']}. The extra {c['additional_tokens']:,} tokens took {f(c['additional_seconds'], 1)} seconds. The recovery rate was {f(100*c['recovery_rate'],2) if c['recovery_rate'] is not None else '—'}% at {f(c['minutes_per_recovered'], 2)} minutes per recovery.",
        claim
        + " These are nested prefixes of a single sampled trajectory per job. Timing reflects the observer callback and may lag a generated token on Metal.",
        f"Among natural completions, {a['qc']['with_duplicates']}/{a['qc']['completed']} and {b['qc']['with_duplicates']}/{b['qc']['completed']} had repeated signed genes. Conflicts occurred in {a['qc']['with_contradictions']}/{a['qc']['completed']} and {b['qc']['with_contradictions']}/{b['qc']['completed']}, respectively.",
    )
    keys = [
        "pearson",
        "cosine",
        "signed_overlap",
        "jaccard",
        "residual",
        "exclude_contradictions",
        "exclude_duplicates",
        "seed_101",
        "seed_202",
        "omit_source_0",
        "omit_source_1",
        "omit_source_2",
    ]
    alt = chapter(
        "Technical performance and sensitivity",
        f"The two 4EGI-1 pilots produced {pilot['pilot_jobs'][0]['tokens']:,} and {pilot['pilot_jobs'][1]['tokens']:,} tokens. Their sequences were {'identical' if pilot['replay_equal'] else 'different'} on replay. The panel generation window spanned {wall:.2f} hours. Median throughput including prompt processing was {speed:.2f} tokens/s across {len(jobs)} recorded outputs. The highest sampled Metal driver allocation was {peak:.2f} GiB. Sampling can miss transient peaks.",
        f"At the primary cutoff, generation required {f(a['seconds_per_usable_drug'], 1)} seconds per scorable compound. Cost per hit is undefined when no drugs match. The table shows exploratory comparisons on the fixed panel.",
        [["Analysis", "Hits at 8,192", "Unscorable", "Hits at 12,000", "Unscorable"]]
        + [
            [
                k.replace("_", " ").capitalize(),
                a["sensitivity"][k]["correct"],
                a["sensitivity"][k]["unscorable"],
                b["sensitivity"][k]["correct"],
                b["sensitivity"][k]["unscorable"],
            ]
            for k in keys
        ],
        "Signed overlap and Jaccard use the 100 largest absolute changes with their directions. Strict exclusions remove entire affected draws. Source omissions assess dependence on a starting profile. Changes in coverage can change the number of hits even when no shared ranking improves.",
        (f"A complete one-to-one assignment was impossible because {a['unscorable']} predictions were missing." if a['unscorable'] else f"One-to-one assignment hits at the primary cutoff were {(a['global_assignment'] or {}).get('correct','unavailable')}."),
    )
    discussion = chapter(
        "Discussion and conclusions",
        "What the rankings reveal",
        finding + (" Trametinib was the only correct class call. Its measured profile ranked second, just behind the other MEK inhibitor. Independent scoring allows repeated winners." if fixed else ""),
        f"At 12,000 tokens, {b['top3']}/12 true identities ranked in the top three. Median rank was {b['median_rank']} and mean reciprocal rank was {b['mrr']:.4f}, compared with {a['mrr']:.4f} initially. There were {b['unscorable']} unscorable drugs, {b['ambiguous']} ties, {b['wrong_within_class']} same-class error{'s' if b['wrong_within_class']!=1 else ''} and {b['wrong_class']} different-class errors." + (" The extra Ipatasertib run improved its rank from tenth to ninth. The AKT margin rose from +0.05887 to +0.06989. The BRAF margin relies on a single treated Encorafenib cell." if fixed else ""),
        ("At both cutoffs, exactly 239,500,800 label assignments yielded zero hits and the same number yielded one. The 64 within-pair swaps also split evenly, 32 each. No assignment could give more than one hit because all six calls chose the same candidate. Zero hits occurred in half of all assignments." if fixed else f"Expected hits at the extended cutoff were {b['permutation']['expected']:.2f}."),
        "Exploratory results",
        ("Using the decoded residual alone yielded 4/12 hits at both cutoffs for Trametinib, Dabrafenib, Capivasertib and Ipatasertib. This comparison relates deviations from the shared baseline to measured total changes. The shared shift may obscure differences between drugs. This hypothesis needs an independent test." if fixed else "The residual analysis compares deviations from baseline to measured total changes."),
        f"Across {a['qc']['passed']} eligible primary draws, same-drug similarity had Spearman correlations of {f(a['individual_associations']['tokens']['rho'])} with length and {f(a['individual_associations']['seconds']['rho'])} with duration. These repeated draws are dependent. Using each source alone gave {', '.join(str(a['sensitivity'][f'source_{i}']['correct']) for i in range(3))} hits out of twelve in source order. The set of eligible compounds varied.",
        "Conclusion",
        ("In this retrospective A549 panel, total-change rankings showed no advantage over the shared baseline on comparable rows. Longer generation added computation without resolving a single new drug identity." if fixed else claim),
    )
    return [intro, *common(), methods(), results, pairs, alt, discussion, conclusions()]


STYLE = """@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#122f2d;background:#e2e8e4;font:15px/1.49 Arial,sans-serif}
article{width:210mm;padding:16mm 18mm 15mm;margin:16px auto;min-height:297mm;background:#f5f0e8;break-after:page}
article:last-child{break-after:auto}header{font-weight:bold;letter-spacing:1px;color:#006d5f;border-bottom:1px solid;padding-bottom:10px;font-size:13px}
h1{font:36px/1.09 Georgia,serif;letter-spacing:-.7px;margin:26px 0 20px}h2{font:24px/1.15 Georgia,serif;color:#006d5f;margin:18px 0 7px}
table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.35;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #b5c5bf;padding:6px 4px}th:first-child,td:first-child{text-align:left}th{color:#006d5f}
p{margin:12px 0}a{color:#006d5f;overflow-wrap:anywhere}li{margin:12px 0;font-size:14px}
@media print{article{margin:0;min-height:0}body{background:#f5f0e8}}@media screen and (max-width:800px){article{width:100%;padding:20px;overflow:auto;min-height:0}}"""


def render(chapters, folder, title):
    enc = html.escape
    htmls = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'
        + title
        + "</title><style>"
        + STYLE
        + "</style>"
    ]
    md = []
    for i, (name, items) in enumerate(chapters + [chapter("References")], 1):
        htmls.append(
            f"<article><header>MOSAIC &nbsp; / &nbsp; CELLGEMMA &nbsp; &nbsp; {title.upper()} &nbsp; · &nbsp; {i:02}</header><h1>{enc(name)}</h1>"
        )
        md.append(("# " if i == 1 else "## ") + name)
        if name == "References":
            htmls.append("<ol>")
            for n, (s, url) in enumerate(REFS, 1):
                htmls.append(f'<li><a href="{url}">{enc(s)}</a></li>')
                md.append(f"{n}. [{s}]({url})")
            htmls.append("</ol>")
        for item in items:
            if isinstance(item, str):
                tag = "h2" if len(item) < 35 else "p"
                htmls.append(f"<{tag}>{enc(item)}</{tag}>")
                md.append(("### " if tag == "h2" else "") + item)
            else:
                htmls.append("<table>")
                rows = []
                for k, row in enumerate(item):
                    tag = "td" if k else "th"
                    htmls.append(
                        "<tr>"
                        + "".join(f"<{tag}>{enc(str(v))}</{tag}>" for v in row)
                        + "</tr>"
                    )
                    rows.append("| " + " | ".join(map(str, row)) + " |")
                    if not k:
                        rows.append("|" + "---|" * len(row))
                md.append("\n".join(rows))
                htmls.append("</table>")
        htmls.append("</article>")
    dest = P(folder)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "report.md", ("\n\n".join(md) + "\n").encode())
    write(dest / "report.html", ("\n".join(htmls) + "</html>").encode())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.goto((dest / "report.html").resolve().as_uri())
        page.emulate_media(media="print")
        sizes = page.locator("article").evaluate_all(
            "(nodes)=>nodes.map(n=>[n.scrollWidth,n.scrollHeight])"
        )
        print("Page sizes", sizes)
        require(all(w <= 795 and h < 1122 for w, h in sizes), "Manuscript overflow")
        pdf = page.pdf(prefer_css_page_size=True, print_background=True)
        browser.close()
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        require(len(doc) == len(chapters) + 1, "Unexpected page count")
        grid = Image.new("RGB", (3 * 307, 435 * ((len(doc) + 2) // 3)), "#bdccc4")
        for i, p in enumerate(doc):
            assert "MOSAIC" in p.get_text()
            pix = p.get_pixmap(matrix=pymupdf.Matrix(0.5, 0.5))
            grid.paste(
                Image.frombytes("RGB", (pix.width, pix.height), pix.samples),
                (i % 3 * 307, i // 3 * 435),
            )
        grid.save(dest / "pages.png")
    if not (dest / "report.pdf").exists():
        write(dest / "report.pdf", pdf)
    else:
        with (
            pymupdf.open(dest / "report.pdf") as orig,
            pymupdf.open(stream=pdf, filetype="pdf") as new,
        ):
            require(
                [p.get_text() for p in orig] == [p.get_text() for p in new],
                "Different previous PDF",
            )


if __name__ == "__main__":
    if "--protocol" in sys.argv:
        render(
            [
                chapter(
                    "The blind drug identification challenge",
                    "Michał Babula  /  MOSAIC  /  Independent exploratory computational study",
                    "Prespecified protocol",
                    "This document describes the planned analysis and records verified inputs. It contains no prediction results.",
                    "Primary question",
                    "Can Google CellGemma match a given drug to its measured A549 transcriptional response among twelve masked candidates?",
                    "Study design",
                    "We compare six pairs of pharmaceutical compounds. Each compound has three starting profiles and two matched sampling seeds. The primary endpoint counts unique correct top choices among all twelve drugs at a cutoff of 8,192 generated tokens.",
                    "Sensitivity analysis",
                    "The same generation may continue to 12,000 tokens. We measure the number of additional usable predictions, the change in identification counts and the extra time. We retain incomplete trajectories for technical review.",
                    "Scope",
                    "This test uses existing laboratory measurements. It cannot resolve training overlap or establish prospective or clinical utility.",
                ),
                *common(),
                methods(),
                conclusions(),
            ],
            "reproducibility/protocol",
            "Study protocol",
        )
    else:
        check_digests(SEAL)
        check_digests(REPORT)
        data = [
            read(f"results/{p}.json")
            for p in ["primary_8192", "extended_12000", "comparison"]
        ]
        render(build(*data), "publication", "Retrospective study")
