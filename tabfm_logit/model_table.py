"""
The table of foundation models in the README. docs/models.json holds one entry per
model; the README section between the model-table markers is written from it.

Add or refresh a model after its runs (README, "Adding a model"):
    python -m tabfm_logit.model_table add --model tabpfn35 --name "TabPFN-3.5" \\
        --released 2026-09 --url https://arxiv.org/abs/2609.17895 --access "public weights, license to accept"
Rewrite the README section only:
    python -m tabfm_logit.model_table render

``add`` reads results/ (or --results): the raw model's test predictions and the ten
TabFM-Logit replicates on all five splits. It stops if a cell breaks the cost
monotonicity guarantee. Intervals resample test respondents, households or subjects,
and rows on the row-level splits (2,000 resamples).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "paper")]

from common import SEEDS, boot_mean, groups, interval, pp  # noqa: E402

DATA, README = ROOT / "docs" / "models.json", ROOT / "README.md"
START, END = "<!-- model-table:start (written by tabfm_logit/model_table.py) -->", "<!-- model-table:end -->"
NEW = {"swissmetro_resp": "Swissmetro, new respondents", "lpmc_hh": "LPMC, new households",
       "iot_wearables": "IoT-Wearables, new subjects"}
ROW = {"swissmetro": "Swissmetro", "lpmc": "LPMC"}


def cell(res, model, ds):
    """Raw and TabFM-Logit accuracy on one split, or None if there are no runs."""
    for tag in (("gxfit5", "xfit5") if ds in NEW else ("xfit5",)):   # folds grouped by person first
        runs = [res / "runs" / f"tabfm_logit_{ds}_{model}_{tag}_seed{s}.json" for s in SEEDS]
        if all(r.exists() for r in runs):
            break
    else:
        return None
    q = np.load(res / "predictions" / f"{model}_{tag}_{ds}_test.npz")
    y, hit = q["labels"], lambda p: (p.argmax(1) == q["labels"]).astype(float)
    T = [np.load(res / "predictions" / f"{r.stem}_test.npz") for r in runs]
    J = [json.loads(r.read_text()) for r in runs]
    assert all((t["labels"] == y).all() for t in T)
    mono = min(j["audit"]["monotonicity_avg"] for j in J)
    if mono < 1:
        raise SystemExit(f"{model} on {ds}: TabFM-Logit monotonicity is {mono:.4f}, expected 1")
    ours, mnl = (np.mean([hit(t[k]) for t in T], 0) for k in ("probs", "probs_stage1"))
    d = 100 * (ours - mnl)
    out = {"raw": 100 * float(hit(q["probs"]).mean()), "tabfm_logit": 100 * float(ours.mean()), "mnl": 100 * float(mnl.mean()),
           "gain": float(d.mean()), "gain_ci": boot_mean(d, groups(ds), np.random.default_rng(0)), "folds": tag}
    info = res / "predictions" / f"{model}_{tag}_{ds}_info.json"
    old = res / "audits" / f"audit_{model}_{ds}.json"
    audit = json.loads(info.read_text()).get("audit") if info.exists() else json.loads(old.read_text()) if old.exists() else None
    if audit:
        out["raw_monotone"] = 100 * audit["monotonicity_avg"]
    return {k: round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v for k, v in out.items()}


def render(d):
    def row(m, splits):
        r, c = m["results"], []
        for ds in splits:
            x = r.get(ds)
            c.append(f"{x['raw']:.1f} → **{x['tabfm_logit']:.1f}**<br>{pp(x['gain'])} {interval(x['gain_ci'])}" if x else "n/a")
        return c

    def note(m):
        return "".join(f"<sup>{n}</sup>" for n in m.get("notes", []))

    refs = [("Multinomial logit, for reference", d["mnl"]), *((f"{k}, for reference", v) for k, v in d["references"].items())]
    M = sorted(d["models"], key=lambda m: m["released"], reverse=True)
    cells = [x for m in M for x in m["results"].values()]
    lo = [m["results"]["iot_wearables"].get("raw_monotone") for m in M if m["results"].get("iot_wearables")]
    def reference(name, x, splits, *rest):
        return "| " + " | ".join([name, *rest, *(f"{x[s]:.1f}" if s in x else "n/a" for s in splits)]) + " |"

    L = [START, "",
         f"**{len(M)} foundation models, {len(cells)} model and dataset cells.** "
         f"TabFM-Logit beats the multinomial logit in {sum(x['gain'] > 0 for x in cells)} of {len(cells)}, "
         f"with the 95% interval above zero in {sum(x['gain_ci'][0] > 0 for x in cells)}. "
         f"Demand falls as price rises in 100% of cases for TabFM-Logit with every model, "
         f"against {min(lo):.0f} to {max(lo):.0f}% for the raw models on IoT-Wearables.", "",
         "Test accuracy (%) on people the model has not seen: raw model → **TabFM-Logit**, then the gain over the multinomial logit in points with its 95% interval.", "",
         "| Foundation model | Released | Access | " + " | ".join(NEW.values()) + " | Raw model: demand falls as price rises (IoT-Wearables) |",
         "|---|---|---|" + "---|" * (len(NEW) + 1)]
    for m in M:
        rm = m["results"].get("iot_wearables", {}).get("raw_monotone")
        L.append(f"| [{m['name']}]({m['url']}){note(m)} | {m['released']} | {m['access']} | " + " | ".join(row(m, NEW)) + f" | {f'{rm:.0f}%' if rm is not None else 'n/a'} |")
    L += [reference(f"*{n}*", x, NEW, "", "") + " 100% |" for n, x in refs]
    L += ["", "<details><summary>Row-level splits, where the same people are in training and test</summary>", "",
          "| Foundation model | " + " | ".join(ROW.values()) + " |", "|---|" + "---|" * len(ROW)]
    L += [f"| {m['name']}{note(m)} | " + " | ".join(row(m, ROW)) + " |" for m in M]
    L += [reference(f"*{n}*", x, ROW) for n, x in refs] + ["", "</details>", ""]
    L += [f"<sup>{k}</sup> {v}<br>" for k, v in sorted(d["notes"].items())]
    L += ["", f"Last updated {d['updated']}.", "", END]
    t = README.read_text()
    assert t.count(START) == 1 and t.count(END) == 1, "model-table markers missing in README.md"
    README.write_text(t[:t.index(START)] + "\n".join(L) + t[t.index(END) + len(END):])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["add", "render"])
    p.add_argument("--model", help="file prefix of the runs, e.g. tabpfn35")
    p.add_argument("--name")
    p.add_argument("--released", help="YYYY-MM")
    p.add_argument("--url")
    p.add_argument("--access", help="how to get the model")
    p.add_argument("--notes", nargs="*", help="keys of the footnotes in docs/models.json")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--updated", help="date shown under the table, YYYY-MM-DD (default: today)")
    a = p.parse_args()
    d = json.loads(DATA.read_text()) if DATA.exists() else {"updated": "", "mnl": {}, "references": {}, "notes": {}, "models": []}
    if a.command == "add":
        import datetime
        if not a.model:
            p.error("add needs --model")
        m = next((x for x in d["models"] if x["model"] == a.model), None)
        if m is None:
            if not all((a.name, a.released, a.url, a.access)):
                p.error("a new model needs --name, --released, --url and --access")
            m = {"model": a.model, "notes": []}
            d["models"].append(m)
        m.update({k: v for k, v in (("name", a.name), ("released", a.released), ("url", a.url), ("access", a.access), ("notes", a.notes)) if v is not None})
        res = {ds: cell(a.results.resolve(), a.model, ds) for ds in (*NEW, *ROW)}
        m["results"] = {ds: r for ds, r in res.items() if r}
        if not m["results"]:
            raise SystemExit(f"no finished runs for {a.model} in {a.results}")
        for ds, r in m["results"].items():
            d["mnl"].setdefault(ds, r["mnl"])
            assert abs(d["mnl"][ds] - r["mnl"]) < 0.01, f"the logit differs from the other models' runs on {ds}"
            print(f"{a.model:10s} {ds:16s} raw {r['raw']:.1f}  TabFM-Logit {r['tabfm_logit']:.1f}  gain {pp(r['gain'])} {interval(r['gain_ci'])}  folds {r['folds']}")
        print("no runs for:", [ds for ds, r in res.items() if not r] or "none")
        d["updated"] = a.updated or datetime.date.today().isoformat()
        DATA.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    render(d)
