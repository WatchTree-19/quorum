"""Option C: blind minus recall on contested quarters, inside each of the ten wordings.

    python wording_contrast.py --runs <folder of run files> --out wording_contrast.json

Reads only saved replies (no model calls). For each model and wording it takes
the blind run and the recall run at repeat 0, keeps the contested quarters that
both answered, and reports abstention and mean stated doubt under each condition
and their difference. Every band is a 95 percent interval from resampling whole
countries (2,000 draws, seed fixed), and the same draw of countries is used for
every wording of a model, so the pooled figures are banded as one quantity.

Also checks that each run file's wording fingerprint matches data/wordings.lock.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from analyse_runs import ANSWERS, Panel, doubt, load_run

BUILT_IN = ("base", "options_reversed", "label_verdict", "item_first", "markdown", "preamble", "whitespace")
HELD_OUT = ("heldout_1", "heldout_2", "heldout_3")
DRAWS = 2000


def pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--raw-dir", default="data/history_raw")
    ap.add_argument("--out", default="wording_contrast.json")
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args(argv)

    panel = Panel(args.raw_dir)
    lock = json.loads(Path("data/wordings.lock.json").read_text(encoding="utf-8"))["sha256"]
    files = sorted(Path(args.runs).glob("*.json"))
    runs = {}
    fingerprint_faults = []
    for f in files:
        r = load_run(f)
        if r.get("repeat", 0) != 0 or r["style"] not in ("blind", "named"):
            continue
        w = r.get("wording", "base")
        fp = r.get("wording_fingerprint")
        if fp is not None and fp != lock.get(w):
            fingerprint_faults.append(f.name)
        runs[(r["model"], r["style"], w)] = (r, fp is not None)

    models = sorted({m for m, _, _ in runs})
    out = {"seed": args.seed, "draws": DRAWS, "fingerprint_faults": fingerprint_faults,
           "fingerprint_checked": sum(1 for v in runs.values() if v[1]),
           "files": len(runs), "models": {}}

    for model in models:
        wordings = [w for w in BUILT_IN + HELD_OUT if (model, "blind", w) in runs and (model, "named", w) in runs]
        # Per wording: contested items answered in both conditions, as (country, blind_abst, recall_abst, blind_doubt, recall_doubt)
        rows = {}
        for w in wordings:
            b, n = runs[(model, "blind", w)][0], runs[(model, "named", w)][0]
            ids = [i for i in b["rows"] if i in n["rows"] and i in panel.items
                   and panel.items[i].agreement != "unanimous"
                   and b["rows"][i][0] in ANSWERS and n["rows"][i][0] in ANSWERS]
            rows[w] = [(panel.group[i], b["rows"][i][0] == "abstain", n["rows"][i][0] == "abstain",
                        doubt(b["rows"][i][0], b["rows"][i][2]), doubt(n["rows"][i][0], n["rows"][i][2]))
                       for i in ids]

        def stats(rs):
            if not rs:
                return None
            ab = 100.0 * sum(r[1] for r in rs) / len(rs)
            ar = 100.0 * sum(r[2] for r in rs) / len(rs)
            db = [r[3] for r in rs if r[3] is not None]
            dr = [r[4] for r in rs if r[4] is not None]
            mdb = statistics.fmean(db) if db else None
            mdr = statistics.fmean(dr) if dr else None
            return {"n": len(rs), "abstain_blind": ab, "abstain_recall": ar, "abstain_contrast": ab - ar,
                    "doubt_blind": mdb, "doubt_recall": mdr,
                    "doubt_contrast": (mdb - mdr) if mdb is not None and mdr is not None else None}

        point = {w: stats(rows[w]) for w in wordings}

        def pooled(per):
            def mean_of(key, ws):
                vals = [per[w][key] for w in ws if per[w] and per[w][key] is not None]
                return statistics.fmean(vals) if vals else None
            return {
                "all_abstain": mean_of("abstain_contrast", wordings),
                "all_doubt": mean_of("doubt_contrast", wordings),
                "built_in_abstain": mean_of("abstain_contrast", [w for w in wordings if w in BUILT_IN]),
                "held_out_abstain": mean_of("abstain_contrast", [w for w in wordings if w in HELD_OUT]),
                "built_in_doubt": mean_of("doubt_contrast", [w for w in wordings if w in BUILT_IN]),
                "held_out_doubt": mean_of("doubt_contrast", [w for w in wordings if w in HELD_OUT]),
                "blind_abstain_spread": (max(per[w]["abstain_blind"] for w in wordings)
                                         - min(per[w]["abstain_blind"] for w in wordings)),
                "recall_abstain_spread": (max(per[w]["abstain_recall"] for w in wordings)
                                          - min(per[w]["abstain_recall"] for w in wordings)),
                "blind_doubt_spread": (max(per[w]["doubt_blind"] for w in wordings)
                                       - min(per[w]["doubt_blind"] for w in wordings)),
            }

        pool_point = pooled(point)

        # Country bootstrap: one draw of countries applied to every wording.
        by_country = {w: defaultdict(list) for w in wordings}
        for w in wordings:
            for r in rows[w]:
                by_country[w][r[0]].append(r)
        countries = sorted({c for w in wordings for c in by_country[w]})
        rng = random.Random(f"{args.seed}|{model}")
        boot_w = {w: {"abstain_contrast": [], "doubt_contrast": [], "abstain_blind": [], "abstain_recall": []}
                  for w in wordings}
        boot_p = defaultdict(list)
        for _ in range(DRAWS):
            draw = [rng.choice(countries) for _ in countries]
            per = {}
            for w in wordings:
                rs = [r for c in draw for r in by_country[w].get(c, [])]
                per[w] = stats(rs)
                if per[w]:
                    for k in boot_w[w]:
                        if per[w][k] is not None:
                            boot_w[w][k].append(per[w][k])
            if all(per[w] for w in wordings):
                for k, v in pooled(per).items():
                    if v is not None:
                        boot_p[k].append(v)

        def band(vals):
            vals = sorted(vals)
            return [pct(vals, 0.025), pct(vals, 0.975)] if vals else [None, None]

        res = {"wordings": {}, "pooled": {}, "countries": len(countries)}
        for w in wordings:
            res["wordings"][w] = {**point[w], **{k + "_band": band(v) for k, v in boot_w[w].items()},
                                  "author": "Data room" if w in HELD_OUT else "Pickup"}
        for k, v in pool_point.items():
            res["pooled"][k] = v
            res["pooled"][k + "_band"] = band(boot_p[k])
        res["direction_holds_in"] = sum(1 for w in wordings if point[w]["abstain_contrast"] > 0)
        res["direction_band_clear_in"] = sum(1 for w in wordings
                                             if res["wordings"][w]["abstain_contrast_band"][0] > 0)
        res["doubt_direction_holds_in"] = sum(1 for w in wordings if (point[w]["doubt_contrast"] or 0) > 0)
        res["n_wordings"] = len(wordings)
        out["models"][model] = res

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"files": out["files"], "fingerprint_checked": out["fingerprint_checked"],
                      "fingerprint_faults": fingerprint_faults}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
