"""Option C follow-ups asked by the referee (X82), from the same run files as wording_contrast.py.

    python option_c_followups.py --runs <folder of run files> --out option_c_followups.json

1. Stated doubt per wording: blind minus recall, with a band over whole countries, its
   direction, and its spread across wordings against the abstention contrast's. The two
   are on different scales (points against a 0 to 1 doubt), so the spread is compared
   relative to each model's own pooled contrast: range across wordings over |pooled mean|.
2. DeepSeek V3.2 pooled over the wordings where it abstains at all.
3. Quarters gained: contested quarters with a majority of the day that the model abstains
   on blind and answers under recall. Its recall accuracy there, beside always "investment
   grade" and last quarter's majority on the same quarters, and beside its recall accuracy
   on the contested quarters it answers in both conditions.

Every pooled figure is a mean over wordings, each weighted equally. Bands resample the
27 countries, one draw applied to every wording of a model. Run-to-run noise is not in them.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from analyse_runs import ANSWERS, Panel, doubt, load_run
from wording_contrast import BUILT_IN, DRAWS, LATER, pct

IG = 0                     # labels: 1 is speculative grade, 0 investment grade


def band(vals):
    vals = sorted(v for v in vals if v is not None)
    return [pct(vals, 0.025), pct(vals, 0.975)] if vals else [None, None]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--raw-dir", default="data/history_raw")
    ap.add_argument("--out", default="option_c_followups.json")
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args(argv)

    panel = Panel(args.raw_dir)
    runs, ids_of = {}, {}
    for f in sorted(Path(args.runs).glob("*.json")):
        r = load_run(f)
        if r.get("repeat", 0) != 0 or r["style"] not in ("blind", "named"):
            continue
        w = r.get("wording", "base")
        runs[(r["model"], r["style"], w)] = r
        ids_of.setdefault(r["model"], set()).add((r["model_id"], r.get("provider"), r.get("prompt_version"),
                                                  json.dumps(r.get("temperature"), sort_keys=True),
                                                  (r.get("run") or {}).get("started_utc") or (r.get("run") or {}).get("started")))

    out = {"models": {}, "note": __doc__.strip().splitlines()[0]}
    for model in sorted({m for m, _, _ in runs}):
        wordings = [w for w in BUILT_IN + LATER if (model, "blind", w) in runs and (model, "named", w) in runs]
        # Per wording, per contested quarter: (country, blind outcome, recall outcome, blind label,
        # recall label, blind doubt, recall doubt, majority, previous majority)
        rows = {}
        for w in wordings:
            b, n = runs[(model, "blind", w)]["rows"], runs[(model, "named", w)]["rows"]
            rows[w] = []
            for i in b:
                it = panel.items.get(i)
                if it is None or it.agreement == "unanimous" or i not in n:
                    continue
                if b[i][0] not in ANSWERS or n[i][0] not in ANSWERS:
                    continue
                rows[w].append((panel.group[i], b[i][0], n[i][0], b[i][1], n[i][1],
                                doubt(b[i][0], b[i][2]), doubt(n[i][0], n[i][2]),
                                it.majority_label, panel.previous[i]))

        def per_wording(rs):
            if not rs:
                return None
            ab = 100.0 * sum(r[1] == "abstain" for r in rs) / len(rs)
            ar = 100.0 * sum(r[2] == "abstain" for r in rs) / len(rs)
            db, dr = mean(r[5] for r in rs), mean(r[6] for r in rs)
            gained = [r for r in rs if r[1] == "abstain" and r[2] == "verdict" and r[7] is not None]
            kept = [r for r in rs if r[1] == "verdict" and r[2] == "verdict" and r[7] is not None]
            pers = [r for r in gained if r[8] is not None]
            acc = lambda xs, f: (100.0 * sum(f(r) for r in xs) / len(xs)) if xs else None
            return {
                "n": len(rs), "abstain_contrast": ab - ar,
                "doubt_blind": db, "doubt_recall": dr,
                "doubt_contrast": (db - dr) if db is not None and dr is not None else None,
                "gained_n": len(gained),
                "gained_recall_acc": acc(gained, lambda r: r[4] == r[7]),
                "gained_always_ig": acc(gained, lambda r: r[7] == IG),
                "gained_persistence_n": len(pers),
                "gained_persistence": acc(pers, lambda r: r[8] == r[7]),
                "kept_n": len(kept),
                "kept_recall_acc": acc(kept, lambda r: r[4] == r[7]),
                "kept_blind_acc": acc(kept, lambda r: r[3] == r[7]),
            }

        def pooled(per, ws):
            keys = ("abstain_contrast", "doubt_contrast", "gained_recall_acc", "gained_always_ig",
                    "gained_persistence", "kept_recall_acc", "kept_blind_acc")
            res = {k: mean(per[w][k] for w in ws if per[w]) for k in keys}
            res["gained_minus_always_ig"] = (None if res["gained_recall_acc"] is None
                                             else res["gained_recall_acc"] - res["gained_always_ig"])
            res["gained_minus_persistence"] = (None if res["gained_recall_acc"] is None or res["gained_persistence"] is None
                                               else res["gained_recall_acc"] - res["gained_persistence"])
            return res

        point = {w: per_wording(rows[w]) for w in wordings}
        abstains = [w for w in wordings if any(r[1] == "abstain" or r[2] == "abstain" for r in rows[w])]
        sets = {"all": wordings, "where_it_abstains": abstains}

        by_c = {w: defaultdict(list) for w in wordings}
        for w in wordings:
            for r in rows[w]:
                by_c[w][r[0]].append(r)
        countries = sorted({c for w in wordings for c in by_c[w]})
        rng = random.Random(f"{args.seed}|followups|{model}")
        boot_w = {w: defaultdict(list) for w in wordings}
        boot_p = {s: defaultdict(list) for s in sets}
        for _ in range(DRAWS):
            draw = [rng.choice(countries) for _ in countries]
            per = {w: per_wording([r for c in draw for r in by_c[w].get(c, [])]) for w in wordings}
            for w in wordings:
                if per[w]:
                    for k in ("doubt_contrast", "abstain_contrast"):
                        boot_w[w][k].append(per[w][k])
            for s, ws in sets.items():
                if all(per[w] for w in ws):
                    for k, v in pooled(per, ws).items():
                        boot_p[s][k].append(v)

        res = {"countries": len(countries), "runs": sorted(list(x) for x in ids_of[model]), "wordings": {}, "pooled": {}}
        for w in wordings:
            p = point[w]
            res["wordings"][w] = {**p, "doubt_contrast_band": band(boot_w[w]["doubt_contrast"]),
                                  "abstain_contrast_band": band(boot_w[w]["abstain_contrast"])}
        for s, ws in sets.items():
            pp = pooled(point, ws)
            res["pooled"][s] = {"wordings": ws, **pp, **{k + "_band": band(v) for k, v in boot_p[s].items()},
                                "gained_n_total": sum(point[w]["gained_n"] for w in ws)}
        ac = [point[w]["abstain_contrast"] for w in wordings]
        dc = [point[w]["doubt_contrast"] for w in wordings if point[w]["doubt_contrast"] is not None]
        pa, pd = res["pooled"]["all"]["abstain_contrast"], res["pooled"]["all"]["doubt_contrast"]
        res["spread"] = {
            "abstain_range": [min(ac), max(ac)], "doubt_range": [min(dc), max(dc)],
            "abstain_relative": (max(ac) - min(ac)) / abs(pa) if pa else None,
            "doubt_relative": (max(dc) - min(dc)) / abs(pd) if pd else None,
        }
        res["doubt_direction"] = {
            "above_zero": sum(1 for x in dc if x > 0), "below_zero": sum(1 for x in dc if x < 0),
            "band_clear_above": sum(1 for w in wordings if (res["wordings"][w]["doubt_contrast_band"][0] or 0) > 0),
            "band_clear_below": sum(1 for w in wordings if (res["wordings"][w]["doubt_contrast_band"][1] or 0) < 0),
        }
        out["models"][model] = res

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
