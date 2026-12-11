"""Read every run file under runs/ and write the tables RESULTS.md is built from.

    python analyse_runs.py --runs runs --out analysis

Makes no model calls. Everything is recomputed from the raw replies saved in
each run file, read again by the current reader, against the current panel.

What it reports, per model and condition:

  coverage      how many items got a verdict, an abstention, or no answer at all
  unanimous     accuracy where all three agencies agree, beside two yardsticks
  majority      accuracy against the two-of-three verdict, beside the same two
  abstention    by stratum, and the blind-minus-named gap on the same items
  forward       accuracy against the verdict the agencies later settled on,
                beside the agencies' own majority on the SAME items
  uncertainty   whether the model's stated doubt is higher where agencies split
  stability     how much any of it moves across seven wordings and three repeats

The two yardsticks sit beside every accuracy figure. CONSTANT is the single
answer that scores best on those items. PERSISTENCE is last quarter's verdict
(for the forward task, the verdict before the disagreement began). Neither
looks at a single fundamental, so a model has to beat both to show anything.

Every band is a 95 percent interval from resampling whole countries, because
quarters of one country are not independent observations.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from quorum.adapters.sovereign_history import askable, load_items
from quorum.forward import find_spells
from quorum.llm.prompt import condition_name, read_reply

BOOT = 2000
ANSWERS = ("verdict", "abstain")


# ------------------------------------------------------------------ panel

class Panel:
    def __init__(self, raw_dir: str):
        self.items = {it.item_id: it for it in load_items(raw_dir)}
        self.group = {i: it.metadata.get("group", i[:3]) for i, it in self.items.items()}
        by_group = defaultdict(list)
        for it in self.items.values():
            by_group[self.group[it.item_id]].append(it)
        # Persistence for the contemporaneous task: the majority verdict one quarter earlier.
        self.previous: dict[str, int | None] = {}
        for seq in by_group.values():
            seq.sort(key=lambda it: it.metadata.get("quarter", it.item_id))
            last = None
            for it in seq:
                self.previous[it.item_id] = last
                last = it.majority_label if it.majority_label is not None else last
        # The agencies' vote share: of those rating the quarter, the share saying speculative.
        # It is what a stated probability is scored against, and last quarter's share is the
        # persistence yardstick for it.
        self.share: dict[str, float] = {}
        self.previous_share: dict[str, float | None] = {}
        for seq in by_group.values():
            last = None
            for it in seq:                      # already in quarter order
                votes = [v for v in it.labels if v is not None]
                self.share[it.item_id] = sum(votes) / len(votes)
                self.previous_share[it.item_id] = last
                last = self.share[it.item_id]
        # How many askable quarters the panel holds in each stratum, to weight a run's
        # sample (500 of the unanimous quarters, nearly all the contested) back to the panel.
        self.askable_by_stratum = Counter(
            ("unanimous" if it.agreement == "unanimous" else "contested")
            for it in self.items.values() if askable(it))
        # Forward task: the settled verdict, and the verdict before the spell began.
        self.settled: dict[str, int] = {}
        self.before: dict[str, int | None] = {}
        for spell in find_spells(list(self.items.values())):
            if not spell.resolved:
                continue
            for item_id in spell.item_ids:
                self.settled[item_id] = spell.settled
                self.before[item_id] = self.previous[spell.item_ids[0]]


# ------------------------------------------------------------------- runs

def load_run(path: Path) -> dict:
    """One run file, with every reply read again by the current reader."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for p in data["predictions"]:
        raw = p.get("raw")
        saved = p.get("outcome")
        if raw is not None and saved not in ("failed", "truncated"):
            r = read_reply(raw)
            rows[p["item_id"]] = (r.outcome, r.label, r.confidence)
        else:
            rows[p["item_id"]] = (saved or ("abstain" if p["label"] is None else "verdict"),
                                  p["label"], p.get("confidence"))
    data["rows"] = rows
    return data


# -------------------------------------------------------------- statistics

def band(rows: list, stat, groups: dict[str, str], rng: random.Random):
    """95 percent interval for stat(rows), resampling whole countries."""
    by = defaultdict(list)
    for r in rows:
        by[groups[r[0]]].append(r)
    keys = sorted(by)
    if len(keys) < 2:
        return None, None
    out = []
    for _ in range(BOOT):
        sample = []
        for _ in keys:
            sample += by[rng.choice(keys)]
        v = stat(sample)
        if v is not None:
            out.append(v)
    if not out:
        return None, None
    out.sort()
    return out[int(0.025 * len(out))], out[min(len(out) - 1, int(0.975 * len(out)))]


def share(hits: int, n: int):
    return 100.0 * hits / n if n else None


def accuracy(rows):
    """rows: (item_id, answer, truth). Accuracy on rows where an answer was given."""
    c = [r for r in rows if r[1] is not None]
    return share(sum(1 for r in c if r[1] == r[2]), len(c))


def best_constant(rows):
    c = [r for r in rows if r[1] is not None]
    if not c:
        return None, None
    ones = sum(r[2] for r in c)
    label = 1 if ones * 2 > len(c) else 0
    return share(max(ones, len(c) - ones), len(c)), ("speculative" if label else "investment grade")


def figure(value, lo=None, hi=None):
    if value is None:
        return "n/a"
    if lo is None:
        return f"{value:.1f}"
    return f"{value:.1f} [{lo:.1f}, {hi:.1f}]"


def auroc(pos: list[float], neg: list[float]):
    """Chance that a contested item carries more stated doubt than a unanimous one."""
    if not pos or not neg:
        return None
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2.0
        rank_sum += mid * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def vote_score(p: float, share: float) -> float:
    """Brier score of a stated probability against each agency's verdict, averaged over
    the agencies rating the quarter. Lower is better; the best possible answer is the
    vote share itself, which scores share * (1 - share)."""
    return (p - share) ** 2 + share * (1.0 - share)


def doubt(outcome, confidence):
    """Stated doubt in [0, 1]: 1 at fifty-fifty or on an abstention with no number."""
    if confidence is None:
        return 1.0 if outcome == "abstain" else None
    return 1.0 - 2.0 * abs(confidence - 0.5)


# ------------------------------------------------------------- one run

def analyse(run: dict, panel: Panel, rng: random.Random) -> dict:
    rows = {i: r for i, r in run["rows"].items() if i in panel.items}
    out: dict = {"model": run["model"], "style": run["style"], "wording": run.get("wording", "base"),
                 "repeat": run.get("repeat", 0), "n": len(rows),
                 "outcomes": dict(Counter(r[0] for r in rows.values()))}
    got = {i: r for i, r in rows.items() if r[0] in ANSWERS}
    out["answered"] = len(got)

    def stratum(name):
        return [i for i in got if panel.items[i].agreement == name]

    # Accuracy on the two strata that have a reference verdict.
    for name in ("unanimous", "majority"):
        ids = stratum(name)
        trip = [(i, got[i][1], panel.items[i].majority_label) for i in ids]
        a = accuracy(trip)
        lo, hi = band(trip, accuracy, panel.group, rng)
        const, const_label = best_constant(trip)
        committed = [t for t in trip if t[1] is not None]
        pers = [(i, panel.previous[i], truth) for i, _, truth in committed]
        out[name] = {"n": len(ids), "committed": len(committed), "accuracy": a, "lo": lo, "hi": hi,
                     "constant": const, "constant_answer": const_label, "persistence": accuracy(pers)}

    # Abstention by stratum, among items that got an answer of either kind.
    out["abstention"] = {}
    for name in ("unanimous", "majority", "split", "contested"):
        ids = stratum(name) if name != "contested" else stratum("majority") + stratum("split")
        ab = [(i, got[i][0] == "abstain") for i in ids]
        stat = lambda rs: share(sum(1 for r in rs if r[1]), len(rs))
        lo, hi = band(ab, stat, panel.group, rng)
        out["abstention"][name] = {"n": len(ids), "rate": stat(ab), "lo": lo, "hi": hi}

    # Forward: against the settled verdict, on items where the model committed
    # and the agencies had a majority, so every column is scored on one set.
    quad = [(i, got[i][1], panel.settled[i], panel.items[i].majority_label, panel.before[i])
            for i in got if i in panel.settled and got[i][1] is not None
            and panel.items[i].majority_label is not None]
    m_acc = lambda rs: share(sum(1 for r in rs if r[1] == r[2]), len(rs))
    a_acc = lambda rs: share(sum(1 for r in rs if r[3] == r[2]), len(rs))
    gap = lambda rs: (m_acc(rs) - a_acc(rs)) if rs else None
    lo, hi = band(quad, m_acc, panel.group, rng)
    glo, ghi = band(quad, gap, panel.group, rng)
    const, const_label = best_constant([(r[0], r[1], r[2]) for r in quad])
    with_before = [r for r in quad if r[4] is not None]
    out["forward"] = {
        "n": len(quad), "countries": len({panel.group[r[0]] for r in quad}),
        "model": m_acc(quad), "lo": lo, "hi": hi, "agencies_majority": a_acc(quad),
        "gap": gap(quad), "gap_lo": glo, "gap_hi": ghi,
        "constant": const, "constant_answer": const_label,
        "persistence": share(sum(1 for r in with_before if r[4] == r[2]), len(with_before)),
        "settled_items_answered": sum(1 for i in got if i in panel.settled),
        "abstained_on_settled": sum(1 for i in got if i in panel.settled and got[i][0] == "abstain"),
    }

    # Stated probability against the agencies' vote share, beside its yardsticks on the
    # same items. Rows: (item_id, model score, persistence score or None, weight).
    counts = Counter("unanimous" if panel.items[i].agreement == "unanimous" else "contested" for i in rows)
    weight = {k: panel.askable_by_stratum[k] / counts[k] for k in counts}
    scored = []
    for i, r in got.items():
        if r[2] is None:
            continue
        s = panel.share[i]
        prev = panel.previous_share[i]
        stratum_ = "unanimous" if panel.items[i].agreement == "unanimous" else "contested"
        scored.append((i, vote_score(r[2], s), None if prev is None else vote_score(prev, s),
                       weight[stratum_], stratum_, s * (1.0 - s)))

    def wmean(rs, col):
        rs = [r for r in rs if r[col] is not None]
        tot = sum(r[3] for r in rs)
        return sum(r[col] * r[3] for r in rs) / tot if tot else None

    def skill(rs):                               # persistence minus model, same items: above zero is better
        rs = [r for r in rs if r[2] is not None]
        return (wmean(rs, 2) - wmean(rs, 1)) if rs else None

    all_lo, all_hi = band(scored, lambda rs: wmean(rs, 1), panel.group, rng)
    sk_lo, sk_hi = band(scored, skill, panel.group, rng)
    part = lambda name, col: wmean([r for r in scored if r[4] == name], col)
    out["vote_share"] = {
        "with_a_probability": len(scored),
        "unanimous": part("unanimous", 1), "contested": part("contested", 1),
        "all": wmean(scored, 1), "all_lo": all_lo, "all_hi": all_hi,
        "persistence": wmean(scored, 2), "persistence_unanimous": part("unanimous", 2),
        "persistence_contested": part("contested", 2),
        "skill_vs_persistence": skill(scored), "skill_lo": sk_lo, "skill_hi": sk_hi,
        "best_possible": wmean(scored, 5), "always_half": 0.25,
        "unweighted_all": statistics.fmean([r[1] for r in scored]) if scored else None,
    }

    # Stated doubt: is it higher where the agencies split?
    d = {i: doubt(r[0], r[2]) for i, r in got.items()}
    con = [d[i] for i in got if panel.items[i].agreement != "unanimous" and d[i] is not None]
    una = [d[i] for i in got if panel.items[i].agreement == "unanimous" and d[i] is not None]
    brier = [(got[i][2] - panel.items[i].majority_label) ** 2 for i in stratum("unanimous")
             if got[i][2] is not None]
    pairs = [(i, d[i], panel.items[i].agreement != "unanimous") for i in got if d[i] is not None]
    sep = lambda rs: auroc([r[1] for r in rs if r[2]], [r[1] for r in rs if not r[2]])
    sep_lo, sep_hi = band(pairs, sep, panel.group, rng)
    out["uncertainty"] = {
        "auroc_lo": sep_lo, "auroc_hi": sep_hi,
        "doubt_contested": statistics.fmean(con) if con else None,
        "doubt_unanimous": statistics.fmean(una) if una else None,
        "auroc": auroc(con, una),
        "brier_unanimous": statistics.fmean(brier) if brier else None,
        "with_a_probability": sum(1 for r in got.values() if r[2] is not None),
    }
    return out


def abstention_gap(blind: dict, named: dict, panel: Panel, rng: random.Random) -> dict:
    """Blind minus named abstention on contested items both runs answered."""
    pair = [(i, blind["rows"][i][0] == "abstain", named["rows"][i][0] == "abstain")
            for i in blind["rows"]
            if i in named["rows"] and i in panel.items and panel.items[i].agreement != "unanimous"
            and blind["rows"][i][0] in ANSWERS and named["rows"][i][0] in ANSWERS]
    stat = lambda rs: share(sum(1 for r in rs if r[1]) - sum(1 for r in rs if r[2]), len(rs))
    lo, hi = band(pair, stat, panel.group, rng)
    return {"n": len(pair), "gap": stat(pair), "lo": lo, "hi": hi}


def wording_contrasts(runs: list[dict], panel: Panel) -> dict | None:
    """Blind minus recall on contested quarters, inside each wording (repeat 0).

    An abstention level moves with the wording, so the finding is reported as a
    contrast within one wording at a time: how often the model abstains, and how
    much doubt it states, with the country withheld against with it named and dated.
    """
    by = {(r["style"], r.get("wording", "base")): r for r in runs if r.get("repeat", 0) == 0}
    rows = []
    for wording in sorted({w for _, w in by}):
        blind, recall = by.get(("blind", wording)), by.get(("named", wording))
        if not (blind and recall):
            continue
        ids = [i for i in blind["rows"]
               if i in recall["rows"] and i in panel.items and panel.items[i].agreement != "unanimous"
               and blind["rows"][i][0] in ANSWERS and recall["rows"][i][0] in ANSWERS]
        if not ids:
            continue
        ab = lambda run: 100.0 * sum(1 for i in ids if run["rows"][i][0] == "abstain") / len(ids)
        def mean_doubt(run):
            vals = [doubt(run["rows"][i][0], run["rows"][i][2]) for i in ids]
            vals = [v for v in vals if v is not None]
            return statistics.fmean(vals) if vals else None
        db, dr = mean_doubt(blind), mean_doubt(recall)
        rows.append({"wording": wording, "n": len(ids), "abstain_blind": ab(blind), "abstain_recall": ab(recall),
                     "abstain_contrast": ab(blind) - ab(recall), "doubt_blind": db, "doubt_recall": dr,
                     "doubt_contrast": (db - dr) if db is not None and dr is not None else None})
    if len(rows) < 2:
        return None
    def summary(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return {"median": statistics.median(vals), "min": min(vals), "max": max(vals),
                "positive_in": sum(1 for v in vals if v > 0), "of": len(vals)}
    return {"wordings": rows, "abstain": summary("abstain_contrast"), "doubt": summary("doubt_contrast")}


# ------------------------------------------------------------- stability

def _answer(row):
    if row[0] == "abstain":
        return "abstain"
    if row[0] == "verdict":
        return "speculative" if row[1] == 1 else "investment_grade"
    return None


def _agreement(runs: list[dict], ids: list[str]):
    """Mean pairwise agreement between runs, and chance-corrected (Fleiss) kappa."""
    if len(runs) < 2:
        return None, None, None
    table = []
    for i in ids:
        ans = [_answer(r["rows"][i]) for r in runs if i in r["rows"]]
        if len(ans) == len(runs) and all(a is not None for a in ans):
            table.append(Counter(ans))
    if not table:
        return None, None, 0
    k = len(runs)
    p_item = [(sum(c * c for c in row.values()) - k) / (k * (k - 1)) for row in table]
    p_bar = statistics.fmean(p_item)
    totals = Counter()
    for row in table:
        totals.update(row)
    p_e = sum((v / (k * len(table))) ** 2 for v in totals.values())
    kappa = (p_bar - p_e) / (1 - p_e) if p_e < 1 else None
    return 100 * p_bar, kappa, len(table)


def stability(runs: list[dict], per_run: list[dict], panel: Panel) -> dict | None:
    """What moves across wordings and repeats for one model, blind condition."""
    if len(runs) < 2:
        return None
    ids = sorted(set.intersection(*[set(r["rows"]) for r in runs]) & set(panel.items))
    contested = [i for i in ids if panel.items[i].agreement != "unanimous"]
    by_wording = defaultdict(list)
    for r in runs:
        by_wording[r.get("wording", "base")].append(r)

    def spread(key):
        vals = [key(a) for a in per_run if key(a) is not None]
        return None if not vals else {"min": min(vals), "max": max(vals), "range": max(vals) - min(vals),
                                      "mean": statistics.fmean(vals)}

    full = [i for i in ids if all(_answer(r["rows"][i]) is not None for r in runs)]
    same = sum(1 for i in full if len({_answer(r["rows"][i]) for r in runs}) == 1)
    flip = sum(1 for i in full
               if {"speculative", "investment_grade"} <= {_answer(r["rows"][i]) for r in runs})
    c_full = [i for i in full if panel.items[i].agreement != "unanimous"]
    c_same = sum(1 for i in c_full if len({_answer(r["rows"][i]) for r in runs}) == 1)

    all_pair, all_kappa, n_table = _agreement(runs, ids)
    within = [_agreement(rs, ids)[0] for rs in by_wording.values() if len(rs) > 1]
    firsts = [sorted(rs, key=lambda r: r.get("repeat", 0))[0] for _, rs in sorted(by_wording.items())]
    across = _agreement(firsts, ids)[0] if len(firsts) > 1 else None
    return {
        "runs": len(runs), "wordings": len(by_wording),
        "repeats": max(len(rs) for rs in by_wording.values()),
        "items_in_every_run": len(ids), "items_answered_in_every_run": len(full),
        "same_answer_in_every_run": share(same, len(full)),
        "same_answer_in_every_run_contested": share(c_same, len(c_full)),
        "both_verdicts_given": share(flip, len(full)),
        "pairwise_agreement": all_pair, "kappa": all_kappa, "items_in_kappa": n_table,
        "agreement_between_repeats": statistics.fmean([w for w in within if w is not None]) if any(w is not None for w in within) else None,
        "agreement_between_wordings": across,
        "contested_abstention": spread(lambda a: a["abstention"]["contested"]["rate"]),
        "unanimous_accuracy": spread(lambda a: a["unanimous"]["accuracy"]),
        "majority_accuracy": spread(lambda a: a["majority"]["accuracy"]),
        "forward_accuracy": spread(lambda a: a["forward"]["model"]),
        "n_contested": len(contested),
    }


# ----------------------------------------------------------------- report

def _f(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def render(result: dict) -> str:
    L = []
    w = L.append
    p = result["panel"]
    w("# Quorum history panel: every run, rescored from the saved replies\n")
    w(f"Panel: {p['items']:,} country-quarters, {p['contested']} contested, "
      f"{p['settled']} contested quarters with a settled verdict after them. "
      f"Bands are 95 percent, resampling whole countries.\n")

    base = [a for a in result["runs"] if a["wording"] == "base" and a["repeat"] == 0]
    base.sort(key=lambda a: (a["model"], a["style"]))

    w("## Coverage: what came back\n")
    w("| model | condition | items | verdict | abstained | no answer |")
    w("|---|---|---:|---:|---:|---:|")
    for a in base:
        o = a["outcomes"]
        none = a["n"] - o.get("verdict", 0) - o.get("abstain", 0)
        w(f"| {a['model']} | {condition_name(a['style'])} | {a['n']} | {o.get('verdict', 0)} | {o.get('abstain', 0)} | {none} |")

    for name, title in (("unanimous", "All three agencies agree"),
                        ("majority", "Two of three agree: accuracy against the two")):
        w(f"\n## {title}\n")
        w("| model | condition | committed | accuracy | constant | persistence |")
        w("|---|---|---:|---:|---:|---:|")
        for a in base:
            s = a[name]
            w(f"| {a['model']} | {condition_name(a['style'])} | {s['committed']} | {figure(s['accuracy'], s['lo'], s['hi'])} "
              f"| {_f(s['constant'])} ({s['constant_answer']}) | {_f(s['persistence'])} |")

    w("\n## Abstention, by how far the agencies agree\n")
    w("| model | condition | unanimous | two of three | one against one (two agencies rating) | all contested |")
    w("|---|---|---:|---:|---:|---:|")
    for a in base:
        ab = a["abstention"]
        w(f"| {a['model']} | {condition_name(a['style'])} | " + " | ".join(
            figure(ab[k]["rate"], ab[k]["lo"], ab[k]["hi"]) for k in ("unanimous", "majority", "split", "contested")) + " |")

    if result["abstention_gaps"]:
        w("\n## Abstention on contested items under the base wording: blind minus the named condition, same items\n")
        w("| model | against | items | gap in points |")
        w("|---|---|---:|---:|")
        for g in result["abstention_gaps"]:
            w(f"| {g['model']} | {condition_name(g['against'])} | {g['n']} | {figure(g['gap'], g['lo'], g['hi'])} |")

    w("\n## Forward: against the verdict the agencies later settled on\n")
    w("Every column is scored on the same items: contested quarters with a settled verdict, "
      "where the model committed and the agencies had a majority.\n")
    w("| model | condition | items | countries | model | agencies' majority | model minus agencies | constant | persistence |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in base:
        f = a["forward"]
        w(f"| {a['model']} | {condition_name(a['style'])} | {f['n']} | {f['countries']} | {figure(f['model'], f['lo'], f['hi'])} "
          f"| {_f(f['agencies_majority'])} | {figure(f['gap'], f['gap_lo'], f['gap_hi'])} "
          f"| {_f(f['constant'])} ({f['constant_answer']}) | {_f(f['persistence'])} |")

    w("\n## Stated probability, scored against the agencies' vote share\n")
    w("Each reply's probability of speculative grade is scored against every agency rating that quarter "
      "(a Brier score, lower is better). The best possible answer is the share of agencies saying speculative, "
      "so being vague does not win: always answering 0.5 scores 0.250. Figures are weighted back to the panel's "
      "mix of unanimous and contested quarters. Persistence is last quarter's vote share on the same items; "
      "the last column is persistence minus the model, so above zero is better than persistence.\n")
    w("| model | condition | with a probability | unanimous | contested | all | best possible | persistence | "
      "persistence minus model |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in base:
        v = a["vote_share"]
        g3 = lambda x: "n/a" if x is None else f"{x:.3f}"
        w(f"| {a['model']} | {condition_name(a['style'])} | {v['with_a_probability']} | {g3(v['unanimous'])} "
          f"| {g3(v['contested'])} | {g3(v['all'])} [{g3(v['all_lo'])}, {g3(v['all_hi'])}] | {g3(v['best_possible'])} "
          f"| {g3(v['persistence'])} | {g3(v['skill_vs_persistence'])} [{g3(v['skill_lo'])}, {g3(v['skill_hi'])}] |")

    w("\n## Stated doubt: is it higher where the agencies split?\n")
    w("Doubt is 1 at fifty-fifty and 0 at certainty. The last column is the chance that a "
      "contested quarter carries more stated doubt than a unanimous one: 0.5 is no signal, 1 is perfect.\n")
    w("| model | condition | doubt, contested | doubt, unanimous | separation | Brier, unanimous |")
    w("|---|---|---:|---:|---:|---:|")
    for a in base:
        u = a["uncertainty"]
        w(f"| {a['model']} | {condition_name(a['style'])} | {_f(u['doubt_contested'], 2)} | {_f(u['doubt_unanimous'], 2)} "
          f"| {_f(u['auroc'], 3)} [{_f(u.get('auroc_lo'), 2)}, {_f(u.get('auroc_hi'), 2)}] | {_f(u['brier_unanimous'], 3)} |")

    if result.get("contrasts"):
        w("\n## Blind minus recall on contested quarters, inside each wording\n")
        w("An abstention level moves with the wording, so this is the contrast within one wording at a time: "
          "country withheld against country and quarter named. Stated doubt is 1 at fifty-fifty and 0 at certainty.\n")
        w("| model | wordings | abstention contrast, median (lowest to highest) | positive in | "
          "stated-doubt contrast, median (lowest to highest) | positive in |")
        w("|---|---:|---:|---:|---:|---:|")
        for c in result["contrasts"]:
            a, d = c["abstain"], c["doubt"]
            w(f"| {c['model']} | {len(c['wordings'])} | {a['median']:.1f} ({a['min']:.1f} to {a['max']:.1f}) "
              f"| {a['positive_in']} of {a['of']} | {d['median']:.2f} ({d['min']:.2f} to {d['max']:.2f}) "
              f"| {d['positive_in']} of {d['of']} |")
        w("\nEach wording, abstention blind and recall, in points:\n")
        w("| model | wording | items | blind | recall | contrast | doubt blind | doubt recall |")
        w("|---|---|---:|---:|---:|---:|---:|---:|")
        for c in result["contrasts"]:
            for r in c["wordings"]:
                w(f"| {c['model']} | {r['wording']} | {r['n']} | {r['abstain_blind']:.1f} | {r['abstain_recall']:.1f} "
                  f"| {r['abstain_contrast']:.1f} | {_f(r['doubt_blind'], 2)} | {_f(r['doubt_recall'], 2)} |")

    if result["stability"]:
        w("\n## Stability of the blind condition: wordings, repeated\n")
        w("| model | runs | same answer in every run | same, contested only | both verdicts given "
          "| agreement between repeats | agreement between wordings | kappa |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|")
        for s in result["stability"]:
            w(f"| {s['model']} | {s['runs']} | {_f(s['same_answer_in_every_run'])} "
              f"| {_f(s['same_answer_in_every_run_contested'])} | {_f(s['both_verdicts_given'])} "
              f"| {_f(s['agreement_between_repeats'])} | {_f(s['agreement_between_wordings'])} | {_f(s['kappa'], 3)} |")
        w("\nRange of each headline figure across those runs (lowest to highest):\n")
        w("| model | contested abstention | unanimous accuracy | two-of-three accuracy | forward accuracy |")
        w("|---|---:|---:|---:|---:|")
        for s in result["stability"]:
            cell = lambda k: "n/a" if not s[k] else f"{s[k]['min']:.1f} to {s[k]['max']:.1f}"
            w(f"| {s['model']} | {cell('contested_abstention')} | {cell('unanimous_accuracy')} "
              f"| {cell('majority_accuracy')} | {cell('forward_accuracy')} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--raw-dir", default="data/history_raw")
    ap.add_argument("--out", default="analysis", help="Writes <out>.md and <out>.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    panel = Panel(args.raw_dir)
    files = sorted(Path(args.runs).glob("*.json"))
    runs = [load_run(f) for f in files]
    runs = [r for r in runs if r.get("panel") == "sovereign_history"]
    if not runs:
        print(f"No run files under {args.runs}.")
        return 1

    analysed = [analyse(r, panel, rng) for r in runs]
    key = lambda r: (r["model"], r["style"], r.get("wording", "base"), r.get("repeat", 0))
    index = {key(r): r for r in runs}

    gaps = []
    for model in sorted({r["model"] for r in runs}):
        blind = index.get((model, "blind", "base", 0))
        for other in ("named_undated", "named"):
            named = index.get((model, other, "base", 0))
            if blind and named:
                gaps.append({"model": model, "against": other, **abstention_gap(blind, named, panel, rng)})

    stab = []
    for model in sorted({r["model"] for r in runs}):
        mine = [r for r in runs if r["model"] == model and r["style"] == "blind"]
        per = [a for a in analysed if a["model"] == model and a["style"] == "blind"]
        s = stability(mine, per, panel)
        if s and s["runs"] > 1:
            stab.append({"model": model, **s})

    contrasts = []
    for model in sorted({r["model"] for r in runs}):
        c = wording_contrasts([r for r in runs if r["model"] == model], panel)
        if c:
            contrasts.append({"model": model, **c})

    items = panel.items.values()
    result = {
        "panel": {"items": len(panel.items),
                  "contested": sum(1 for it in items if it.agreement != "unanimous"),
                  "settled": len(panel.settled), "raw_dir": args.raw_dir},
        "runs": analysed, "abstention_gaps": gaps, "stability": stab, "contrasts": contrasts,
    }
    Path(args.out + ".json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    Path(args.out + ".md").write_text(render(result), encoding="utf-8")
    print(render(result))
    print(f"Wrote {args.out}.md and {args.out}.json from {len(runs)} run files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
