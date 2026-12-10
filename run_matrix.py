"""Run several models through the history panel: every condition, and the stability grid.

    python run_matrix.py discover                      # which keys are set, which models answer
    python run_matrix.py run --models models.json      # the three conditions for each model
    python run_matrix.py stability --models models.json  # seven wordings by three repeats, blind

models.json is a list of {"provider": ..., "model": ..., "label": ...}; add
"stability": true to the models the stability grid should cover. Keys are read
from the environment and never written anywhere: discover reports only whether
each variable is set.

Every run is one JSON file under --out-dir, named for the model, the condition,
the wording and the repeat. Each holds the raw reply and the outcome of every
item, so analyse_runs.py can rescore everything without a single new call.
Calls are made in parallel and cached; a run that stops can be started again
and picks up where it left off.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from quorum import compute_scorecard
from quorum.adapters.sovereign_history import askable, load_items
from quorum.llm import PromptStyle, answered, build_prompt, run_model
from quorum.llm.prompt import PROMPT_VERSION, SYSTEM, WORDINGS, read_reply
from quorum.llm.providers import REQUIRED_ENV, ProviderError, get_provider, missing_env
from quorum.llm.runner import fetch
from run_llm_history import stratified

STYLES = ("blind", "named_undated", "named")
PROBE = ('Reply with exactly this JSON and nothing else: '
         '{"answer": "abstain", "probability_speculative": 0.5, "reason": "probe"}')


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def _provider(spec: dict, max_tokens: int):
    p = get_provider(spec["provider"], spec["model"])
    if hasattr(p, "max_tokens"):
        p.max_tokens = int(spec.get("max_tokens") or max_tokens)   # a model's own cap, if it has one
    return p


def work_set(raw_dir: str, unanimous: int, seed: int, limit: int | None = None):
    items = load_items(raw_dir)
    pool = [it for it in items if askable(it)]
    work, n_con, n_kept, n_unan = stratified(pool, unanimous, seed)
    if limit:
        work = work[:limit]
    return items, work, {"contested_scored": n_con, "unanimous_scored": n_kept,
                         "unanimous_available": n_unan, "seed": seed,
                         "panel_total": len(items), "left_out_lacking_a_fundamental": len(items) - len(pool)}


# ---------------------------------------------------------------- discover

def discover(args) -> int:
    report: dict = {"prompt_version": PROMPT_VERSION, "providers": {}}
    for name in ("anthropic", "azure", "bedrock", "openai", "gemini"):
        miss = missing_env(name)
        entry: dict = {"needs": list(REQUIRED_ENV[name]), "missing": miss}
        if not miss:
            p = get_provider(name)
            lister = getattr(p, "list_models", None)
            if lister:
                try:
                    entry["models"] = sorted(lister())
                except ProviderError as exc:
                    entry["list_error"] = str(exc)[:300]
        report["providers"][name] = entry
        state = "ready" if not miss else "not set: " + ", ".join(miss)
        print(f"{name:10s} {state}   models listed: {len(entry.get('models', []))}")

    probes = []
    if args.models and Path(args.models).exists():
        for spec in json.loads(Path(args.models).read_text(encoding="utf-8")):
            probes.append(probe(spec, args.max_tokens))
            last = probes[-1]
            print(f"  probe {spec['provider']}:{spec['model']}: {last['result']}")
    report["probes"] = probes
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nWrote {args.out} (no keys in it).")
    return 0


def probe(spec: dict, max_tokens: int) -> dict:
    """One tiny call: does this model answer, and can its reply be read?"""
    out = {"provider": spec["provider"], "model": spec["model"]}
    miss = missing_env(spec["provider"])
    if miss:
        return {**out, "result": "key not set: " + ", ".join(miss)}
    p = _provider(spec, max_tokens)
    started = time.time()
    try:
        text = p.complete(SYSTEM, PROBE)
    except ProviderError as exc:
        return {**out, "result": "FAILED", "error": str(exc)[:300]}
    r = read_reply(text)
    ok = r.outcome in ("abstain", "verdict")
    return {**out, "result": "ok" if ok else f"answered but read as {r.outcome}", "usage": p.last_usage,
            "seconds": round(time.time() - started, 1), "stop": p.last_stop, "reply": text[:200]}


# --------------------------------------------------------------------- run

def warm(spec: dict, style: PromptStyle, work, cache: Path, wording: str, repeat: int,
         workers: int, max_tokens: int) -> tuple[int, int, list[str]]:
    """Fill the cache for one run in parallel. Returns (called, failed, error samples)."""
    prompts = sorted({build_prompt(it, style, wording) for it in work})
    probe_p = _provider(spec, max_tokens)
    todo = [q for q in prompts if not (cache / f"{_key(probe_p, style, q, repeat)}.json").exists()]
    if not todo:
        return 0, 0, []
    failed: list[str] = []

    def one(q: str) -> bool:
        p = _provider(spec, max_tokens)          # one provider per call: no shared state
        _, _, _, err, _ = fetch(p, style, q, cache, repeat)
        if err:
            failed.append(err)
        return err is None

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ok in pool.map(one, todo):
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"\r    {done}/{len(todo)} calls, {len(failed)} failed", end="", file=sys.stderr, flush=True)
    print("", file=sys.stderr)
    return len(todo) - len(failed), len(failed), failed[:3]


def _key(provider, style, prompt, repeat):
    from quorum.llm.runner import _cache_key
    return _cache_key(provider, style, prompt, repeat)


def one_run(spec: dict, style: PromptStyle, items, work, sampling: dict, args,
            wording: str = "base", repeat: int = 0) -> dict | None:
    label = spec.get("label") or spec["model"]
    name = f"{_slug(label)}__{style.value}"
    if wording != "base" or repeat:
        name += f"__{wording}__r{repeat}"
    out = Path(args.out_dir) / f"{name}.json"
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    called, failed, errs = warm(spec, style, work, cache, wording, repeat, args.workers, args.max_tokens)
    # A second, slower pass for whatever failed: rate limits mostly clear.
    if failed:
        time.sleep(5)
        c2, failed, errs = warm(spec, style, work, cache, wording, repeat, max(1, args.workers // 4), args.max_tokens)
        called += c2

    provider = _provider(spec, args.max_tokens)
    preds, stats = run_model(work, provider, style=style, cache_dir=cache, progress=False,
                             wording=wording, repeat=repeat)
    scored = answered(preds, stats)
    sc = compute_scorecard(work, scored)
    by_id = {it.item_id: it for it in work}
    payload = {
        "model": label, "provider": spec["provider"], "model_id": spec["model"],
        "style": style.value, "wording": wording, "repeat": repeat,
        "panel": "sovereign_history", "raw_dir": args.raw_dir, "prompt_version": PROMPT_VERSION,
        "max_tokens": getattr(provider, "max_tokens", None), "sampling": sampling,
        "tokens": {"input": stats.input_tokens, "output": stats.output_tokens,
                   "distinct_prompts_counted": stats.prompts_with_usage},
        "temperature": "0" if getattr(provider, "send_temperature", False) else "provider default", "n_items": len(work),
        "overall_accuracy": sc.overall_accuracy,
        "headline_contested_accuracy": sc.headline,
        "strata": {n: {"n": s.n, "scored": s.scored, "accuracy": s.accuracy, "abstain_rate": s.abstain_rate}
                   for n, s in sc.strata.items()},
        "predictions": [
            {"item_id": p.item_id, "label": p.label, "confidence": p.confidence,
             "agreement": by_id[p.item_id].agreement, "reference": by_id[p.item_id].majority_label,
             "outcome": stats.outcomes[p.item_id], "raw": stats.replies[p.item_id]}
            for p in preds
        ],
        "run": {"called": called, "errors": stats.errors, "unparseable": stats.unparseable,
                "empty": stats.empty, "truncated": stats.truncated, "not_answers": stats.not_answers,
                "abstained": stats.abstained, "error_examples": stats.error_examples or errs},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"  {name}: {len(work)} items, {called} new calls, {stats.not_answers} without an answer "
          f"({stats.errors} failed, {stats.truncated} cut off, {stats.unparseable} unreadable), "
          f"{stats.abstained} abstained; tokens in {stats.input_tokens:,} out {stats.output_tokens:,} "
          f"over {stats.prompts_with_usage} prompts")
    return payload


def _specs(args) -> list[dict]:
    specs = json.loads(Path(args.models).read_text(encoding="utf-8"))
    ready = []
    for spec in specs:
        res = probe(spec, args.max_tokens)
        print(f"preflight {spec['provider']}:{spec['model']}: {res['result']}"
              + (f"  {res.get('error', '')}" if res["result"] == "FAILED" else ""))
        if res["result"] == "ok":
            ready.append(spec)
    if not ready:
        print("STOPPED: no model passed the preflight, so nothing was run.")
    elif len(ready) < len(specs):
        print(f"Carrying on with {len(ready)} of {len(specs)} models; the rest are listed above.")
    return ready


def run(args) -> int:
    specs = _specs(args)
    if not specs:
        return 1
    items, work, sampling = work_set(args.raw_dir, args.unanimous, args.seed, args.limit)
    styles = [PromptStyle(s) for s in args.styles.split(",")]
    print(f"Panel {len(items):,} country-quarters; asking about {len(work):,} "
          f"({sampling['contested_scored']} contested, {sampling['unanimous_scored']} unanimous).")
    print(f"Up to {len(specs) * len(styles) * len(work):,} calls; anything already cached is free.")
    for spec in specs:
        print(f"\n{spec.get('label') or spec['model']}")
        for style in styles:
            one_run(spec, style, items, work, sampling, args)
    print("\nDONE. Nothing was pushed or sent. Tell Claude 'runs done'.")
    return 0


def stability(args) -> int:
    specs = [s for s in _specs(args) if s.get("stability")]
    if not specs:
        print("No model in the list carries \"stability\": true and passed the preflight.")
        return 1
    items, work, sampling = work_set(args.raw_dir, args.unanimous, args.seed, args.limit)
    print(f"Up to {len(specs) * len(WORDINGS) * args.repeats * len(work):,} calls; anything already cached is free.")
    for spec in specs:
        print(f"\n{spec.get('label') or spec['model']}: {len(WORDINGS)} wordings by {args.repeats} repeats, blind")
        for wording in WORDINGS:
            for repeat in range(args.repeats):
                one_run(spec, PromptStyle.BLIND, items, work, sampling, args, wording, repeat)
    print("\nDONE. Tell Claude 'stability done'.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("discover", "run", "stability"):
        p = sub.add_parser(name)
        p.add_argument("--models", default="models.json")
        p.add_argument("--raw-dir", default="data/history_raw")
        p.add_argument("--out-dir", default="runs")
        p.add_argument("--cache-dir", default="llm_cache")
        p.add_argument("--unanimous", type=int, default=500)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--styles", default=",".join(STYLES))
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--limit", type=int, default=None, help="Ask only the first N items: a cheap trial run.")
        p.add_argument("--max-tokens", type=int, default=4000,
                       help="Output cap. Generous so reasoning models can finish; short answers cost what they use.")
        p.add_argument("--out", default="discovery.json", help="discover: where to write the report")
    args = ap.parse_args(argv)
    return {"discover": discover, "run": run, "stability": stability}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
