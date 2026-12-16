"""Run a provider over a set of Quorum items and collect Predictions.

Three things matter here beyond the obvious loop.

CACHING. Every call costs money, and a run that has to be repeated because the
scorecard code changed should not cost it twice. Responses are cached on disk
under a key derived from the provider, the model id, the prompt style and the
prompt text itself, so changing the prompt correctly invalidates the cache
while re-running an unchanged experiment is free.

FAILURES ARE KEPT APART FROM ABSTENTIONS. A call that errors after its retries,
a reply that came back empty and a reply the reader cannot read are three
kinds of non-answer. None of them is an abstention. Each item's outcome is
recorded in the run statistics beside the raw reply, and answered() hands the
scorecard only the replies that were answers, so a broken run cannot pass for
a cautious model. An earlier version saved all three as abstentions: one run
in which every call failed was written to disk as 100 percent abstention.

NOTHING SENSITIVE IS WRITTEN. The cache holds prompts and completions. API keys
live only in the environment of the process.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from quorum.llm.prompt import (ABSTAIN, EMPTY, SYSTEM, UNREADABLE, VERDICT, PromptStyle,
                               build_prompt, read_reply)
from quorum.llm.providers import Provider, ProviderError
from quorum.schema import Item, Prediction


@dataclass
class RunStats:
    """What actually happened during a run, reported alongside the scorecard."""

    n_items: int = 0
    from_cache: int = 0
    called: int = 0
    errors: int = 0
    unparseable: int = 0
    empty: int = 0
    truncated: int = 0
    abstained: int = 0
    # Tokens billed, counted once per distinct prompt (several items can share one).
    input_tokens: int = 0
    output_tokens: int = 0
    prompts_with_usage: int = 0
    seconds: float = 0.0
    error_examples: list[str] = field(default_factory=list)
    # item_id -> "verdict" | "abstain" | "unreadable" | "empty" | "truncated" | "failed"
    outcomes: dict[str, str] = field(default_factory=dict)
    # item_id -> the raw reply, so the scoring can be replayed from the run file
    replies: dict[str, str] = field(default_factory=dict)

    @property
    def not_answers(self) -> int:
        return self.errors + self.unparseable + self.empty + self.truncated

    def render(self) -> str:
        lines = [
            "RUN STATISTICS",
            f"  items                 : {self.n_items:,}",
            f"  served from cache     : {self.from_cache:,}",
            f"  API calls made        : {self.called:,}",
            f"  call failures         : {self.errors:,}",
            f"  unreadable replies    : {self.unparseable:,}",
            f"  empty replies         : {self.empty:,}",
            f"  cut off by the cap    : {self.truncated:,}",
            f"  model abstentions     : {self.abstained:,}",
            f"  wall clock            : {self.seconds:,.1f}s",
        ]
        for e in self.error_examples[:3]:
            lines.append(f"  ! {e}")
        if self.not_answers:
            lines.append(f"  NOTE: {self.not_answers:,} items have no answer (failed, empty, cut off or unreadable).")
            lines.append("  They are left out of every rate below, the abstention rate included,")
            lines.append("  and are listed by outcome in the saved run file.")
        return "\n".join(lines)


def _cache_key(provider: Provider, style: PromptStyle, prompt: str, repeat: int = 0) -> str:
    # Repeat 0 keeps the key every earlier run used, so old caches still serve.
    blob = f"{provider.name}|{provider.model}|{style.value}|{prompt}"
    if repeat:
        blob += f"|repeat={repeat}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def _serves(saved: dict, provider: Provider) -> bool:
    """True when a cached reply can be served to this provider. It is asked again when
    the cap cut it off under a lower cap than this provider's, or when it was asked
    under another system prompt. Files saved before the system prompt was recorded
    carry none and still serve."""
    cap = getattr(provider, "max_tokens", 0) or 0
    raised = saved.get("stop") == "max_tokens" and cap > (saved.get("max_tokens") or 0)
    return not raised and saved.get("system", SYSTEM) == SYSTEM


def fetch(provider: Provider, style: PromptStyle, prompt: str, cache: Path | None,
          repeat: int = 0) -> tuple[str | None, str | None, bool, str | None, dict | None]:
    """One reply, from the cache or the provider: (text, stop, from_cache, error, usage).

    A failed call returns text None and the error, and is never cached. Safe to
    call from several threads as long as each thread has its own provider.
    """
    path = cache / f"{_cache_key(provider, style, prompt, repeat)}.json" if cache else None
    if path is not None and path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if _serves(saved, provider):
                return saved["completion"], saved.get("stop"), True, None, saved.get("usage")
        except (json.JSONDecodeError, KeyError, OSError):
            pass
    try:
        text = provider.complete(SYSTEM, prompt)
    except ProviderError as exc:
        return None, None, False, str(exc), None
    stop = getattr(provider, "last_stop", None)
    usage = getattr(provider, "last_usage", None)
    if path is not None:
        path.write_text(
            json.dumps({"model": provider.model, "style": style.value, "repeat": repeat, "system": SYSTEM,
                        "prompt": prompt, "completion": text, "stop": stop, "usage": usage,
                        "max_tokens": getattr(provider, "max_tokens", None),
                        "temperature": getattr(provider, "last_temperature", None)}, indent=1),
            encoding="utf-8",
        )
    return text, stop, False, None, usage


def run_model(
    items: list[Item],
    provider: Provider,
    *,
    style: PromptStyle = PromptStyle.BLIND,
    cache_dir: str | Path | None = "llm_cache",
    limit: int | None = None,
    sleep_s: float = 0.0,
    progress: bool = True,
    wording: str = "base",
    repeat: int = 0,
) -> tuple[list[Prediction], RunStats]:
    """Query `provider` for every item and return (predictions, stats).

    Args:
        items: Quorum items to score.
        provider: Any Provider; FakeProvider runs offline.
        style: BLIND withholds the country name, NAMED supplies it. See
            quorum.llm.prompt for why that choice is the measurement.
        cache_dir: Where to cache raw completions. None disables caching.
        limit: Score only the first N items. Use it to price a run before
            committing to it.
        sleep_s: Pause between live calls, for rate limits.
        progress: Print a one-line counter to stderr.
        wording: Which of quorum.llm.prompt.WORDINGS to ask in.
        repeat: Repeat number. Each repeat has its own cache entry, so the same
            prompt can be asked again to measure run-to-run spread.
    """
    work = items[:limit] if limit else items
    stats = RunStats(n_items=len(work))
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    predictions: list[Prediction] = []
    counted: set[str] = set()
    started = time.time()

    for i, item in enumerate(work, 1):
        prompt = build_prompt(item, style, wording)
        text, stop, from_cache, error, usage = fetch(provider, style, prompt, cache, repeat)
        if usage and prompt not in counted:
            counted.add(prompt)
            stats.input_tokens += usage.get("input", 0)
            stats.output_tokens += usage.get("output", 0)
            stats.prompts_with_usage += 1
        failed = text is None
        if from_cache:
            stats.from_cache += 1
        elif failed:
            stats.errors += 1
            if len(stats.error_examples) < 3:
                stats.error_examples.append(f"{item.item_id}: {error}")
            text = ""
        else:
            stats.called += 1
        if not from_cache and sleep_s:
            time.sleep(sleep_s)

        reading = read_reply(text)
        outcome = "failed" if failed else reading.outcome
        if outcome in (UNREADABLE, EMPTY) and stop == "max_tokens":
            # The output cap ended the reply before its answer: not the model's
            # failure to follow the contract, and not an abstention.
            outcome = "truncated"
            stats.truncated += 1
        elif outcome == UNREADABLE:
            stats.unparseable += 1
        elif outcome == EMPTY:
            stats.empty += 1
        elif outcome == ABSTAIN:
            stats.abstained += 1
        stats.outcomes[item.item_id] = outcome
        stats.replies[item.item_id] = text
        predictions.append(Prediction(item_id=item.item_id, label=reading.label,
                                      confidence=reading.confidence))

        if progress and (i % 10 == 0 or i == len(work)):
            print(f"\r  {i}/{len(work)} items", end="", file=sys.stderr, flush=True)

    if progress:
        print("", file=sys.stderr)
    stats.seconds = time.time() - started
    return predictions, stats


def answered(predictions: list[Prediction], stats: RunStats) -> list[Prediction]:
    """The predictions that are answers: a verdict or a real abstention.

    Pass this, not the full list, to the scorecard. Items left out are counted
    there as missing, which is what a failed call or an unreadable reply is.
    """
    keep = (VERDICT, ABSTAIN)
    return [p for p in predictions if stats.outcomes.get(p.item_id, VERDICT) in keep]
