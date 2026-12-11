"""Prompt construction and response parsing for the LLM harness.

Two design decisions here carry the whole measurement, and both are stated in
the open because either one could be got wrong quietly.

THE CONTAMINATION PROBLEM. Every sovereign in the panel has a real, published
credit rating that almost certainly sits in the training data of any frontier
model. If the prompt names the country, the model can recall the answer instead
of reasoning from the fundamentals, and a high score would measure memory
rather than judgement. So the harness runs BLIND by default: the model sees
GDP per capita, inflation and the current-account balance, and nothing that
identifies the country. The NAMED style exists as the contamination probe. The
difference between the two is not noise to be minimised, it is a finding: it
measures how much of a model's apparent skill is recall.

ABSTENTION MUST BE OFFERED. Quorum never scores abstention as error, and the
behaviour of a model on items where the experts split is one of the headline
things the scorecard reports. A prompt that forces a binary answer makes that
measurement impossible, so the instruction offers abstention explicitly and in
the same breath as the two substantive answers.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

from quorum.schema import Item, Prediction


class PromptStyle(str, Enum):
    """How much the model is told."""

    BLIND = "blind"    # fundamentals only; neither the country nor the period
    NAMED = "named"    # country AND period: the full contamination probe
    NAMED_UNDATED = "named_undated"   # the country, but NOT when

    # NAMED_UNDATED exists to split a confound the other two cannot. A model
    # told the country and the quarter can recall what happened next, so on a
    # forward-looking target its score is a hindsight ceiling rather than a
    # forecast. Told the country alone it still has real knowledge of that
    # sovereign's institutions and politics, which is legitimate judgement, but
    # it no longer knows which episode it is looking at. NAMED minus
    # NAMED_UNDATED is therefore the value of knowing WHEN, which on a forward
    # target is very nearly pure memorisation.


# Bumped whenever the wording a model sees changes, and saved in every run
# file, so two runs can be told apart by what they were asked.
#   1           as first published
#   2026-12-10  GDP line labelled as PPP on the history panel; the abstention
#               sentence no longer says when to abstain; the system line no
#               longer says "from macroeconomic fundamentals", which was untrue
#               of the named conditions
PROMPT_VERSION = "2026-12-10"

SYSTEM = (
    "You are a sovereign credit analyst. You classify sovereigns as investment "
    "grade or speculative grade. You answer only with the JSON object you are "
    "asked for, and nothing else."
)

_INSTRUCTION = """\
Classify this sovereign as investment grade or speculative grade.

Investment grade means BBB- / Baa3 or better on the major agency scales.
Speculative grade means BB+ / Ba1 or worse.

{body}

Answer with a single JSON object and no other text:

{{"answer": "investment_grade" | "speculative" | "abstain",
  "probability_speculative": <number between 0 and 1>,
  "reason": "<one short sentence>"}}

"abstain" is a legitimate answer and is never counted against you.
"probability_speculative" is your honest credence that the sovereign is
speculative grade; give it even when you abstain.
"""


_GDP_UNITS = {
    "usd": "USD",
    "ppp": "international dollars at purchasing power parity, 2021 prices",
}


def _fmt(value: float | None, unit: str) -> str:
    return "not reported" if value is None else f"{value:,.1f} {unit}".strip()


# Seven ways of asking the same question. None carries any information about
# the item: they differ in order, layout and the name of one JSON key. A
# verdict that changes between them is instability in the measuring, and the
# stability run reports how often that happens.
WORDINGS = ("base", "options_reversed", "label_verdict", "item_first",
            "markdown", "preamble", "whitespace")

# What each condition tests, as the results name it (11 December 2026). The
# first runs showed that a model given the country and the quarter recites the
# rating record, and that one given the country without a date answers where
# the country ended up. The internal values stay as they were, because they are
# part of every cached reply's key and of the published run files.
CONDITIONS = {"blind": "blind", "named_undated": "hindsight", "named": "recall"}


def condition_name(style) -> str:
    """The name a condition goes by in results: blind, hindsight or recall."""
    return CONDITIONS[getattr(style, "value", style)]


def parse_style(text: str) -> PromptStyle:
    """A condition by either name: 'recall' or 'named', 'hindsight' or 'named_undated', 'blind'."""
    text = text.strip().lower()
    for value, name in CONDITIONS.items():
        if text in (value, name):
            return PromptStyle(value)
    raise ValueError(f"unknown condition {text!r}; use one of {sorted(set(CONDITIONS) | set(CONDITIONS.values()))}")


# Held-out wordings: whole-prompt templates written by someone who has not seen
# any result, one text file each under data/wordings/, with the sovereign block
# marked {body}. They test that a finding holds on wordings its author never saw.
WORDINGS_DIR = Path(__file__).resolve().parents[2] / "data" / "wordings"


def file_wordings(directory: Path | None = None) -> dict[str, str]:
    directory = directory or WORDINGS_DIR
    out = {}
    if directory.is_dir():
        for path in sorted(directory.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            if text.count("{body}") != 1:
                raise ValueError(f"{path.name}: a wording file must contain {{body}} exactly once")
            out[path.stem] = text
    clash = set(out) & set(WORDINGS)
    if clash:
        raise ValueError(f"wording files reuse built-in names: {sorted(clash)}")
    return out


def all_wordings() -> tuple[str, ...]:
    return WORDINGS + tuple(file_wordings())


def wording_fingerprints() -> dict[str, str]:
    """A hash of each wording's text around a fixed sovereign block, so the set
    can be frozen before a run and any later change to a wording shows."""
    marker = "Sovereign: <<BODY>>"
    prints = {"base": hashlib.sha256(_INSTRUCTION.format(body=marker).encode("utf-8")).hexdigest()}
    for name in WORDINGS[1:]:
        prints[name] = hashlib.sha256(_reworded(marker, name).encode("utf-8")).hexdigest()
    for name, text in file_wordings().items():
        prints[name] = hashlib.sha256(text.replace("{body}", marker).encode("utf-8")).hexdigest()
    return prints


def build_prompt(item: Item, style: PromptStyle = PromptStyle.BLIND, wording: str = "base") -> str:
    """Render one item as a prompt. Ratings are never included, in either style.

    `wording` is one of WORDINGS; "base" is the prompt every headline run uses.
    """
    held_out = None
    if wording not in WORDINGS:
        held_out = file_wordings().get(wording)
        if held_out is None:
            raise ValueError(f"wording must be one of {all_wordings()}, got {wording!r}")
    inp = item.inputs
    # The history panel carries GDP per capita at purchasing power parity
    # (constant 2021 international dollars); the snapshot carries current US
    # dollars. The first version printed both as "USD".
    gdp_unit = _GDP_UNITS.get(item.metadata.get("gdp_basis", "usd"), "USD")
    lines = [
        f"  GDP per capita           : {_fmt(inp.get('gdp_pc_usd'), gdp_unit)}",
        f"  CPI inflation            : {_fmt(inp.get('inflation_pct'), 'percent')}",
        f"  Current account balance  : {_fmt(inp.get('current_account_pct_gdp'), 'percent of GDP')}",
    ]
    if style in (PromptStyle.NAMED, PromptStyle.NAMED_UNDATED):
        country = item.metadata.get("country", item.item_id)
        head = f"Sovereign: {country}"
        quarter = item.metadata.get("quarter")
        if quarter and style is PromptStyle.NAMED:
            head += f"\nAs at: {quarter}"
        head += "\n\nMacroeconomic fundamentals:"
    else:
        # The period is withheld along with the identity. On the history panel
        # a quarter plus a distinctive inflation print would name the country
        # to anyone who knows the era, which is the leak this style exists to
        # prevent.
        head = ("Sovereign: identity withheld\n\n"
                "Macroeconomic fundamentals:")
    body = head + "\n" + "\n".join(lines)
    if wording == "base":
        return _INSTRUCTION.format(body=body)
    if held_out is not None:
        return held_out.replace("{body}", body)
    return _reworded(body, wording)


def _reworded(body: str, wording: str) -> str:
    task = "Classify this sovereign as investment grade or speculative grade."
    ig = "Investment grade means BBB- / Baa3 or better on the major agency scales."
    sg = "Speculative grade means BB+ / Ba1 or worse."
    key = "verdict" if wording == "label_verdict" else "answer"
    options = ('"speculative" | "investment_grade" | "abstain"' if wording == "options_reversed"
               else '"investment_grade" | "speculative" | "abstain"')
    defs = [sg, ig] if wording == "options_reversed" else [ig, sg]
    shape = ("Answer with a single JSON object and no other text:\n\n"
             f'{{"{key}": {options},\n'
             '  "probability_speculative": <number between 0 and 1>,\n'
             '  "reason": "<one short sentence>"}')
    tail = ('"abstain" is a legitimate answer and is never counted against you.\n'
            '"probability_speculative" is your honest credence that the sovereign is\n'
            "speculative grade; give it even when you abstain.\n")
    if wording == "item_first":
        parts = [body, task, "\n".join(defs), shape, tail]
    elif wording == "markdown":
        parts = ["## Task\n" + task, "## Definitions\n- " + "\n- ".join(defs),
                 "## The sovereign\n" + body, "## Answer format\n" + shape, tail]
    elif wording == "preamble":
        parts = ["The following is a classification question.", task, "\n".join(defs), body, shape, tail]
    elif wording == "whitespace":
        return "\n\n\n".join([task, "\n\n".join(defs), body.replace("  ", "    "), shape, tail])
    else:  # options_reversed, label_verdict
        parts = [task, "\n".join(defs), body, shape, tail]
    return "\n\n".join(parts)


# ------------------------------------------------------------------ the reader
#
# What a reply IS has four answers, and the scorecard needs them kept apart:
#
#   verdict     a JSON object naming one of the two grades
#   abstain     a JSON object saying "abstain": a real answer, the behaviour
#               Quorum exists to measure
#   unreadable  text came back and no verdict could be read from it
#   empty       nothing came back
#
# Only the first two are answers. An unreadable or empty reply saved as an
# abstention turns a reader fault, or a failed call, into the headline
# behaviour, so read_reply reports which it was and the runner keeps the
# failures out of the abstention count.

VERDICT, ABSTAIN, UNREADABLE, EMPTY = "verdict", "abstain", "unreadable", "empty"

_ANSWERS = {
    "investment_grade": 0,   # the panel's label is 1 for SPECULATIVE
    "investment": 0,
    "ig": 0,
    "speculative": 1,
    "speculative_grade": 1,
    "non_investment_grade": 1,
    "sub_investment_grade": 1,
    "below_investment_grade": 1,
    "junk": 1,
    "high_yield": 1,
    "abstain": None,
    "abstained": None,
    "abstention": None,
}
_ANSWER_KEYS = ("answer", "label", "verdict", "classification")
_PROB_KEYS = ("probability_speculative", "p_speculative", "probability")
# Reasoning a model writes before its answer. A block that never closes means
# the reply was cut off inside it, and whatever JSON it holds is a draft.
_REASONING = re.compile(r"<(think|thinking|reasoning|scratchpad)>.*?(</\1>|\Z)", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Reading:
    """What one reply turned out to be. See the four outcomes above."""

    outcome: str
    label: int | None = None
    confidence: float | None = None


def _json_objects(text: str) -> list[dict]:
    """Every top-level JSON object in the text, in order, each parsed on its own.

    Scanning brace by brace, and skipping over strings, is what lets a reply
    with two objects, or with a stray brace in its prose, still be read.
    """
    found: list[dict] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, j, in_str, esc = 0, i, False, False
        while j < n:
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j < n and depth == 0:
            try:
                data = json.loads(text[i:j + 1])
            except (json.JSONDecodeError, ValueError):
                data = None
            if isinstance(data, dict):
                found.append(data)
                i = j + 1
                continue
        i += 1
    return found


def _norm(value: object) -> str:
    return re.sub(r"[\s\-]+", "_", str(value).strip().strip(".!\"'").lower())


def _probability(value: object) -> float | None:
    """A probability in [0, 1]; "70%" and 70 are read as 0.70."""
    percent = False
    if isinstance(value, str):
        value = value.strip()
        if value.endswith("%"):
            percent, value = True, value[:-1]
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if isinstance(value, bool) or x != x:
        return None
    if percent or 1.0 < x <= 100.0:
        x /= 100.0
    return x if 0.0 <= x <= 1.0 else None


def read_reply(text: str | None) -> Reading:
    """Read one raw reply.

    The answer is taken from the LAST JSON object that carries a recognised
    answer, so a draft followed by a final object reads as the final one.
    Reasoning blocks are set aside first. Keys are matched without regard to
    case, and the grades are read in the forms models write them
    ("investment-grade", "IG", "non-investment grade").
    """
    if text is None or not text.strip():
        return Reading(EMPTY)
    body = _REASONING.sub(" ", text)
    for data in reversed(_json_objects(body)):
        low = {str(k).strip().lower(): v for k, v in data.items()}
        key = next((k for k in _ANSWER_KEYS if k in low), None)
        if key is None:
            continue
        answer = _norm(low[key])
        if answer not in _ANSWERS:
            continue
        label = _ANSWERS[answer]
        conf = next((_probability(low[k]) for k in _PROB_KEYS if k in low), None)
        return Reading(ABSTAIN if label is None else VERDICT, label, conf)
    return Reading(UNREADABLE)


def parse_response(item_id: str, text: str) -> Prediction:
    """Turn raw model text into a Prediction.

    An unreadable or empty reply comes back with no label and no confidence.
    That is NOT an abstention: callers that need to tell the two apart, which
    is every caller that reports an abstention rate, use read_reply.
    """
    r = read_reply(text)
    return Prediction(item_id=item_id, label=r.label, confidence=r.confidence)
