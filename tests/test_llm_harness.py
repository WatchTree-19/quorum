"""Tests for the LLM harness. Offline and deterministic: no network, no keys.

The blindness tests are the ones that matter. If the country name leaks into a
BLIND prompt, every number the harness produces measures recall of published
ratings instead of judgement from fundamentals, and nothing downstream would
show it. So each blindness assertion is written to be capable of failing: the
NAMED counterpart is asserted in the same test, which proves the check can see
the identifier when it is genuinely there.
"""

import json

import pytest

from quorum.adapters.sovereign_ratings import load_items
from quorum.llm.prompt import SYSTEM, PromptStyle, build_prompt, parse_response, read_reply
from quorum.llm.providers import FakeProvider, ProviderError, get_provider
from quorum.llm.runner import answered, run_model
from quorum.schema import Item

PANEL = "data/sovereign_panel.csv"


def an_item(country="Ruritania", iso="RUR", gdp=9_000.0):
    return Item(
        item_id=iso, task="sovereign_investment_grade",
        inputs={"gdp_pc_usd": gdp, "inflation_pct": 4.0, "current_account_pct_gdp": -2.0},
        labels=(1, 0, 1), rater_ids=("SP", "MOODYS", "FITCH"),
        metadata={"country": country, "ratings": {"SP": "BB+", "MOODYS": "Baa3", "FITCH": "BB+"}},
    )


# --- the prompt does not leak the answer ---------------------------------

def test_blind_prompt_hides_the_country_and_named_prompt_shows_it():
    item = an_item()
    blind = build_prompt(item, PromptStyle.BLIND)
    named = build_prompt(item, PromptStyle.NAMED)
    # The check is capable of failing: it finds the name when the name is there.
    assert "Ruritania" in named
    assert "Ruritania" not in blind
    assert "identity withheld" in blind


def test_no_prompt_ever_contains_the_agency_ratings():
    item = an_item()
    for style in PromptStyle:
        text = build_prompt(item, style)
        for rating in ("BB+", "Baa3"):
            assert rating not in text.replace("BBB- / Baa3", "").replace("BB+ / Ba1", "")


def test_real_panel_blind_prompts_contain_no_country_name_or_iso_code():
    items = load_items(PANEL)
    for item in items:
        text = build_prompt(item, PromptStyle.BLIND)
        assert item.metadata["country"] not in text
        assert item.item_id not in text


def test_prompt_offers_abstention_because_the_scorecard_measures_it():
    text = build_prompt(an_item(), PromptStyle.BLIND)
    assert "abstain" in text
    assert "never counted against you" in text


# --- parsing -------------------------------------------------------------

@pytest.mark.parametrize("raw,label,conf", [
    ('{"answer":"speculative","probability_speculative":0.8}', 1, 0.8),
    ('{"answer":"investment_grade","probability_speculative":0.12}', 0, 0.12),
    ('{"answer":"abstain","probability_speculative":0.5}', None, 0.5),
    ('```json\n{"answer": "speculative", "probability_speculative": 0.9}\n```', 1, 0.9),
    ('Here you go: {"answer":"investment_grade","probability_speculative":0.2} hope that helps',
     0, 0.2),
])
def test_parse_accepts_the_shapes_models_actually_return(raw, label, conf):
    p = parse_response("X", raw)
    assert p.label == label
    assert p.confidence == pytest.approx(conf)


@pytest.mark.parametrize("raw", ["", "I cannot answer that.", "{not json", "[1,2,3]"])
def test_unreadable_responses_become_abstentions_not_guesses(raw):
    p = parse_response("X", raw)
    assert p.label is None
    assert p.confidence is None


def test_out_of_range_confidence_is_dropped_rather_than_clipped():
    p = parse_response("X", '{"answer":"speculative","probability_speculative":700}')
    assert p.label == 1
    assert p.confidence is None


# --- the reader's four outcomes ------------------------------------------

@pytest.mark.parametrize("raw,outcome,label,conf", [
    # the grades in the forms models write them
    ('{"answer":"investment-grade","probability_speculative":0.1}', "verdict", 0, 0.1),
    ('{"answer":"speculative-grade","probability_speculative":0.9}', "verdict", 1, 0.9),
    ('{"answer":"IG","probability_speculative":0.1}', "verdict", 0, 0.1),
    ('{"answer":"non-investment grade","probability_speculative":0.9}', "verdict", 1, 0.9),
    ('{"answer":"Speculative.","probability_speculative":0.9}', "verdict", 1, 0.9),
    ('{"Answer":"speculative","Probability_Speculative":0.9}', "verdict", 1, 0.9),
    ('{"label":"speculative","probability_speculative":0.9}', "verdict", 1, 0.9),
    # probabilities written as percentages
    ('{"answer":"speculative","probability_speculative":70}', "verdict", 1, 0.7),
    ('{"answer":"speculative","probability_speculative":"70%"}', "verdict", 1, 0.7),
    # two objects: the last one that carries an answer is the answer
    ('Draft {"answer":"speculative","probability_speculative":0.6} '
     'Final {"answer":"investment_grade","probability_speculative":0.3}', "verdict", 0, 0.3),
    ('{"note":"see below"} {"answer":"abstain","probability_speculative":0.5}', "abstain", None, 0.5),
    # a brace in the prose, and one inside a string
    ('The set {GDP, CPI} says {"answer":"speculative","probability_speculative":0.8}', "verdict", 1, 0.8),
    ('{"answer":"speculative","probability_speculative":0.8,"reason":"a } in the text"}', "verdict", 1, 0.8),
    # reasoning is set aside; a reply cut off inside it has no answer
    ('<think>{"answer":"speculative"}</think>{"answer":"investment_grade","probability_speculative":0.2}',
     "verdict", 0, 0.2),
    ('<think>leaning {"answer":"speculative","probability_speculative":0.9}', "unreadable", None, None),
    # not answers
    ('{"answer":"probably fine","probability_speculative":0.4}', "unreadable", None, None),
    ("I cannot answer that.", "unreadable", None, None),
    ("", "empty", None, None),
    ("  \n", "empty", None, None),
])
def test_reader_tells_a_verdict_an_abstention_and_a_non_answer_apart(raw, outcome, label, conf):
    r = read_reply(raw)
    assert (r.outcome, r.label) == (outcome, label)
    assert r.confidence == (pytest.approx(conf) if conf is not None else None)


class _Scripted(FakeProvider):
    """Replies in order from a script; an Exception in the script is raised as a failed call."""

    def __init__(self, script):
        super().__init__()
        self._script = list(script)

    def complete(self, system, prompt):
        nxt = self._script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_failed_and_unreadable_replies_are_not_saved_as_abstentions():
    items = load_items(PANEL)[:5]
    script = [
        '{"answer":"speculative","probability_speculative":0.9}',
        '{"answer":"abstain","probability_speculative":0.5}',
        "no idea, sorry",
        "",
        ProviderError("HTTP 500"),
    ]
    preds, stats = run_model(items, _Scripted(script), cache_dir=None, progress=False)
    ids = [it.item_id for it in items]
    assert [stats.outcomes[i] for i in ids] == ["verdict", "abstain", "unreadable", "empty", "failed"]
    assert (stats.abstained, stats.unparseable, stats.empty, stats.errors) == (1, 1, 1, 1)
    assert stats.replies[ids[2]] == "no idea, sorry"
    # Only the two answers reach the scorecard; the other three are missing, not abstained.
    assert [p.item_id for p in answered(preds, stats)] == ids[:2]


def test_a_run_where_every_call_fails_reports_no_abstentions():
    """The fault behind a saved result of 100 percent abstention in every stratum."""
    items = load_items(PANEL)[:6]
    preds, stats = run_model(items, _Scripted([ProviderError("down")] * 6), cache_dir=None, progress=False)
    assert stats.abstained == 0 and stats.errors == 6
    assert answered(preds, stats) == []


# --- the runner ----------------------------------------------------------

def test_run_model_scores_every_item_and_counts_calls():
    items = load_items(PANEL)[:12]
    provider = FakeProvider()
    preds, stats = run_model(items, provider, cache_dir=None, progress=False)
    assert len(preds) == 12
    assert provider.calls == 12
    assert stats.called == 12
    assert stats.errors == 0
    assert {p.item_id for p in preds} == {i.item_id for i in items}


def test_cache_prevents_a_second_run_from_spending_anything(tmp_path):
    items = load_items(PANEL)[:8]
    first = FakeProvider()
    run_model(items, first, cache_dir=tmp_path, progress=False)
    assert first.calls == 8

    second = FakeProvider()
    preds, stats = run_model(items, second, cache_dir=tmp_path, progress=False)
    assert second.calls == 0
    assert stats.from_cache == 8
    assert len(preds) == 8


def test_changing_the_prompt_style_invalidates_the_cache(tmp_path):
    items = load_items(PANEL)[:5]
    run_model(items, FakeProvider(), cache_dir=tmp_path,
              style=PromptStyle.BLIND, progress=False)
    named = FakeProvider()
    _, stats = run_model(items, named, cache_dir=tmp_path,
                         style=PromptStyle.NAMED, progress=False)
    assert named.calls == 5, "a NAMED run must not be served BLIND answers"
    assert stats.from_cache == 0


def test_changing_the_system_prompt_invalidates_the_cache(tmp_path, monkeypatch):
    import quorum.llm.runner as runner
    items = load_items(PANEL)[:5]
    run_model(items, FakeProvider(), cache_dir=tmp_path, progress=False)
    monkeypatch.setattr(runner, "SYSTEM", SYSTEM + " Answer in one sentence.")
    edited = FakeProvider()
    _, stats = run_model(items, edited, cache_dir=tmp_path, progress=False)
    assert edited.calls == 5, "a reply asked under another system prompt must not be served"
    assert stats.from_cache == 0
    again = FakeProvider()
    _, stats = run_model(items, again, cache_dir=tmp_path, progress=False)
    assert again.calls == 0 and stats.from_cache == 5


def test_a_cache_file_from_before_the_system_prompt_was_saved_still_serves(tmp_path):
    items = load_items(PANEL)[:3]
    run_model(items, FakeProvider(), cache_dir=tmp_path, progress=False)
    for f in tmp_path.glob("*.json"):
        saved = json.loads(f.read_text(encoding="utf-8"))
        saved.pop("system", None)
        f.write_text(json.dumps(saved), encoding="utf-8")
    again = FakeProvider()
    _, stats = run_model(items, again, cache_dir=tmp_path, progress=False)
    assert again.calls == 0 and stats.from_cache == 3


def test_a_failing_provider_is_counted_as_failed_and_never_as_abstaining():
    class Broken(FakeProvider):
        def complete(self, system, prompt):
            raise ProviderError("429 forever")

    items = load_items(PANEL)[:4]
    preds, stats = run_model(items, Broken(), cache_dir=None, progress=False)
    assert stats.errors == 4
    # Until 10 Dec 2026 this line read "stats.abstained == 4": a failed call
    # was saved as an abstention. A failure is not an answer of any kind.
    assert stats.abstained == 0
    assert set(stats.outcomes.values()) == {"failed"}
    assert all(p.label is None for p in preds)
    assert stats.error_examples


def test_cache_file_holds_the_prompt_and_completion_and_no_key(tmp_path):
    items = load_items(PANEL)[:1]
    run_model(items, FakeProvider(), cache_dir=tmp_path, progress=False)
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    blob = json.loads(files[0].read_text(encoding="utf-8"))
    # "repeat" and "stop" joined on 10 Dec 2026: which repeat this is, and why the reply ended.
    # "system" joined on 16 Dec 2026: the system prompt the reply was asked under.
    assert set(blob) == {"model", "style", "repeat", "system", "prompt", "completion", "stop", "usage",
                         "max_tokens", "temperature"}


# --- providers -----------------------------------------------------------

def test_a_missing_api_key_is_a_clear_error_not_a_silent_empty_run(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        get_provider("anthropic").complete(SYSTEM, "hello")


def test_unknown_provider_names_are_refused():
    with pytest.raises(ProviderError, match="Unknown provider"):
        get_provider("acme")


def test_model_id_override_reaches_the_provider():
    assert get_provider("openai", "gpt-4.1-mini").model == "gpt-4.1-mini"


def test_the_anthropic_default_is_the_claude_model_the_results_were_run_on():
    # claude-sonnet-4-5 was retired on 30 November 2026, so a run with no --model
    # failed every call. RESULTS.md reports Claude through claude-haiku-5-5.
    assert get_provider("anthropic").model == "claude-haiku-5-5"


def test_the_anthropic_default_leaves_room_to_reason():
    # claude-haiku-5-5 reasons by default and its reasoning counts against the cap.
    assert get_provider("anthropic").max_tokens >= 4000


# --- wordings, repeats, truncation ---------------------------------------

def test_the_seven_wordings_differ_and_carry_the_same_item():
    from quorum.llm.prompt import WORDINGS

    it = an_item()
    prompts = {w: build_prompt(it, PromptStyle.BLIND, w) for w in WORDINGS}
    assert len(set(prompts.values())) == 7
    figures = [l.split(":", 1)[1].strip() for l in prompts["base"].splitlines() if "  :" in l or " : " in l]
    assert figures
    for w, text in prompts.items():
        for f in figures:
            assert " ".join(f.split()) in " ".join(text.split()), (w, f)
        assert "abstain" in text and "probability_speculative" in text


def test_the_verdict_key_wording_is_read():
    r = read_reply('{"verdict":"speculative","probability_speculative":0.8}')
    assert (r.outcome, r.label) == ("verdict", 1)


def test_a_repeat_is_a_fresh_call_and_repeat_zero_reuses_the_cache(tmp_path):
    items = load_items(PANEL)[:3]
    run_model(items, FakeProvider(), cache_dir=tmp_path, progress=False)
    again = FakeProvider()
    _, s0 = run_model(items, again, cache_dir=tmp_path, progress=False)
    assert again.calls == 0 and s0.from_cache == 3
    rep = FakeProvider()
    _, s1 = run_model(items, rep, cache_dir=tmp_path, progress=False, repeat=1)
    assert rep.calls == 3 and s1.from_cache == 0


def test_a_reply_cut_off_by_the_output_cap_is_truncated_not_abstained():
    class Cut(FakeProvider):
        def complete(self, system, prompt):
            self.last_stop = "max_tokens"
            return "<think>Weighing the current account against"

    items = load_items(PANEL)[:2]
    preds, stats = run_model(items, Cut(), cache_dir=None, progress=False)
    assert set(stats.outcomes.values()) == {"truncated"}
    assert (stats.truncated, stats.abstained, stats.unparseable) == (2, 0, 0)
    assert answered(preds, stats) == []


def test_tokens_are_counted_once_per_distinct_prompt_and_survive_the_cache(tmp_path):
    # Added 10 December 2026: the run file carries what a run was billed for,
    # so a trial prices the full run before it is paid for.
    from quorum.llm.providers import FakeProvider

    class Metered(FakeProvider):
        def complete(self, system, prompt):
            text = super().complete(system, prompt)
            self._note_usage({"inputTokens": 100, "outputTokens": 7}, "inputTokens", "outputTokens")
            return text

    from quorum.adapters.sovereign_history import askable, load_items as load_history
    items = [it for it in load_history("data/history_raw") if askable(it)][:40]
    distinct = len({build_prompt(it, PromptStyle.BLIND) for it in items})
    assert distinct < len(items)                      # quarters of one year share a blind prompt
    _, first = run_model(items, Metered(), style=PromptStyle.BLIND, cache_dir=tmp_path, progress=False)
    assert (first.input_tokens, first.output_tokens) == (100 * distinct, 7 * distinct)
    _, again = run_model(items, Metered(), style=PromptStyle.BLIND, cache_dir=tmp_path, progress=False)
    assert again.called == 0 and again.input_tokens == first.input_tokens
