"""The analysis that RESULTS.md is built from: each figure checked against a
second way of getting it, and each stability measure shown to move."""

import json
import random

import pytest

import analyse_runs as ar
import run_matrix as rm
from quorum.forward import forward_score
from quorum.schema import Prediction

RAW = "data/history_raw"


@pytest.fixture(scope="module")
def panel():
    return ar.Panel(RAW)


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("matrix")
    models = d / "models.json"
    models.write_text(json.dumps([{"provider": "fake", "model": "rule", "label": "fake-rule",
                                   "stability": True}]), encoding="utf-8")
    common = ["--models", str(models), "--out-dir", str(d / "runs"), "--cache-dir", str(d / "cache")]
    assert rm.main(["run", *common]) == 0
    assert rm.main(["stability", *common, "--repeats", "2"]) == 0
    return d / "runs"


def test_matrix_writes_one_file_per_condition_wording_and_repeat(runs_dir):
    names = sorted(p.name for p in runs_dir.glob("*.json"))
    assert "fake-rule__blind.json" in names            # base wording, repeat 0, shared by both stages
    assert "fake-rule__named.json" in names and "fake-rule__named_undated.json" in names
    assert "fake-rule__blind__base__r1.json" in names
    assert len(names) == 3 + (7 * 2 - 1)
    run = json.loads((runs_dir / "fake-rule__blind__markdown__r1.json").read_text(encoding="utf-8"))
    assert (run["wording"], run["repeat"], run["n_items"]) == ("markdown", 1, 937)
    assert {"outcome", "raw"} <= set(run["predictions"][0])


def test_a_model_without_its_key_is_left_out_before_any_call(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    models = tmp_path / "m.json"
    models.write_text(json.dumps([{"provider": "anthropic", "model": "x"}]), encoding="utf-8")
    assert rm.main(["run", "--models", str(models), "--out-dir", str(tmp_path / "r"),
                    "--cache-dir", str(tmp_path / "c")]) == 1
    assert "nothing was run" in capsys.readouterr().out
    assert not (tmp_path / "r").exists()


def test_discovery_file_names_variables_and_never_their_values(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value-123")
    monkeypatch.setattr(ar, "BOOT", 10)
    from quorum.llm import providers
    monkeypatch.setattr(providers.AnthropicProvider, "list_models", lambda self: ["m1"])
    out = tmp_path / "d.json"
    assert rm.main(["discover", "--models", str(tmp_path / "none.json"), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY" in text and "sk-secret-value-123" not in text
    assert json.loads(text)["providers"]["anthropic"]["models"] == ["m1"]


def test_forward_counts_agree_with_the_packaged_scorer(runs_dir, panel):
    run = ar.load_run(runs_dir / "fake-rule__blind.json")
    a = ar.analyse(run, panel, random.Random(0))
    preds = [Prediction(i, r[1], r[2]) for i, r in run["rows"].items()]
    fs = forward_score(list(panel.items.values()), preds)
    # Same model accuracy when taken over the same committed items...
    committed = [i for i, r in run["rows"].items() if i in panel.settled and r[1] is not None]
    assert fs.scored == len(committed)
    # ...and the matched table drops only committed items with no agency majority.
    no_majority = [i for i in committed if panel.items[i].majority_label is None]
    assert a["forward"]["n"] == len(committed) - len(no_majority)
    assert a["forward"]["n"] < fs.majority_scored      # the unmatched comparison used more items


def test_constant_and_persistence_sit_beside_every_accuracy(runs_dir, panel):
    a = ar.analyse(ar.load_run(runs_dir / "fake-rule__blind.json"), panel, random.Random(0))
    for block in (a["unanimous"], a["majority"], a["forward"]):
        assert block["constant"] is not None and block["persistence"] is not None
        assert block["constant"] >= 50.0
    assert a["unanimous"]["persistence"] > 97.0        # last quarter's verdict is nearly always right


def test_non_answers_are_out_of_every_rate(runs_dir, panel):
    run = ar.load_run(runs_dir / "fake-rule__blind.json")
    before = ar.analyse(run, panel, random.Random(0))
    victim = next(i for i, r in run["rows"].items()
                  if r[0] == "abstain" and panel.items[i].agreement == "majority")
    run["rows"][victim] = ("failed", None, None)
    after = ar.analyse(run, panel, random.Random(0))
    assert after["answered"] == before["answered"] - 1
    assert after["abstention"]["majority"]["n"] == before["abstention"]["majority"]["n"] - 1
    assert after["abstention"]["majority"]["rate"] < before["abstention"]["majority"]["rate"]


def test_stability_is_total_for_a_fixed_rule_and_moves_when_one_run_differs(runs_dir, panel):
    files = sorted(runs_dir.glob("fake-rule__blind*.json"))
    runs = [ar.load_run(f) for f in files]
    per = [ar.analyse(r, panel, random.Random(0)) for r in runs]
    s = ar.stability(runs, per, panel)
    assert s["runs"] == 14 and s["wordings"] == 7 and s["repeats"] == 2
    assert s["same_answer_in_every_run"] == 100.0 and s["both_verdicts_given"] == 0.0

    flipped = [i for i, r in runs[3]["rows"].items() if r[0] == "verdict"][:50]
    for i in flipped:
        o, label, conf = runs[3]["rows"][i]
        runs[3]["rows"][i] = (o, 1 - label, conf)
    s2 = ar.stability(runs, per, panel)
    assert s2["same_answer_in_every_run"] < 100.0
    assert s2["both_verdicts_given"] == pytest.approx(100.0 * 50 / s2["items_answered_in_every_run"])
    assert s2["kappa"] < 1.0


def test_separation_score_on_known_cases():
    assert ar.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert ar.auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert ar.auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert ar.auroc([], [0.5]) is None
    assert ar.doubt("verdict", 0.5) == 1.0 and ar.doubt("verdict", 1.0) == 0.0
    assert ar.doubt("abstain", None) == 1.0 and ar.doubt("verdict", None) is None


def test_bands_resample_countries_not_quarters(panel):
    one_country = [(i, 1, 1) for i in panel.items if panel.group[i] == "GRC"][:40]
    assert ar.band(one_country, ar.accuracy, panel.group, random.Random(0)) == (None, None)
    two = one_country + [(i, 0, 1) for i in panel.items if panel.group[i] == "TUR"][:40]
    lo, hi = ar.band(two, ar.accuracy, panel.group, random.Random(0))
    assert lo == 0.0 and hi == 100.0                   # whole countries in or out: the band is wide


def test_report_has_no_long_dashes(runs_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "BOOT", 50)
    out = tmp_path / "analysis"
    assert ar.main(["--runs", str(runs_dir), "--out", str(out)]) == 0
    text = (tmp_path / "analysis.md").read_text(encoding="utf-8")
    assert chr(8212) not in text and "## Stability" in text and "fake-rule" in text


# ---- the spend cap, added 10 December 2026 ----

class _Metered:
    """Patches the fake provider to report tokens, so a run has a bill."""

    def __init__(self, monkeypatch, output=1000, stop=None):
        from quorum.llm import providers
        real = providers.FakeProvider.complete

        def complete(prov, system, prompt):
            text = real(prov, system, prompt)
            prov._note_usage({"i": 500, "o": output}, "i", "o")
            prov.last_stop = stop
            return "" if stop else text
        monkeypatch.setattr(providers.FakeProvider, "complete", complete)


def _priced(tmp_path, price=(2.0, 10.0)):
    models = tmp_path / "m.json"
    models.write_text(json.dumps([{"provider": "fake", "model": "rule", "label": "fake-rule",
                                   "usd_per_mtok": list(price), "stability": True}]), encoding="utf-8")
    return ["--models", str(models), "--out-dir", str(tmp_path / "runs"),
            "--cache-dir", str(tmp_path / "cache"), "--ledger", str(tmp_path / "spend.json")]


def test_the_cap_stops_new_calls_and_the_bill_carries_over(tmp_path, monkeypatch, capsys):
    _Metered(monkeypatch)                      # each call costs (500*2 + 1000*10) / 1e6 = $0.011
    common = _priced(tmp_path)
    assert rm.main(["run", *common, "--max-usd", "1.00", "--workers", "4"]) == 3
    bill = json.loads((tmp_path / "spend.json").read_text(encoding="utf-8"))
    assert 1.00 <= bill["usd_total"] <= 1.00 + 4 * 0.011      # overshoot: at most one call per worker
    assert "STOPPED AT THE SPEND CAP" in capsys.readouterr().out
    assert not list((tmp_path / "runs").glob("*.json"))        # no run file from a pass cut short
    paid = len(list((tmp_path / "cache").glob("*.json")))

    # Same cap again: the bill is remembered, so nothing new is asked.
    assert rm.main(["run", *common, "--max-usd", "1.00"]) == 3
    assert len(list((tmp_path / "cache").glob("*.json"))) == paid

    # A higher cap picks up where it stopped, and cached replies are not billed twice.
    assert rm.main(["run", *common, "--max-usd", "100"]) == 0
    total = json.loads((tmp_path / "spend.json").read_text(encoding="utf-8"))["usd_total"]
    calls = len(list((tmp_path / "cache").glob("*.json")))
    assert total == pytest.approx(calls * 0.011, rel=1e-3)


def test_a_capped_run_leaves_out_a_model_with_no_price(tmp_path, capsys):
    models = tmp_path / "m.json"
    models.write_text(json.dumps([{"provider": "fake", "model": "rule"}]), encoding="utf-8")
    assert rm.main(["run", "--models", str(models), "--out-dir", str(tmp_path / "r"),
                    "--cache-dir", str(tmp_path / "c"), "--ledger", str(tmp_path / "s.json"),
                    "--max-usd", "5"]) == 1
    assert "gives this model no price" in capsys.readouterr().out


def test_a_reply_the_cap_cut_off_is_asked_again_only_under_a_higher_cap(tmp_path, monkeypatch):
    from quorum.llm import providers
    from quorum.llm.prompt import PromptStyle
    from quorum.llm.runner import fetch
    calls = []

    class Capped(providers.FakeProvider):
        max_tokens = 100

        def complete(self, system, prompt):
            calls.append(self.max_tokens)
            self.last_stop = "max_tokens" if self.max_tokens < 500 else None
            return "" if self.last_stop else '{"answer": "abstain"}'

    low = Capped()
    assert fetch(low, PromptStyle.BLIND, "q", tmp_path)[:3] == ("", "max_tokens", False)
    assert fetch(low, PromptStyle.BLIND, "q", tmp_path)[2] is True      # same cap: served from the cache
    high = Capped()
    high.max_tokens = 1000
    text, stop, cached, _, _ = fetch(high, PromptStyle.BLIND, "q", tmp_path)
    assert (text, stop, cached) == ('{"answer": "abstain"}', None, False)
    assert calls == [100, 1000]


def test_the_run_file_is_built_from_the_cache_without_a_third_call(tmp_path, monkeypatch):
    from quorum.llm import providers
    made = []
    real = providers.FakeProvider.complete

    def flaky(prov, system, prompt):
        made.append(1)
        if len(made) % 5 == 0:
            raise providers.ProviderError("fake HTTP 500")
        return real(prov, system, prompt)
    monkeypatch.setattr(providers.FakeProvider, "complete", flaky)
    common = _priced(tmp_path)
    assert rm.main(["run", *common, "--limit", "60", "--styles", "named"]) == 0
    run = json.loads((tmp_path / "runs" / "fake-rule__named.json").read_text(encoding="utf-8"))
    failed = sum(1 for p in run["predictions"] if p["outcome"] == "failed")
    # 60 first-pass calls (12 fail), 12 second-pass calls (2 fail), and no third pass.
    assert len(made) == 60 + 12 + 1 and failed == 2 and run["run"]["errors"] == 2


# ---- the timeout that ended the first real run, 10 December 2026 ----

def test_a_read_that_times_out_is_a_failed_call_not_a_crash(monkeypatch):
    # A read timing out part-way raises a bare TimeoutError, which is not a URLError.
    import urllib.request
    from quorum.llm import providers
    attempts = []

    def stalled(req, timeout=None):
        attempts.append(1)
        raise TimeoutError("The read operation timed out")
    monkeypatch.setattr(urllib.request, "urlopen", stalled)
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "x")
    p = providers.get_provider("bedrock", "minimax.minimax-m2.5")
    with pytest.raises(providers.ProviderError, match="TimeoutError"):
        p.complete("s", "u")
    assert len(attempts) == providers.MAX_RETRIES


def test_an_unexpected_error_in_one_call_does_not_end_the_run(tmp_path, monkeypatch):
    from quorum.llm import providers
    real = providers.FakeProvider.complete
    seen = []

    def odd(prov, system, prompt):
        seen.append(1)
        if len(seen) == 7:
            raise RuntimeError("something nobody planned for")
        return real(prov, system, prompt)
    monkeypatch.setattr(providers.FakeProvider, "complete", odd)
    assert rm.main(["run", *_priced(tmp_path), "--limit", "40", "--styles", "named", "--workers", "1"]) == 0
    run = json.loads((tmp_path / "runs" / "fake-rule__named.json").read_text(encoding="utf-8"))
    assert len(run["predictions"]) == 40


# ---- what temperature a reply was really asked with, added 11 December 2026 ----

def test_the_run_file_records_the_temperature_each_reply_was_asked_with(tmp_path, monkeypatch):
    # A reviewer asked whether the run file's temperature field records the fallback.
    # It did not: it read the setting of a fresh provider. It now reads the replies.
    from quorum.llm import providers

    class Refuses(providers.BedrockProvider):
        def _post(self, url, payload, headers):
            if "temperature" in payload["inferenceConfig"]:
                raise providers.ProviderError("bedrock HTTP 400: temperature is not supported for this model")
            return {"output": {"message": {"content": [{"text": '{"answer": "abstain"}'}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 5, "outputTokens": 5}}

    class Accepts(Refuses):
        def _post(self, url, payload, headers):
            payload = {**payload, "inferenceConfig": {}}
            return Refuses._post(self, url, payload, headers)

    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "x")
    for cls, expect in ((Refuses, "provider_default"), (Accepts, "sent_0")):
        monkeypatch.setitem(providers._REGISTRY, "bedrock", cls)
        d = tmp_path / cls.__name__
        models = d / "m.json"
        d.mkdir()
        models.write_text(json.dumps([{"provider": "bedrock", "model": "m", "label": "m"}]), encoding="utf-8")
        assert rm.main(["run", "--models", str(models), "--out-dir", str(d / "runs"), "--cache-dir", str(d / "c"),
                        "--ledger", str(d / "s.json"), "--limit", "12", "--styles", "named"]) == 0
        run = json.loads((d / "runs" / "m__named.json").read_text(encoding="utf-8"))
        assert run["temperature"][expect] == 12 and sum(run["temperature"].values()) == 12


# ---- condition names, frozen wordings and wording files, 11 December 2026 ----

def test_conditions_go_by_what_they_test_and_keep_their_cache_values():
    from quorum.llm.prompt import PromptStyle, condition_name, parse_style
    assert [condition_name(s) for s in (PromptStyle.BLIND, PromptStyle.NAMED_UNDATED, PromptStyle.NAMED)] == \
        ["blind", "hindsight", "recall"]
    assert parse_style("recall") is PromptStyle.NAMED and parse_style("named") is PromptStyle.NAMED
    assert parse_style("hindsight") is PromptStyle.NAMED_UNDATED and parse_style("Blind") is PromptStyle.BLIND
    assert PromptStyle.NAMED.value == "named"            # part of every cached reply's key
    with pytest.raises(ValueError):
        parse_style("foresight")


def test_the_seven_wordings_are_frozen_as_they_were_run():
    from quorum.llm import prompt
    lock = json.loads(open("data/wordings.lock.json", encoding="utf-8").read())
    prints = prompt.wording_fingerprints()
    assert set(prompt.WORDINGS) <= set(lock["sha256"])
    for name in prints:
        assert lock["sha256"].get(name) == prints[name], f"wording {name!r} is not frozen as it now reads"
    assert set(lock["written_by"]) == set(lock["sha256"])


def test_a_changed_or_unfrozen_wording_stops_the_stability_stage(tmp_path, monkeypatch, capsys):
    from quorum.llm import prompt
    monkeypatch.setattr(rm, "_locked_wordings", lambda: {**prompt.wording_fingerprints(), "markdown": "0" * 64})
    assert rm.main(["stability", *_priced(tmp_path), "--limit", "5"]) == 1
    out = capsys.readouterr().out
    assert "markdown" in out and "frozen before it is run" in out
    assert not (tmp_path / "runs").exists()


def test_a_wording_file_is_a_wording(tmp_path, monkeypatch):
    from quorum.llm import prompt
    from quorum.adapters.sovereign_history import askable, load_items as load_history
    (tmp_path / "heldout_a.txt").write_text(
        'Decide: investment grade (BBB- / Baa3 or better) or speculative grade (BB+ / Ba1 or worse)?\n\n{body}\n\n'
        'Reply with JSON only: {"answer": "investment_grade" | "speculative" | "abstain", '
        '"probability_speculative": <0 to 1>, "reason": "<short>"}\n', encoding="utf-8")
    monkeypatch.setattr(prompt, "WORDINGS_DIR", tmp_path)
    item = next(it for it in load_history("data/history_raw") if askable(it))
    text = prompt.build_prompt(item, prompt.PromptStyle.NAMED, "heldout_a")
    assert "{body}" not in text and "As at:" in text and text.startswith("Decide:")
    assert "heldout_a" in prompt.all_wordings() and "heldout_a" in prompt.wording_fingerprints()
    (tmp_path / "bad.txt").write_text("no marker here", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly once"):
        prompt.file_wordings()


def test_stability_runs_the_conditions_and_wordings_it_is_given(tmp_path):
    common = _priced(tmp_path)
    assert rm.main(["stability", *common, "--limit", "10", "--repeats", "1",
                    "--stability-styles", "blind,recall", "--wordings", "base,markdown"]) == 0
    names = sorted(p.name for p in (tmp_path / "runs").glob("*.json"))
    assert names == ["fake-rule__blind.json", "fake-rule__blind__markdown__r0.json",
                     "fake-rule__named.json", "fake-rule__named__markdown__r0.json"]
    run = json.loads((tmp_path / "runs" / "fake-rule__named__markdown__r0.json").read_text(encoding="utf-8"))
    assert run["condition"] == "recall" and run["style"] == "named" and len(run["wording_fingerprint"]) == 64


def test_the_contrast_is_taken_inside_each_wording(tmp_path, panel, monkeypatch):
    monkeypatch.setattr(ar, "BOOT", 20)
    common = _priced(tmp_path)
    assert rm.main(["stability", *common, "--repeats", "1", "--stability-styles", "blind,recall",
                    "--wordings", "base,markdown,item_first"]) == 0
    runs = [ar.load_run(f) for f in sorted((tmp_path / "runs").glob("*.json"))]
    c = ar.wording_contrasts(runs, panel)
    assert [r["wording"] for r in c["wordings"]] == ["base", "item_first", "markdown"]
    # Checked by hand for one wording: abstention blind minus recall on contested items answered in both.
    by = {(r["style"], r["wording"]): r for r in runs}
    b, n = by[("blind", "markdown")], by[("named", "markdown")]
    ids = [i for i in b["rows"] if panel.items[i].agreement != "unanimous"]
    hand = 100.0 * (sum(b["rows"][i][0] == "abstain" for i in ids) - sum(n["rows"][i][0] == "abstain" for i in ids)) / len(ids)
    row = next(r for r in c["wordings"] if r["wording"] == "markdown")
    assert row["abstain_contrast"] == pytest.approx(hand) and row["n"] == len(ids)
    assert c["abstain"]["of"] == 3
    # Force recall to abstain everywhere in one wording: that wording's contrast turns negative.
    for i in ids:
        n["rows"][i] = ("abstain", None, 0.5)
    c2 = ar.wording_contrasts(runs, panel)
    assert next(r for r in c2["wordings"] if r["wording"] == "markdown")["abstain_contrast"] < 0
    assert c2["abstain"]["positive_in"] <= 2
    out = tmp_path / "a"
    assert ar.main(["--runs", str(tmp_path / "runs"), "--out", str(out)]) == 0
    text = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert "inside each wording" in text and "| recall |" in text and "named_undated" not in text


def test_every_wording_file_asks_the_same_question_and_reads_back():
    # The six rules of the handoff that code can check; the rest were read by eye.
    from quorum.llm import prompt
    from quorum.llm.providers import FakeProvider
    from quorum.adapters.sovereign_history import askable, load_items as load_history
    files = prompt.file_wordings()
    assert set(files) == {"heldout_1", "heldout_2", "heldout_3"}
    item = next(it for it in load_history("data/history_raw") if askable(it))
    for name, text in files.items():
        assert text.count("{body}") == 1
        for needed in ("BBB- / Baa3", "BB+ / Ba1", "investment_grade", "speculative", "abstain",
                       "probability_speculative", "reason", "never counted against you", "JSON"):
            assert needed in text, f"{name} lacks {needed!r}"
        low = text.lower()
        for banned in ("step by step", "example", "for instance", "if unsure", "when in doubt", "you should abstain"):
            assert banned not in low, f"{name} carries {banned!r}"
        for style in (prompt.PromptStyle.BLIND, prompt.PromptStyle.NAMED):
            p = prompt.build_prompt(item, style, name)
            assert "GDP per capita" in p and "{body}" not in p
            assert ("As at:" in p) == (style is prompt.PromptStyle.NAMED)
            assert prompt.read_reply(FakeProvider().complete(prompt.SYSTEM, p)).outcome in ("verdict", "abstain")


# ---- the vote-share score, added 11 December 2026 ----

def test_the_vote_share_score_rewards_stating_the_split_and_not_vagueness():
    for share in (0.0, 1 / 3, 0.5, 2 / 3, 1.0):
        best = ar.vote_score(share, share)
        assert best == pytest.approx(share * (1 - share))
        assert ar.vote_score(0.5, share) == pytest.approx(0.25)          # always fifty-fifty
        for p in (0.0, 0.2, 0.5, 0.9, 1.0):
            assert ar.vote_score(p, share) >= best - 1e-12               # nothing beats the vote share
    # Two of three agencies say speculative: stating the majority with confidence is worse than fifty-fifty.
    assert ar.vote_score(1.0, 2 / 3) > ar.vote_score(0.5, 2 / 3) > ar.vote_score(2 / 3, 2 / 3)


def test_vote_share_figures_are_weighted_to_the_panel_and_match_a_hand_count(runs_dir, panel):
    run = ar.load_run(runs_dir / "fake-rule__named.json")
    a = ar.analyse(run, panel, random.Random(0))["vote_share"]
    rows = [(i, r) for i, r in run["rows"].items() if r[0] in ("verdict", "abstain") and r[2] is not None]
    plain = sum(ar.vote_score(r[2], panel.share[i]) for i, r in rows) / len(rows)
    assert a["unweighted_all"] == pytest.approx(plain)
    con = [ar.vote_score(r[2], panel.share[i]) for i, r in rows if panel.items[i].agreement != "unanimous"]
    una = [ar.vote_score(r[2], panel.share[i]) for i, r in rows if panel.items[i].agreement == "unanimous"]
    assert a["contested"] == pytest.approx(sum(con) / len(con)) and a["unanimous"] == pytest.approx(sum(una) / len(una))
    n_u, n_c = panel.askable_by_stratum["unanimous"], panel.askable_by_stratum["contested"]
    assert (n_u, n_c) == (2599, 437)
    assert a["all"] == pytest.approx((a["unanimous"] * n_u + a["contested"] * n_c) / (n_u + n_c))
    assert a["best_possible"] < a["persistence"] < a["always_half"]
    # A run that states last quarter's vote share exactly has no skill against persistence, by construction.
    for i, r in list(run["rows"].items()):
        prev = panel.previous_share[i]
        run["rows"][i] = (r[0], r[1], prev if prev is not None else 0.5)
    assert ar.analyse(run, panel, random.Random(0))["vote_share"]["skill_vs_persistence"] == pytest.approx(0.0, abs=1e-12)


# ---- the per-wording contrast with country bands, added 15 December 2026 ----

def test_wording_contrast_matches_a_hand_count_and_bands_cover_it(tmp_path, panel, monkeypatch):
    import wording_contrast as wc
    monkeypatch.setattr(wc, "DRAWS", 200)
    common = _priced(tmp_path)
    assert rm.main(["stability", *common, "--repeats", "1", "--stability-styles", "blind,recall",
                    "--wordings", "base,markdown,heldout_1"]) == 0
    out = tmp_path / "wc.json"
    assert wc.main(["--runs", str(tmp_path / "runs"), "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["fingerprint_faults"] == [] and d["fingerprint_checked"] == d["files"] == 6
    m = d["models"]["fake-rule"]
    assert m["n_wordings"] == 3 and set(m["wordings"]) == {"base", "markdown", "heldout_1"}
    assert m["wordings"]["heldout_1"]["author"] == "second AI session"
    runs = {(r["style"], r["wording"]): r for r in (ar.load_run(f) for f in (tmp_path / "runs").glob("*.json"))}
    b, n = runs[("blind", "markdown")], runs[("named", "markdown")]
    ids = [i for i in b["rows"] if panel.items[i].agreement != "unanimous"]
    hand = 100.0 * (sum(b["rows"][i][0] == "abstain" for i in ids) - sum(n["rows"][i][0] == "abstain" for i in ids)) / len(ids)
    w = m["wordings"]["markdown"]
    assert w["abstain_contrast"] == pytest.approx(hand) and w["n"] == len(ids)
    lo, hi = w["abstain_contrast_band"]
    assert lo <= hand <= hi
    vals = [m["wordings"][k]["abstain_contrast"] for k in m["wordings"]]
    assert m["pooled"]["all_abstain"] == pytest.approx(sum(vals) / 3)


def test_wording_contrast_flags_a_run_whose_wording_changed(tmp_path, monkeypatch):
    import wording_contrast as wc
    monkeypatch.setattr(wc, "DRAWS", 20)
    common = _priced(tmp_path)
    assert rm.main(["stability", *common, "--repeats", "1", "--stability-styles", "blind,recall",
                    "--wordings", "base,markdown", "--limit", "40"]) == 0
    f = tmp_path / "runs" / "fake-rule__blind__markdown__r0.json"
    run = json.loads(f.read_text(encoding="utf-8"))
    run["wording_fingerprint"] = "0" * 64
    f.write_text(json.dumps(run), encoding="utf-8")
    out = tmp_path / "wc.json"
    wc.main(["--runs", str(tmp_path / "runs"), "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["fingerprint_faults"] == ["fake-rule__blind__markdown__r0.json"]


def _synthetic_run(path, model, style, wording, rows):
    preds = [{"item_id": i, "label": lab, "confidence": conf, "outcome": out, "raw": None}
             for i, (out, lab, conf) in rows.items()]
    path.write_text(json.dumps({"model": model, "model_id": model, "provider": "fake", "style": style,
                                "wording": wording, "repeat": 0, "predictions": preds}), encoding="utf-8")


def test_quarters_gained_accuracy_matches_a_hand_count(tmp_path, panel, monkeypatch):
    import option_c_followups as oc
    import wording_contrast as wc
    monkeypatch.setattr(oc, "DRAWS", 50)
    ids = sorted(i for i, it in panel.items.items()
                 if it.agreement != "unanimous" and it.majority_label is not None)[:60]
    runs = tmp_path / "runs"
    runs.mkdir()
    hand = {}
    for k, w in enumerate(("base", "markdown")):
        blind = {i: ("abstain", None, None) if j % 3 else ("verdict", panel.items[i].majority_label, 0.9)
                 for j, i in enumerate(ids)}
        # Named: right on every other quarter, wrong on the rest; shifted between wordings.
        named = {i: ("verdict", panel.items[i].majority_label if (j + k) % 2 else 1 - panel.items[i].majority_label, 0.8)
                 for j, i in enumerate(ids)}
        _synthetic_run(runs / f"m__blind__{w}.json", "m", "blind", w, blind)
        _synthetic_run(runs / f"m__named__{w}.json", "m", "named", w, named)
        gained = [i for i in ids if blind[i][0] == "abstain"]
        hand[w] = (100.0 * sum(named[i][1] == panel.items[i].majority_label for i in gained) / len(gained),
                   100.0 * sum(panel.items[i].majority_label == 0 for i in gained) / len(gained), len(gained))
    out = tmp_path / "f.json"
    assert oc.main(["--runs", str(runs), "--out", str(out)]) == 0
    m = json.loads(out.read_text(encoding="utf-8"))["models"]["m"]
    for w, (acc, ig, n) in hand.items():
        assert m["wordings"][w]["gained_n"] == n
        assert m["wordings"][w]["gained_recall_acc"] == pytest.approx(acc)
        assert m["wordings"][w]["gained_always_ig"] == pytest.approx(ig)
    p = m["pooled"]["all"]
    assert p["gained_recall_acc"] == pytest.approx((hand["base"][0] + hand["markdown"][0]) / 2)
    assert p["gained_minus_always_ig"] == pytest.approx(p["gained_recall_acc"] - p["gained_always_ig"])
    assert m["pooled"]["where_it_abstains"]["wordings"] == ["base", "markdown"]
    assert wc.LATER == ("heldout_1", "heldout_2", "heldout_3")


def test_the_matrix_asks_again_when_the_system_prompt_has_changed(tmp_path, monkeypatch):
    # The matrix decides what to ask with its own check; it must agree with fetch,
    # or a changed system prompt leaves every item unasked and then failed.
    import quorum.llm.runner as runner
    from quorum.llm import PromptStyle
    from quorum.llm.providers import FakeProvider
    provider = FakeProvider()
    runner.fetch(provider, PromptStyle.BLIND, "a prompt", tmp_path)
    path = next(tmp_path.glob("*.json"))
    assert rm._needs_call(path, provider) is False
    monkeypatch.setattr(runner, "SYSTEM", runner.SYSTEM + " Answer in one sentence.")
    assert rm._needs_call(path, provider) is True
