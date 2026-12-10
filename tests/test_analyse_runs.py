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
