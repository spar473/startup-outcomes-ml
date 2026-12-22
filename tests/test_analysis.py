import numpy as np
import pandas as pd
import pytest

from startup_outcomes import analysis as an
from startup_outcomes import calibrate as cb
from startup_outcomes import sealed, sensitivity
from startup_outcomes.final import FINAL_CATEGORICAL, FINAL_MODEL, FINAL_NUMERIC, development_data
from startup_outcomes.ladder import ladder_predictions
from startup_outcomes.splits import SEALED_CUTOFF, SealedError

ARGS = (FINAL_MODEL, FINAL_NUMERIC, FINAL_CATEGORICAL)


@pytest.fixture(scope="module")
def dev(tables):
    folds, data = development_data(tables)
    preds, _ = ladder_predictions(tables, data, folds, numeric=FINAL_NUMERIC,
                                  categorical=FINAL_CATEGORICAL, rungs=(FINAL_MODEL,))
    return folds, data, preds


def test_calibrator_uses_only_the_last_training_cutoff_and_no_test_rows(dev):
    folds, data, _ = dev
    fold = folds[-1]
    x = np.linspace(0, 1, 50)
    base = cb.fit_calibrator(data, fold, *ARGS, {}).predict(x)
    noisy = data.copy()
    noisy.loc[noisy["cutoff"] >= fold.test_cutoff, "y"] = 1
    assert (cb.fit_calibrator(noisy, fold, *ARGS, {}).predict(x) == base).all()


def test_calibration_keeps_the_order_of_scores(dev):
    folds, data, _ = dev
    p = cb.calibrated_predictions(data, folds[-1:], *ARGS).sort_values("raw")
    assert p["calibrated"].is_monotonic_increasing


def test_reliability_table_on_known_probabilities():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    t = cb.reliability_table(y, p)
    assert t["n"].sum() == 20000
    assert (t["predicted"] - t["observed"]).abs().max() < 0.03
    assert cb.calibration_error(y, p) < 0.02 < cb.calibration_error(y, p**3)


def test_record_groups_follow_recording_dates(tables, dev):
    _, _, preds = dev
    g = an.record_group(tables, preds)
    assert (g["added_later"] ^ g["on_file"]).all()
    assert not (g["all_on_file"] & ~g["on_file"]).any()
    rec = tables.companies.set_index("company_id")["recorded_at"].reindex(preds["company_id"]).to_numpy()
    assert (g["on_file"].to_numpy() == (rec < preds["cutoff"].to_numpy())).all()


def test_gap_is_paired_and_zero_for_everyone(dev):
    _, _, preds = dev
    everyone = pd.Series(True, index=preds.index)
    first_year = preds["cutoff"] == preds["cutoff"].min()
    g = an.gap_to_everyone(preds, FINAL_MODEL, {"all": everyone, "late": ~first_year}, n_boot=10)
    assert g.loc[0, ["gap", "lo", "hi"]].abs().max() == 0
    assert g.loc[1, "gap"] != 0


def test_importance_finds_the_feature_that_matters(dev):
    folds, data, _ = dev
    rng = np.random.default_rng(0)
    data = data.assign(n_rounds=rng.normal(size=len(data)))
    data["y"] = (data["n_rounds"] + rng.normal(size=len(data)) * 0.3 > 0).astype(int)
    imp = an.permutation_importance(data, folds[:1], *ARGS, repeats=3)
    assert imp.loc[0, "feature"] == "n_rounds"


def test_attribute_groups_cover_every_row_once(dev):
    _, data, preds = dev
    for masks in an.by_attribute(data, preds).values():
        assert (sum(m.astype(int) for m in masks.values()) == 1).all()


def test_confident_errors_are_aggregates(dev):
    _, data, preds = dev
    t = an.confident_errors(data, preds, FINAL_MODEL, FINAL_NUMERIC)
    assert set(t.columns) <= {"High score, success", "High score, no event", "Low score, no event",
                              "Low score, success"}
    assert "company_id" not in t.index


def test_sensitivity_variants_change_only_what_they_say(tables):
    assert "other" not in set(sensitivity.equity_only(tables).rounds["round_type"])
    merged = sensitivity.merge_close_rounds(tables).rounds.sort_values(["company_id", "date"])
    assert len(merged) <= len(tables.rounds)
    first = tables.rounds.groupby("company_id")["date"].min()
    pd.testing.assert_series_equal(merged.groupby("company_id")["date"].min(), first)


def test_sealed_score_covers_only_the_sealed_cutoff(tables):
    r = sealed.score(tables, n_boot=10)
    assert r["test_cutoff"] == SEALED_CUTOFF
    assert max(r["train_cutoffs"]) == "2008-12-31"
    assert {"logistic", "calibrated", "default_boosting", "default_logistic"} <= set(r["metrics"]["model"])


def test_sealed_result_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(sealed, "RESULTS", tmp_path)
    monkeypatch.setattr("startup_outcomes.provenance.RESULTS", tmp_path)
    (tmp_path / "sealed_test.json").write_text('{"kept": true}')
    monkeypatch.setattr(sealed, "score", lambda *a, **k: pytest.fail("the sealed test was re-scored"))
    monkeypatch.setattr(sealed, "stamp", lambda *_: {"synthetic": False, "commit": "abc"})
    assert sealed.run_once("crunchbase2013") == {"kept": True}


def test_sealed_run_needs_committed_code(tmp_path, monkeypatch):
    monkeypatch.setattr(sealed, "RESULTS", tmp_path)
    monkeypatch.setattr(sealed, "stamp", lambda *_: {"synthetic": False, "commit": "abc+uncommitted code"})
    with pytest.raises(SealedError, match="Commit"):
        sealed.run_once("crunchbase2013")
