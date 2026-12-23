"""Cleaning rules found necessary by the data audit. Each has a reason in docs/DATA_CARD.md."""

import pandas as pd
import pytest

from startup_outcomes import synthetic
from startup_outcomes.features import features_as_of
from startup_outcomes.ingest import SchemaError, load

T = pd.Timestamp("2009-12-31")


@pytest.fixture()
def dirty(tmp_path):
    files = synthetic.generate(n_companies=80, seed=5)
    fr = files["funding_rounds.csv"]
    base = fr.iloc[0]
    zero = base.to_dict() | {"funding_round_id": 9001, "funded_at": "2005-02-03", "raised_amount_usd": 0}
    twin = base.to_dict() | {"funding_round_id": 9002}
    orphan = base.to_dict() | {"funding_round_id": 9003, "object_id": "c:999999"}
    files["funding_rounds.csv"] = pd.concat([fr, pd.DataFrame([zero, twin, orphan])], ignore_index=True)
    files["investments.csv"] = pd.concat([files["investments.csv"], pd.DataFrame(
        [{"funding_round_id": 9002, "funded_object_id": base["object_id"], "investor_object_id": "f:777"}]
    )], ignore_index=True)
    for name, df in files.items():
        df.to_csv(tmp_path / name, index=False)
    return load(tmp_path), base


def test_zero_amount_is_missing_not_zero(dirty):
    tables, _ = dirty
    assert not (tables.rounds["amount_usd"] == 0).any()
    assert tables.rounds.set_index("round_id").loc["9001", "amount_usd"] != 0


def test_exact_duplicate_round_counts_once_and_keeps_its_investors(dirty):
    tables, base = dirty
    assert "9002" not in set(tables.rounds["round_id"])
    inv = tables.investments[tables.investments["investor_id"] == "f:777"]
    assert inv["round_id"].tolist() == [str(base["funding_round_id"])]


def test_rounds_of_companies_missing_from_objects_are_dropped(dirty):
    tables, _ = dirty
    assert "c:999999" not in set(tables.rounds["company_id"])


def test_text_that_is_not_a_date_is_an_error(tmp_path):
    files = synthetic.generate(n_companies=80, seed=5)
    files["acquisitions.csv"] = pd.DataFrame([{"acquisition_id": 1, "acquired_object_id": "c:1",
                                               "acquired_at": "sometime in 2009", "price_amount": 1}])
    for name, df in files.items():
        df.to_csv(tmp_path / name, index=False)
    with pytest.raises(SchemaError, match="acquired_at"):
        load(tmp_path)


def test_recording_dates_are_kept_for_audit_but_never_reach_features(tables):
    assert tables.rounds["recorded_at"].notna().all()
    assert tables.companies["recorded_at"].notna().all()
    assert not [c for c in features_as_of(tables, T).columns if "record" in c]
