import numpy as np
import pandas as pd
import pytest

from data.generate_portfolio import generate
from scoring.propensity import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_call_list, build_features,
                                make_models, top_fraction_precision)


@pytest.fixture(scope="module")
def small_world():
    return generate(seed=3, n=120)


def test_features_are_observable_only(small_world):
    portfolio, _ = small_world
    X = build_features(portfolio)
    assert list(X.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    for banned in ["name", "dob", "state", "preferred_language", "loan_last4", "archetype"]:
        assert banned not in X.columns
    assert not X[NUMERIC_FEATURES].isna().any().any()


def test_hidden_columns_rejected(small_world):
    portfolio, truth = small_world
    with pytest.raises(ValueError, match="Hidden"):
        build_features(portfolio.merge(truth, on="borrower_id"))


def test_promise_rate_handles_no_history():
    portfolio, _ = generate(seed=0, n=60)
    X = build_features(portfolio)
    none = X[X.has_promise_history == 0]
    assert (none.promise_keep_rate == 0).all()
    assert ((X.promise_keep_rate >= 0) & (X.promise_keep_rate <= 1)).all()


def test_top_fraction_precision():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1])
    assert top_fraction_precision(y, scores, 0.1) == 1.0   # top 1 = paid
    assert top_fraction_precision(y, scores, 0.2) == 0.5   # top 2 = paid, not paid
    assert top_fraction_precision(y, scores, 0.3) == pytest.approx(2 / 3)


def test_call_list_only_contains_gate_allowed_and_is_ranked(small_world):
    portfolio, truth = small_world
    model = make_models()["logistic_regression"].fit(build_features(portfolio), truth.paid_within_7d.astype(int))
    now = pd.Timestamp("2026-11-27T10:00:00+05:30").to_pydatetime()
    cl = build_call_list(model, portfolio, now)
    blocked = portfolio[portfolio.open_complaint | portfolio.dispute_flag | portfolio.do_not_contact
                        | portfolio.legal_hold | (portfolio.contact_attempts_today >= 3)]
    assert set(cl.borrower_id).isdisjoint(blocked.borrower_id)
    assert cl.propensity.is_monotonic_decreasing
    assert list(cl["rank"]) == list(range(1, len(cl) + 1))


def test_call_list_empty_outside_window(small_world):
    portfolio, truth = small_world
    model = make_models()["logistic_regression"].fit(build_features(portfolio), truth.paid_within_7d.astype(int))
    now = pd.Timestamp("2026-11-27T03:00:00+05:30").to_pydatetime()
    assert len(build_call_list(model, portfolio, now)) == 0  # no callback requests at 03:00 in the data
