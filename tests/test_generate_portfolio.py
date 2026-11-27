import pandas as pd

from data.generate_portfolio import dpd_bucket, generate

HIDDEN = {"archetype", "willingness_to_pay", "ability_to_pay", "paid_within_7d"}


def test_same_seed_same_data():
    p1, t1 = generate(seed=123, n=50)
    p2, t2 = generate(seed=123, n=50)
    pd.testing.assert_frame_equal(p1, p2)
    pd.testing.assert_frame_equal(t1, t2)


def test_different_seed_different_data():
    p1, _ = generate(seed=1, n=50)
    p2, _ = generate(seed=2, n=50)
    assert not p1.equals(p2)


def test_hidden_fields_never_leak_into_portfolio():
    portfolio, truth = generate(seed=0, n=20)
    assert HIDDEN.isdisjoint(portfolio.columns)
    assert HIDDEN <= set(truth.columns)


def test_internal_consistency():
    p, _ = generate(seed=0, n=200)
    assert (p.past_promises_kept <= p.past_promises_made).all()
    assert (p.contact_attempts_today <= p.contact_attempts_7d).all()
    assert (p.dpd.apply(dpd_bucket) == p.dpd_bucket).all()
    assert p.borrower_id.is_unique


def test_bucket_edges():
    assert [dpd_bucket(d) for d in (1, 30, 31, 60, 61, 90, 91)] == \
        ["1-30", "1-30", "31-60", "31-60", "61-90", "61-90", "90+"]
