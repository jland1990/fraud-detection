import pytest

from analyze_fraud import load_inputs, score_transactions
from risk_rules import label_risk, score_transaction


def make_tx(**overrides):
    """A clean, everyday transaction that triggers no risk rules (score 0).

    Each test changes only the fields it cares about, so the expected score
    is easy to read straight from the scoring rules.
    """
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50.0,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# --- Original tests -----------------------------------------------------------


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


# --- The four corrected rules -------------------------------------------------
# Each of these signals used to LOWER the score. These tests fail if any of
# them is ever reversed again.


def test_baseline_transaction_scores_zero():
    assert score_transaction(make_tx()) == 0


def test_high_risk_device_adds_risk():
    assert score_transaction(make_tx(device_risk_score=85)) == 25


def test_international_transaction_adds_risk():
    assert score_transaction(make_tx(is_international=1)) == 15


def test_high_velocity_adds_risk():
    assert score_transaction(make_tx(velocity_24h=8)) == 20


def test_prior_chargebacks_add_risk():
    assert score_transaction(make_tx(prior_chargebacks=1)) == 5
    assert score_transaction(make_tx(prior_chargebacks=3)) == 20


# --- Boundary values for each risk factor -------------------------------------
# Checks the points awarded just below, at, and above every threshold.


@pytest.mark.parametrize(
    "device_risk_score, expected",
    [(0, 0), (39, 0), (40, 10), (69, 10), (70, 25), (100, 25)],
)
def test_device_risk_boundaries(device_risk_score, expected):
    assert score_transaction(make_tx(device_risk_score=device_risk_score)) == expected


@pytest.mark.parametrize("is_international, expected", [(0, 0), (1, 15)])
def test_international_boundaries(is_international, expected):
    assert score_transaction(make_tx(is_international=is_international)) == expected


@pytest.mark.parametrize(
    "amount_usd, expected",
    [(0, 0), (499.99, 0), (500, 10), (999.99, 10), (1000, 25), (5000, 25)],
)
def test_amount_boundaries(amount_usd, expected):
    assert score_transaction(make_tx(amount_usd=amount_usd)) == expected


@pytest.mark.parametrize(
    "velocity_24h, expected",
    [(0, 0), (2, 0), (3, 5), (5, 5), (6, 20), (15, 20)],
)
def test_velocity_boundaries(velocity_24h, expected):
    assert score_transaction(make_tx(velocity_24h=velocity_24h)) == expected


@pytest.mark.parametrize(
    "failed_logins_24h, expected",
    [(0, 0), (1, 0), (2, 10), (4, 10), (5, 20), (10, 20)],
)
def test_failed_login_boundaries(failed_logins_24h, expected):
    assert score_transaction(make_tx(failed_logins_24h=failed_logins_24h)) == expected


@pytest.mark.parametrize(
    "prior_chargebacks, expected",
    [(0, 0), (1, 5), (2, 20), (5, 20)],
)
def test_prior_chargeback_boundaries(prior_chargebacks, expected):
    assert score_transaction(make_tx(prior_chargebacks=prior_chargebacks)) == expected


# --- Riskier input never lowers the score -------------------------------------
# The original bugs created "cliffs": e.g. device risk 69 scored higher than 70.
# Stepping each factor upward must never make the score go down.


@pytest.mark.parametrize(
    "field, values",
    [
        ("device_risk_score", [0, 39, 40, 69, 70, 100]),
        ("is_international", [0, 1]),
        ("amount_usd", [0, 499.99, 500, 999.99, 1000, 5000]),
        ("velocity_24h", [0, 2, 3, 5, 6, 15]),
        ("failed_logins_24h", [0, 1, 2, 4, 5, 10]),
        ("prior_chargebacks", [0, 1, 2, 5]),
    ],
)
def test_riskier_values_never_lower_the_score(field, values):
    scores = [score_transaction(make_tx(**{field: value})) for value in values]
    assert scores == sorted(scores), f"{field} scores went down: {scores}"


# --- Classification thresholds ------------------------------------------------


@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),
        (59, "medium"),
        (60, "high"),
        (100, "high"),
    ],
)
def test_label_risk_boundaries(score, expected):
    assert label_risk(score) == expected


# --- Minimum and maximum scores -----------------------------------------------


def test_minimum_score_is_zero():
    assert score_transaction(make_tx()) == 0
    assert label_risk(score_transaction(make_tx())) == "low"


def test_maximum_score_is_capped_at_100():
    # Every rule at its highest level adds up to 125 points; the score caps at 100.
    worst_case = make_tx(
        device_risk_score=100,
        is_international=1,
        amount_usd=5000,
        velocity_24h=15,
        failed_logins_24h=10,
        prior_chargebacks=5,
    )
    assert score_transaction(worst_case) == 100
    assert label_risk(score_transaction(worst_case)) == "high"


# --- Combinations of risk factors ---------------------------------------------


def test_risky_device_and_international_is_medium():
    tx = make_tx(device_risk_score=75, is_international=1)
    assert score_transaction(tx) == 40  # 25 + 15
    assert label_risk(score_transaction(tx)) == "medium"


def test_risky_device_international_and_high_velocity_is_high():
    tx = make_tx(device_risk_score=75, is_international=1, velocity_24h=6)
    assert score_transaction(tx) == 60  # 25 + 15 + 20, exactly the high cutoff
    assert label_risk(score_transaction(tx)) == "high"


def test_account_takeover_pattern_is_high():
    # Many failed logins, then a risky device spending abroad.
    tx = make_tx(failed_logins_24h=6, device_risk_score=72, is_international=1)
    assert score_transaction(tx) == 60  # 20 + 25 + 15
    assert label_risk(score_transaction(tx)) == "high"


def test_repeat_offender_with_moderate_signals_is_medium():
    tx = make_tx(prior_chargebacks=2, amount_usd=600)
    assert score_transaction(tx) == 30  # 20 + 10
    assert label_risk(score_transaction(tx)) == "medium"


# --- Legitimate vs fraudulent scenarios ---------------------------------------


def test_everyday_domestic_purchase_is_low_risk():
    tx = make_tx(amount_usd=45.20, device_risk_score=8)
    assert label_risk(score_transaction(tx)) == "low"


def test_large_purchase_from_trusted_customer_is_not_high_risk():
    # A big domestic purchase on a normal device should not be treated as fraud.
    tx = make_tx(amount_usd=2400, device_risk_score=20)
    assert score_transaction(tx) == 25
    assert label_risk(score_transaction(tx)) == "low"


def test_card_testing_pattern_is_high_risk():
    # Small amounts, but a burst of activity from a risky foreign device.
    tx = make_tx(
        amount_usd=49.99,
        device_risk_score=72,
        is_international=1,
        velocity_24h=9,
        failed_logins_24h=7,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_stolen_card_large_purchase_is_high_risk():
    tx = make_tx(
        amount_usd=1250,
        device_risk_score=81,
        is_international=1,
        velocity_24h=6,
        failed_logins_24h=5,
    )
    assert score_transaction(tx) == 100
    assert label_risk(score_transaction(tx)) == "high"


# --- Regression check against the sample data ---------------------------------


def test_all_known_chargebacks_are_flagged_in_sample_data():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert len(fraud) == len(chargebacks)
    assert (fraud["risk_label"] != "low").all(), "A known fraud case was labelled low risk"

    high = scored[scored["risk_label"] == "high"]
    assert high["transaction_id"].isin(chargebacks["transaction_id"]).all(), (
        "A legitimate transaction was labelled high risk"
    )
