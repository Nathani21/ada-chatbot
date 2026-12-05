import math

import pytest

from shares import round_to_total, softmax_shares


def test_shares_add_up_to_100_and_follow_the_order():
    shares = softmax_shares([0.37, 0.34, 0.32, 0.31, 0.31], temperature=0.03)
    assert sum(shares) == pytest.approx(100.0)
    assert shares == sorted(shares, reverse=True)
    assert shares[3] == shares[4]  # equal scores, equal shares


def test_lower_temperature_makes_the_top_win_by_more():
    sharp = softmax_shares([0.4, 0.3], temperature=0.01)
    soft = softmax_shares([0.4, 0.3], temperature=0.1)
    assert sharp[0] > soft[0] > 50


def test_single_value_gets_everything():
    assert softmax_shares([0.2], 0.03) == [100.0]


def test_empty():
    assert softmax_shares([], 0.03) == []
    assert round_to_total([]) == []


def test_huge_values_do_not_overflow():
    shares = softmax_shares([1000.0, 999.0], temperature=0.01)
    assert shares == [100.0, 0.0]


def test_non_finite_values_get_nothing():
    assert softmax_shares([0.5, math.nan, -math.inf], 0.1) == [100.0, 0.0, 0.0]
    assert softmax_shares([math.nan, math.nan], 0.1) == [50.0, 50.0]


@pytest.mark.parametrize("temperature", [0, -1, math.nan, math.inf])
def test_temperature_must_be_a_positive_number(temperature):
    with pytest.raises(ValueError):
        softmax_shares([1.0], temperature)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([33.33, 33.33, 33.34], [33.3, 33.3, 33.4]),
        ([100 / 3] * 3, [33.4, 33.3, 33.3]),       # leftover goes to the first tie
        ([66.66, 33.34], [66.7, 33.3]),
    ],
)
def test_round_to_total_keeps_the_sum(values, expected):
    result = round_to_total(values)
    assert result == expected
    assert sum(result) == pytest.approx(100.0)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([60.0, 60.0], [50.0, 50.0]),              # normalised, not just rounded
        ([1.0, 3.0], [25.0, 75.0]),
        ([0.0, 0.0], [50.0, 50.0]),                # nothing to go on: equal split
        ([math.nan, 100.0], [0.0, 100.0]),         # non-finite counts as 0
        ([math.inf, 1.0], [0.0, 100.0]),
        ([-5.0, 5.0], [0.0, 100.0]),               # negative counts as 0
        ([math.nan, math.nan, math.nan], [33.4, 33.3, 33.3]),
        ([1.7e308, 1e308], [63.0, 37.0]),          # huge but finite: no overflow
    ],
)
def test_round_to_total_handles_odd_input(values, expected):
    result = round_to_total(values)
    assert result == expected
    assert sum(result) == pytest.approx(100.0)


def test_round_to_total_custom_total_and_decimals():
    assert round_to_total([1.0, 1.0, 1.0], total=1.0, decimals=2) == [0.34, 0.33, 0.33]