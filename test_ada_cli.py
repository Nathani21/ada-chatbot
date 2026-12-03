import argparse

import pytest

from ada_cli import CANDIDATES, candidate_count, positive_int


def test_plain_search_fetches_exactly_what_was_asked():
    assert candidate_count(20, use_rerank=False) == 20


def test_rerank_fetches_the_model_pool():
    assert candidate_count(20, use_rerank=True) == CANDIDATES


@pytest.mark.parametrize("text, expected", [("1", 1), ("20", 20)])
def test_positive_int_accepts_whole_numbers(text, expected):
    assert positive_int(text) == expected


@pytest.mark.parametrize("text", ["0", "-3", "two", "1.5"])
def test_positive_int_rejects_the_rest(text):
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int(text)