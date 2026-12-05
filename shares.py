"""Turn scores into percentages that add up to 100, like a classifier's output.

The percentages say how well each shown quote fits *compared with the
others shown*. They are not probabilities that a quote is "right".
"""

from __future__ import annotations

import math

# Similarity scores sit close together (e.g. 0.31-0.37), so a small
# temperature spreads them out; the model's 0-100 fit scores are far apart
# already, so they get a larger one.
SIMILARITY_TEMPERATURE = 0.03
FIT_TEMPERATURE = 8.0


def softmax_shares(values: list[float], temperature: float) -> list[float]:
    """Percentages (summing to 100) where a higher value gets a bigger share.

    A lower temperature makes the top value win by more. Non-finite values
    get no share. If nothing is usable, the shares are equal.
    """
    if not values:
        return []
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive number")
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return round_to_total([100.0 / len(values)] * len(values))
    top = max(finite)  # subtracting the top keeps exp() from overflowing
    weights = [math.exp((v - top) / temperature) if math.isfinite(v) else 0.0 for v in values]
    total = sum(weights)
    return round_to_total([100.0 * w / total for w in weights])


def round_to_total(values: list[float], total: float = 100.0, decimals: int = 1) -> list[float]:
    """Scale values so they add up to `total`, rounded to `decimals` places.

    The values are normalised first, so [60, 60] becomes [50.0, 50.0].
    Negative and non-finite values count as 0; if nothing is left, the
    total is split equally. Rounding uses the largest-remainder method:
    round everything down, then give the leftover steps to the values that
    lost the most in rounding (earlier values win ties).
    """
    if not values:
        return []
    clean = [v if math.isfinite(v) and v > 0 else 0.0 for v in values]
    biggest = max(clean)
    if biggest <= 0:
        clean = [1.0] * len(values)
    else:
        # Dividing by the biggest first keeps huge values (1e308) from
        # overflowing the sum to infinity
        clean = [v / biggest for v in clean]
    weight = sum(clean)
    step = 10 ** decimals
    target = round(total * step)
    scaled = [v / weight * target for v in clean]
    floors = [math.floor(s) for s in scaled]
    leftover = target - sum(floors)
    by_remainder = sorted(range(len(values)), key=lambda i: (-(scaled[i] - floors[i]), i))
    for i in by_remainder[:leftover]:
        floors[i] += 1
    return [f / step for f in floors]