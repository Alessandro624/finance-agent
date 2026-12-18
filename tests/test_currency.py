import pytest

from src.store.db import cents


@pytest.mark.parametrize(
    "value, expected",
    [
        (1.005, 101),
        (-1.005, -101),
        (0.005, 1),
        (-0.005, -1),
        (0.0049, 0),
        (0.1 + 0.2, 30),
        (100, 10000),
        (2.675, 268),
    ],
)
def test_round_to_nearest_cent(value, expected):
    assert cents(value) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_amounts(value):
    with pytest.raises(ValueError):
        cents(value)
