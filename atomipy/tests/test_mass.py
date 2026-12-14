"""Atomic mass table invariants (kept identical to the MATLAB atom toolbox)."""
import pytest

from atomipy.mass import mass


MASSES = mass()


@pytest.mark.parametrize("element", sorted(MASSES))
def test_at_most_four_decimals(element):
    # Every writer prints masses with >= 4 decimals, so this keeps output exact
    # and catches a mis-typed entry instead of silently rounding it away.
    value = MASSES[element]
    assert round(value, 4) == value, f"{element} mass {value!r} has more than 4 decimals"


@pytest.mark.parametrize("element", sorted(MASSES))
def test_positive(element):
    assert MASSES[element] > 0


def test_water_aliases_match_elements():
    assert MASSES["Hw"] == MASSES["H"]
    assert MASSES["Ow"] == MASSES["O"]


def test_pyrophyllite_reference_total():
    # Pyrophyllite 6x4x3 (2880 atoms); same total as atom's stats_atom log.
    total = 288 * MASSES["Al"] + 576 * MASSES["Si"] + 1728 * MASSES["O"] + 288 * MASSES["H"]
    assert total == pytest.approx(51884.3520, abs=5e-5)
