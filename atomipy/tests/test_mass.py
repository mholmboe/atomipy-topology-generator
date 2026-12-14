"""Atomic mass table invariants (kept identical to the MATLAB atom toolbox)."""
import ast
import inspect

import pytest

import atomipy.mass as mass_module
from atomipy.mass import mass


MASSES = mass()


def test_no_duplicate_symbols_in_source():
    # A dict literal silently keeps only the last duplicate key, so check the
    # source of mass() rather than the resulting dict.
    tree = ast.parse(inspect.getsource(mass_module))
    tables = [n for n in ast.walk(tree)
              if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "masses" for t in n.targets)
              and isinstance(n.value, ast.Dict)]
    assert len(tables) == 1, "expected exactly one 'masses = {...}' literal in mass.py"
    keys = [k.value for k in tables[0].value.keys]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, f"duplicate symbols in mass table: {dupes}"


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
