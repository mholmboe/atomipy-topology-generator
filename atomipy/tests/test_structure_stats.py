"""get_structure_stats: the non-integer-charge warning matches the 6-decimal display."""
import contextlib
import io
import os

import pytest

import atomipy as ap

PYR = os.path.join(os.path.dirname(ap.__file__), "structures", "minerals", "UC_conf",
                   "Pyrophyllite_Lee_Guggenheim_1981_GII_0.071.pdb")


@pytest.fixture(scope="module")
def typed():
    with contextlib.redirect_stdout(io.StringIO()):
        atoms, box = ap.import_pdb(PYR)
        res = ap.minff(atoms, box)
    return (res[0] if isinstance(res, tuple) else (res or atoms)), box


def _log(typed, total, tmp_path):
    atoms, box = typed
    path = tmp_path / "stats.log"
    with contextlib.redirect_stdout(io.StringIO()):
        ap.get_structure_stats(atoms, box, total_charge=total, log_file=str(path))
    return path.read_text()


@pytest.mark.parametrize("total, prints, warns", [
    (-18.0, "-18.000000", False),
    (-18.0000003, "-18.000000", False),   # below half a 6th-decimal unit: prints as integer, no warning
    (-17.999993, "-17.999993", True),      # visibly non-integer: must warn (1e-5 used to stay quiet)
])
def test_warning_iff_printed_total_is_non_integer(typed, tmp_path, total, prints, warns):
    text = _log(typed, total, tmp_path)
    assert f"Total charge: {prints}" in text
    assert ("Non-integer total charge" in text) is warns


def test_warning_line_matches_atom_stats_atom(typed, tmp_path):
    # Same single line and layout as atom's stats_atom.m; nothing is "adjusted".
    lines = _log(typed, -17.999993, tmp_path).splitlines()
    i = lines.index("Total charge: -17.999993")
    assert lines[i + 1:i + 5] == ["Warning: Non-integer total charge, +0.000007 away from -18.", "", "",
                                  "Unique Atom Types and Their Coordination Environment"]
    text = "\n".join(lines)
    assert "Adjusting" not in text and "Final total charge" not in text


def test_layout_without_warning_is_unchanged(typed, tmp_path):
    lines = _log(typed, -18.0, tmp_path).splitlines()
    i = lines.index("Total charge: -18.000000")
    assert lines[i + 1:i + 4] == ["", "", "Unique Atom Types and Their Coordination Environment"]


def test_nearest_integer_rounds_halves_away_from_zero(typed, tmp_path):
    # MATLAB round(): 2.5 -> 3 and -2.5 -> -3 (Python's round would give 2 and -2)
    assert "-0.500000 away from 3." in _log(typed, 2.5, tmp_path)
    assert "+0.500000 away from -3." in _log(typed, -2.5, tmp_path)
