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
