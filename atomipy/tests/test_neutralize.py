"""net_charge / neutralizing_ions: counter-ion counts before and after force-field charges."""
import contextlib
import copy
import io
import os
import tempfile

import pytest

import atomipy as ap

PYR = os.path.join(os.path.dirname(ap.__file__), "structures", "minerals", "UC_conf",
                   "Pyrophyllite_Lee_Guggenheim_1981_GII_0.071.pdb")


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


@pytest.fixture(scope="module")
def clay():
    """Pyrophyllite 4x2x1 with 4 octahedral Mg-for-Al substitutions: layer charge -4."""
    atoms, box = _quiet(ap.import_pdb, PYR)
    atoms, box, _ = _quiet(ap.replicate_system, atoms, box, [4, 2, 1])
    for a in [a for a in atoms if a["element"] == "Al"][::4][:4]:
        a.update(element="Mg", type="Mg")
    return atoms, box


def test_mineral_formal_charge(clay):
    atoms, _ = clay
    q, d = ap.net_charge(atoms, return_details=True)
    assert q == pytest.approx(-4.0)
    assert d["by_source"]["formal"] == pytest.approx(-4.0)


def test_mineral_matches_minff_charges(clay):
    atoms, box = copy.deepcopy(clay[0]), clay[1]
    res = _quiet(ap.minff, atoms, box)
    atoms = res[0] if isinstance(res, tuple) else (res or atoms)
    q, d = ap.net_charge(atoms, return_details=True)
    assert q == pytest.approx(-4.0, abs=1e-3)
    assert d["by_source"]["assigned"] == pytest.approx(q)   # uses MINFF's own charges


@pytest.mark.parametrize("kw", [{}, {"phosphate5": True}, {"periodic": True}])
def test_nucleic_matches_ol24_topology(kw):
    atoms, box = _quiet(ap.build_nucleic, "ACGTAC", kind="dna", double_stranded=True, **kw)
    ref = _quiet(ap.write_nucleic_gmx, atoms, box, os.path.join(tempfile.mkdtemp(), "na"),
                 verbose=False)["charge"]
    assert ap.net_charge(atoms) == pytest.approx(ref)


def test_water_and_ions():
    water = [dict(molid=1, resname="SOL", element=e, type=t)
             for e, t in (("O", "OW"), ("H", "HW1"), ("H", "HW2"))]
    ions = [dict(molid=2, resname="Na", element="Na", type="Na"),
            dict(molid=3, resname="Ca", element="Ca", type="Ca"),
            dict(molid=4, resname="Cl", element="Cl", type="Cl")]
    assert ap.net_charge(water) == 0.0
    assert ap.net_charge(water + ions) == pytest.approx(2.0)


def test_uncharged_organic_is_neutral_with_warning():
    ethanol = [dict(molid=1, resname="ETH", element=e, type=e) for e in "CCHHHHHHO"]
    q, d = ap.net_charge(ethanol, return_details=True)
    assert q == 0.0
    assert any("ETH" in w for w in d["warnings"])


def test_zero_charges_from_pdb_are_not_trusted(clay):
    # import_pdb gives every atom charge 0.0; that must not hide the layer charge
    atoms = [dict(a, charge=0.0) for a in clay[0]]
    assert ap.net_charge(atoms) == pytest.approx(-4.0)


def test_neutralizing_counts(clay):
    atoms, _ = clay
    assert ap.neutralizing_ions(atoms, "Na", verbose=False) == (4, pytest.approx(-4.0))
    assert ap.neutralizing_ions(atoms, "Ca", verbose=False)[0] == 2
    neutral = [dict(a, element="Al", type="Al") if a["element"] == "Mg" else a for a in atoms]
    assert ap.neutralizing_ions(neutral, "Na", verbose=False)[0] == 0


def test_neutralizing_errors(clay):
    atoms, _ = clay
    with pytest.raises(ValueError, match="cation"):
        ap.neutralizing_ions(atoms, "Cl", verbose=False)
    odd = copy.deepcopy(atoms)
    next(a for a in odd if a["element"] == "Al").update(element="Mg", type="Mg")   # -5
    with pytest.raises(ValueError, match="whole multiple"):
        ap.neutralizing_ions(odd, "Ca", verbose=False)
    with pytest.raises(ValueError, match="not a recognised"):
        ap.ion_charge("Xx")


def test_ions_added_by_ionize_close_the_charge(clay):
    atoms, box = clay
    n, _ = ap.neutralizing_ions(atoms, "Na", verbose=False)
    ions = _quiet(ap.ionize, "Na", resname="Na", limits=list(box[:3]), num_ions=n, Box=box,
                  min_distance=2.0)
    assert len(ions) == n
    assert ap.net_charge(atoms + ions) == pytest.approx(0.0)
