"""write_atom_workflow: the MATLAB atom toolbox's GROMACS layout, plus the
short-contact warning and the CLAYFF O-H bond written into the mineral .itp."""
import contextlib
import copy
import io
import os
import re
import shutil
import subprocess

import pytest

import atomipy as ap
from atomipy.merge_top import short_contacts

PYR = os.path.join(os.path.dirname(ap.__file__), "structures", "minerals", "UC_conf",
                   "Pyrophyllite_Lee_Guggenheim_1981_GII_0.071.pdb")


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _typed(atoms, box, ff):
    res = _quiet(ap.minff if ff == "minff" else ap.clayff, atoms, box)
    return res[0] if isinstance(res, tuple) else (res or atoms)


@pytest.fixture(scope="module")
def system():
    """Two Mg-substituted pyrophyllite layers (molid 1, 2), each -2, plus 4 Na."""
    atoms, box = _quiet(ap.import_pdb, PYR)
    atoms, box, _ = _quiet(ap.replicate_system, atoms, box, [2, 2, 1])
    for a in [a for a in atoms if a["element"] == "Al"][::4][:2]:
        a.update(element="Mg", type="Mg")
    box = list(box[:3])
    lz = box[2]
    layer1 = [dict(a, molid=1, resname="MMT") for a in atoms]
    layer2 = [dict(a, molid=2, resname="MMT", z=a["z"] + lz + 10.0) for a in atoms]
    box[2] = 2 * (lz + 10.0)
    ions = [dict(molid=3 + k, resname="Na", element="Na", type="Na", charge=1.0,
                 x=2.0 + 4.0 * k, y=3.0, z=lz + 5.0) for k in range(4)]
    return layer1 + layer2, ions, box


def _write(tmp_path, system, ff="minff", **kw):
    mineral, ions, box = system
    typed = _typed(copy.deepcopy(mineral), box, ff)
    out = str(tmp_path / ff)
    res = _quiet(ap.write_atom_workflow, typed + copy.deepcopy(ions), box, out,
                 mineral_ff=ff, water_model="spce", **kw)
    return res


def test_layout_and_job_variables(tmp_path, system):
    r = _write(tmp_path, system)
    out = r["out_dir"]
    for f in ("job1.sh", "run_0_settings.sh", "run_1_em.sh", "run_2_nvt.sh",
              "run_3_npt.sh", "run_4_md.sh"):
        assert os.access(os.path.join(out, f), os.X_OK)
    assert os.path.basename(r["moldir"]) == "gmx_minff"
    for f in ("topol.top", "preem.gro", "index.ndx", "MMT_minff_1.itp", "MMT_minff_2.itp",
              "min.ff/forcefield.itp"):
        assert os.path.exists(os.path.join(r["moldir"], f))
    job = open(os.path.join(out, "job1.sh")).read()
    assert 'forcefield="MINFF_k500"' in job and 'watermodel="SPCE"' in job
    assert 'commgrps="MMT_1 MMT_2 Water_and_ions"' in job
    assert 'energygrps="MMT Ion"' in job                 # no water in this system
    assert re.search(r'^ions="\w+"', job, re.M)


def test_topology_has_no_defines_and_one_moleculetype_per_layer(tmp_path, system):
    r = _write(tmp_path, system)
    top = open(r["top"]).read()
    assert not re.search(r"^\s*#define", top, re.M)
    assert '#include "min.ff/forcefield.itp"' in top
    assert r["molecules"] == [["MMT_1", 1], ["MMT_2", 1], ["Na", 4]]
    for k in (1, 2):
        itp = open(os.path.join(r["moldir"], f"MMT_minff_{k}.itp")).read()
        assert re.search(rf"^MMT_{k}\s+1$", itp, re.M)          # name, nrexcl=1
        assert "#ifdef POSRES\n" in itp


def test_ions_take_min_ff_atom_names(tmp_path, system):
    r = _write(tmp_path, system)
    na = [l for l in open(r["gro"]).read().splitlines()[2:-1] if l[5:10].strip() == "Na"]
    assert len(na) == 4 and all(l[10:15].strip() == "Na+" for l in na)


def test_index_groups(tmp_path, system):
    r = _write(tmp_path, system)
    assert r["groups"] == ["System", "MMT_1", "MMT_2", "Ion", "Water_and_ions", "Na",
                           "MMT", "Ho"]
    n_layer = len(system[0]) // 2
    text = open(r["ndx"]).read()
    blocks = dict(re.findall(r"\[ (\S+) \]\n([^\[]*)", text))
    sizes = {k: len(v.split()) for k, v in blocks.items()}
    assert sizes["MMT_1"] == sizes["MMT_2"] == n_layer
    assert sizes["Na"] == 4 and sizes["MMT"] == 2 * n_layer


def test_clayff_oh_bond_written_in_itp(tmp_path, system):
    clay = _write(tmp_path, system, ff="clayff", angle_ka=None)
    itp = open(clay["itps"][0]).read()
    oh = [l for l in itp.splitlines() if re.search(r";\s*O\w*-H\b", l)]
    assert oh and all("0.10000" in l and "463700.0" in l for l in oh)
    assert 'forcefield="CLAYFF_EXT"' in open(os.path.join(clay["out_dir"], "job1.sh")).read()
    minff = _write(tmp_path, system)
    itp = open(minff["itps"][0]).read()
    assert "463700" not in itp                            # MINFF keeps min.ff's bondtypes


def test_rejects_organic(tmp_path, system):
    mineral, ions, box = system
    org = [dict(molid=99, resname="MOL", element="C", type="c3", x=1, y=1, z=1)]
    with pytest.raises(ValueError, match="mineral \\+ water"):
        _quiet(ap.write_atom_workflow, _typed(copy.deepcopy(mineral), box, "minff") + org,
               box, str(tmp_path / "x"))


def test_short_contacts():
    atoms = [dict(type="Sit", element="Si"), dict(type="Ob", element="O"),
             dict(type="Ob", element="O"), dict(type="H", element="H"),
             dict(type="Cc", element="C")]
    bonds = [[0, 1, 1.432], [0, 2, 1.61], [2, 3, 0.95], [4, 1, 1.28]]
    bad = short_contacts(atoms, bonds)
    assert [(i, j) for i, j, *_ in bad] == [(0, 1)]       # carbonate C-O 1.28 is fine


@pytest.mark.skipif(shutil.which("gmx") is None, reason="GROMACS not installed")
def test_grompp_accepts_the_export(tmp_path, system):
    r = _write(tmp_path, system)
    j = r["job"]
    mdp = tmp_path / "sp.mdp"
    mdp.write_text(f"define = -D{j['watermodel']} -D{j['forcefield']} -D{j['ions']} "
                   "-DFLEXIBLE -DPOSRES\nintegrator = steep\nnsteps = 0\n"
                   "cutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 0.45\nrvdw = 0.45\n"
                   "pbc = xyz\nperiodic-molecules = yes\n")
    p = subprocess.run(["gmx", "grompp", "-f", str(mdp), "-c", "preem.gro", "-r", "preem.gro",
                        "-p", "topol.top", "-n", "index.ndx", "-o", str(tmp_path / "t.tpr"),
                        "-po", str(tmp_path / "mdout.mdp"), "-maxwarn", "1"],
                       cwd=r["moldir"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "non-matching atom names" not in p.stderr
