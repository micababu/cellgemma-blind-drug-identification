import numpy as np
import pytest
from src.metadata_prep import select_dose, NAMES, freeze, chemistry
from src.measured import make_key, align


def test_select_predefined_dose():
    levels = {x:{c:{"plates":[f"plate{i}"]} for i,c in enumerate([0.05,0.5,5],1)} for x in NAMES}
    levels["Trametinib"][0.5]["plates"].append("plate11")
    assert select_dose(levels)[:2]==(0.5,"plate2")
    del levels["Binimetinib"][5]
    assert select_dose(levels)[:2]==(0.05,"plate1")
    levels["Trametinib"][0.05]["plates"]=["plate10"]
    assert select_dose(levels)[:2]==(0.5,"plate2")
    del levels["Trametinib"][0.5]
    with pytest.raises(ValueError):
        select_dose(levels)


def test_wrong_molecular_form(monkeypatch):
    monkeypatch.setattr("src.metadata_prep.pubchem",lambda *a:{"CID":25183872,"SMILES":"CC",
        "InChIKey":"MXAYKZJJDUDWDS-LBPRGKRZSA-N"})
    with pytest.raises(ValueError,match="Molecular mismatch"):
        chemistry(dict(drug="Ixazomib",pubchem_cid=25183872,canonical_smiles="CC"),[])


def test_one_to_one():
    key=make_key(NAMES)
    assert len(key)==len(set(key.values()))==12 and list(key.values())!=NAMES
    assert key==make_key(NAMES)
    with pytest.raises(ValueError):
        make_key(NAMES[::-1])


def test_symbol_alignment():
    rows=[("x","g",3),("x","z",1),("x","Z",2),("x","k",4),
          ("y","z",5),("y","G",6),("y","Q",8)]
    genes,arr,_=align(["Q","G","Z","K"],rows,["y","x"])
    assert genes.tolist()==["G"]
    np.testing.assert_array_equal(arr,[[6],[3]])
    with pytest.raises(ValueError,match="Nonfinite"):
        align(["G"],[("x","g",np.inf),("y","G",4)],["x","y"])
    with pytest.raises(ValueError,match="Missing measured"):
        align(["G"],[("x","g",2)],["x","y"])


def test_no_overwrite(tmp_path):
    p=tmp_path/"test"
    freeze(p,b"x")
    freeze(p,b"x")
    with pytest.raises(ValueError):
        freeze(p,b"y")
    assert p.read_bytes()==b"x"
