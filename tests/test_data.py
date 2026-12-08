from pathlib import Path
import os
import duckdb

ROOT = Path(__file__).resolve().parents[1]


def cohort():
    os.chdir(ROOT)
    import importlib.util
    spec = importlib.util.spec_from_file_location("analyze", ROOT / "src" / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    con = duckdb.connect()
    con.execute(mod.BUILD_SQL)
    return con.execute("SELECT * FROM cohort").df()


def test_sample_size():
    assert len(cohort()) > 1000


def test_one_row_per_school():
    df = cohort()
    assert df.id.is_unique


def test_values_in_valid_ranges():
    df = cohort()
    assert df.sat_entry.between(400, 1600).all()
    assert (df.earnings > 0).all()
    assert df.admit_rate.dropna().between(0, 1).all()
