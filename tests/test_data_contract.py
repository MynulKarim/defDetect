from pathlib import Path

from shirt_inspection.config import load_config
from shirt_inspection.database import InspectionDatabase
from shirt_inspection.geometry import assess_structural_quality


ROOT = Path(__file__).resolve().parents[1]


def test_sample_database_has_core_records() -> None:
    config = load_config(ROOT / "configs/default.yaml")
    db = InspectionDatabase(config["data"]["database_path"])
    assert len(db.images()) == 24
    assert len(db.surface_defects()) >= 1
    assert len(db.landmarks()) == 288
    assert set(db.qc_decisions()["decision"]) == {"Accept", "Rework", "Reject"}


def test_geometry_returns_one_result_per_garment() -> None:
    config = load_config(ROOT / "configs/default.yaml")
    db = InspectionDatabase(config["data"]["database_path"])
    results = assess_structural_quality(db.measurements())
    assert len(results) == 12
    assert any(result.severity in {"major", "critical"} for result in results)
