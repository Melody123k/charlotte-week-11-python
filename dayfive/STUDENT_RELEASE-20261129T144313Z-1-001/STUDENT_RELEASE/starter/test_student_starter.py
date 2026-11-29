from pathlib import Path
from feature_pipeline import run_general, run_industrial
def test_general_uses_80_20_split(tmp_path):
    root = Path(__file__).resolve().parent.parent

    train, test, audit = run_general(
        root / "data/general_measurements_PUBLIC_DERIVED.csv",
        root / "data/site_metadata_SYNTHETIC.json",
        tmp_path,
    )

    total = len(train) + len(test)

    assert total > 0
    assert len(train) > len(test)
    assert abs(len(test) / total - 0.20) < 0.03


def test_general_processed_features_have_no_missing_values(tmp_path):
    root = Path(__file__).resolve().parent.parent

    train, test, audit = run_general(
        root / "data/general_measurements_PUBLIC_DERIVED.csv",
        root / "data/site_metadata_SYNTHETIC.json",
        tmp_path,
    )

    assert not train.isna().any().any()
    assert not test.isna().any().any()

def test_industrial_has_18_quality_records(tmp_path):
    root = Path(__file__).resolve().parent.parent

    matched, quality = run_industrial(
        root / "data/well_log_SYNTHETIC.las",
        root / "data/scada_SYNTHETIC.csv",
        tmp_path,
    )

    assert len(quality) == 18


def test_industrial_reports_unmatched_depth(tmp_path):
    root = Path(__file__).resolve().parent.parent

    matched, quality = run_industrial(
        root / "data/well_log_SYNTHETIC.las",
        root / "data/scada_SYNTHETIC.csv",
        tmp_path,
    )

    assert (~quality["las_match"]).sum() == 1
