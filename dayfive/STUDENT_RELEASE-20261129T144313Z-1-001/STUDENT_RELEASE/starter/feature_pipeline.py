
"""Week 11 Class 5 — General and Industrial Data Preparation Pipeline."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import lasio

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------
# GENERAL DATA PREPARATION
# ---------------------------------------------------------

GENERAL_COLUMNS = [
    "sample_id",
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "lab_site",
    "instrument",
]


def _make_encoder():
    """Create an encoder compatible with different sklearn versions."""
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )


def run_general(input_csv: Path, metadata_json: Path, out_dir: Path):
    """Validate, engineer, split and preprocess the general dataset."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and validate the source data
    df = pd.read_csv(input_csv)

    missing_columns = [
        col for col in GENERAL_COLUMNS if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"General dataset is missing columns: {missing_columns}"
        )

    df = df[GENERAL_COLUMNS].copy()
    df["source_row"] = np.arange(1, len(df) + 1)

    # 2. Convert measurement columns to numeric
    numeric_columns = [
        "mean_radius",
        "mean_texture",
        "mean_perimeter",
        "mean_area",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Create record-level quality flags
    audit = df[
        ["sample_id", "source_row", "lab_site", "instrument"]
    ].copy()

    audit["missing_mean_area"] = df["mean_area"].isna()
    audit["nonpositive_mean_area"] = (
        df["mean_area"].notna() & (df["mean_area"] <= 0)
    )

    audit["excluded"] = (
        audit["missing_mean_area"]
        | audit["nonpositive_mean_area"]
    )

    audit["exclusion_reason"] = np.select(
        [
            audit["missing_mean_area"],
            audit["nonpositive_mean_area"],
        ],
        [
            "Missing mean_area",
            "Nonpositive mean_area",
        ],
        default="Accepted",
    )

    for col in numeric_columns:
        audit[f"{col}_missing"] = df[col].isna()

    # IQR outlier flags: flag unusual values; do not automatically delete.
    for col in numeric_columns:
        values = df[col].dropna()

        if len(values) > 0:
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            audit[f"{col}_iqr_outlier"] = (
                df[col].notna()
                & ((df[col] < lower) | (df[col] > upper))
            )
        else:
            audit[f"{col}_iqr_outlier"] = False

    # 4. Exclude records with missing or nonpositive mean_area
    clean = df.loc[~audit["excluded"]].copy()

    # 5. Read and merge site metadata
    with open(metadata_json, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    sites = pd.DataFrame(metadata["sites"])

    if not {"lab_site", "region"}.issubset(sites.columns):
        raise ValueError(
            "Metadata JSON must contain lab_site and region."
        )

    clean = clean.merge(
        sites[["lab_site", "region"]],
        on="lab_site",
        how="left",
        indicator=True,
    )

    clean["metadata_missing"] = clean["_merge"] != "both"
    clean["region"] = clean["region"].fillna("UNKNOWN")
    clean.drop(columns=["_merge"], inplace=True)

    # Add metadata matching information to the record-level audit.
    metadata_map = sites.set_index("lab_site")["region"]
    audit["metadata_missing"] = (
        ~audit["lab_site"].isin(metadata_map.index)
    )

    # 6. Engineer the required features
    clean["area_per_radius_sq"] = np.where(
        clean["mean_radius"].notna()
        & (clean["mean_radius"] != 0),
        clean["mean_area"] / (clean["mean_radius"] ** 2),
        np.nan,
    )

    clean["texture_perimeter_ratio"] = np.where(
        clean["mean_perimeter"].notna()
        & (clean["mean_perimeter"] != 0),
        clean["mean_texture"] / clean["mean_perimeter"],
        np.nan,
    )

    # 7. Prepare features for preprocessing
    numeric_features = [
        "mean_radius",
        "mean_texture",
        "mean_perimeter",
        "mean_area",
        "area_per_radius_sq",
        "texture_perimeter_ratio",
    ]

    categorical_features = [
        "lab_site",
        "instrument",
        "region",
    ]

    feature_data = clean[
        numeric_features + categorical_features
    ].copy()

    # 8. Reproducible 80/20 train-test split
    train_data, test_data = train_test_split(
        feature_data,
        test_size=0.20,
        random_state=42,
    )

    # 9. Fit preprocessing on TRAIN data only
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", _make_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    train_array = preprocessor.fit_transform(train_data)
    test_array = preprocessor.transform(test_data)

    # Handle sparse output if a sklearn version returns it.
    if hasattr(train_array, "toarray"):
        train_array = train_array.toarray()

    if hasattr(test_array, "toarray"):
        test_array = test_array.toarray()

    feature_names = preprocessor.get_feature_names_out().tolist()

    train_output = pd.DataFrame(
        train_array,
        columns=feature_names,
        index=train_data.index,
    )

    test_output = pd.DataFrame(
        test_array,
        columns=feature_names,
        index=test_data.index,
    )

    # Retain sample IDs for traceability.
    train_output.insert(
        0, "sample_id", clean.loc[train_data.index, "sample_id"].values
    )
    test_output.insert(
        0, "sample_id", clean.loc[test_data.index, "sample_id"].values
    )

    # 10. Automated quality checks
    assert list(train_output.columns) == list(test_output.columns)
    assert not train_output.isna().any().any()
    assert not test_output.isna().any().any()
    assert (clean["mean_area"] > 0).all()

    # 11. Save the required general outputs
    train_output.to_csv(
        out_dir / "general_train_features.csv",
        index=False,
    )

    test_output.to_csv(
        out_dir / "general_test_features.csv",
        index=False,
    )

    audit.to_csv(
        out_dir / "general_quality_report.csv",
        index=False,
    )

    schema = {
        "source_columns": GENERAL_COLUMNS,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "processed_feature_columns": feature_names,
        "train_rows": len(train_output),
        "test_rows": len(test_output),
        "split": "80/20",
        "random_state": 42,
        "imputation": {
            "numeric": "Median fitted on training data only",
            "categorical": "Most frequent fitted on training data only",
        },
        "scaling": "StandardScaler fitted on training data only",
        "encoding": "OneHotEncoder fitted on training data only",
        "invalid_mean_area_rule": (
            "Rows with missing or nonpositive mean_area are excluded."
        ),
        "outlier_rule": (
            "IQR outliers are flagged for review, not automatically deleted."
        ),
        "metadata_rule": (
            "Unmatched lab_site values receive region UNKNOWN."
        ),
        "limitations": (
            "This is a data preparation exercise, not a clinical "
            "prediction or diagnosis system."
        ),
    }

    with open(
        out_dir / "general_feature_schema.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(schema, file, indent=4)

    print("General pipeline completed.")
    print(f"Accepted records: {len(clean)}")
    print(f"Training records: {len(train_output)}")
    print(f"Testing records: {len(test_output)}")

    return train_output, test_output, audit


# ---------------------------------------------------------
# INDUSTRIAL DATA APPLICATION
# ---------------------------------------------------------

def run_industrial(las_path: Path, scada_csv: Path, out_dir: Path):
    """Read LAS and SCADA data, join depths and engineer features."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read the LAS well-log file
    las = lasio.read(str(las_path))
    las_df = las.df().reset_index()

    # Normalize column names to simplify curve identification.
    las_df.columns = [
        str(col).strip().upper() for col in las_df.columns
    ]

    depth_candidates = [
        col for col in las_df.columns
        if col in ("DEPT", "DEPTH")
    ]

    temp_candidates = [
        col for col in las_df.columns
        if col.startswith("TEMP")
    ]

    if not depth_candidates:
        raise ValueError("LAS file does not contain a DEPT/DEPTH curve.")

    if not temp_candidates:
        raise ValueError("LAS file does not contain a TEMP curve.")

    las_depth_col = depth_candidates[0]
    las_temp_col = temp_candidates[0]

    las_data = las_df[
        [las_depth_col, las_temp_col]
    ].copy()

    las_data.rename(
        columns={
            las_depth_col: "depth_m",
            las_temp_col: "las_temperature_c",
        },
        inplace=True,
    )

    las_data["depth_m"] = pd.to_numeric(
        las_data["depth_m"], errors="coerce"
    )
    las_data["las_temperature_c"] = pd.to_numeric(
        las_data["las_temperature_c"], errors="coerce"
    )

    las_data.dropna(subset=["depth_m"], inplace=True)

    # 2. Read SCADA data and validate its columns
    scada = pd.read_csv(scada_csv)

    required_scada = [
        "timestamp",
        "well_id",
        "depth_m",
        "pressure_psi",
        "temperature_f",
        "flow_bpd",
    ]

    missing = [
        col for col in required_scada if col not in scada.columns
    ]

    if missing:
        raise ValueError(
            f"SCADA dataset is missing columns: {missing}"
        )

    scada = scada[required_scada].copy()

    scada["timestamp"] = pd.to_datetime(
        scada["timestamp"], errors="coerce"
    )

    for col in [
        "depth_m",
        "pressure_psi",
        "temperature_f",
        "flow_bpd",
    ]:
        scada[col] = pd.to_numeric(scada[col], errors="coerce")

    # 3. Match SCADA depth to LAS depth.
    # Rounding to three decimal places handles small floating-point
    # representation differences without using an approximate join.
    scada["depth_key"] = scada["depth_m"].round(3)
    las_data["depth_key"] = las_data["depth_m"].round(3)

    las_for_join = las_data[
        ["depth_key", "las_temperature_c"]
    ].drop_duplicates(subset=["depth_key"])

    industrial = scada.merge(
        las_for_join,
        on="depth_key",
        how="left",
        indicator=True,
    )

    industrial["las_match"] = industrial["_merge"] == "both"
    industrial.drop(columns=["_merge"], inplace=True)

    # 4. Convert pressure and temperature units
    industrial["pressure_kpa"] = (
        industrial["pressure_psi"] * 6.894757
    )

    industrial["temperature_c"] = (
        industrial["temperature_f"] - 32
    ) * 5 / 9

    # 5. Engineer industrial features
    industrial["temperature_difference_c"] = (
        industrial["temperature_c"]
        - industrial["las_temperature_c"]
    )

    industrial.sort_values(
        ["well_id", "timestamp"],
        inplace=True,
    )

    industrial["rolling_pressure_variance"] = (
        industrial.groupby("well_id")["pressure_kpa"]
        .transform(
            lambda values: values.rolling(
                window=3,
                min_periods=2,
            ).var()
        )
    )

    # This is a cumulative sampled-flow indicator, not physical
    # cumulative production volume.
    industrial["cumulative_sampled_flow"] = (
        industrial.groupby("well_id")["flow_bpd"].cumsum()
    )

    # 6. Create an industrial record-level quality report
    quality = industrial[
        [
            "timestamp",
            "well_id",
            "depth_m",
            "las_match",
        ]
    ].copy()

    quality["quality_status"] = np.where(
        quality["las_match"],
        "Matched LAS depth",
        "Unmatched LAS depth - quarantined",
    )

    quality["missing_pressure"] = industrial["pressure_psi"].isna()
    quality["missing_temperature"] = (
        industrial["temperature_f"].isna()
    )
    quality["missing_flow"] = industrial["flow_bpd"].isna()

    # 7. Separate matched records from unmatched-depth records
    matched = industrial.loc[industrial["las_match"]].copy()

    # Automated checks
    assert len(industrial) == len(scada)
    assert industrial["pressure_kpa"].notna().sum() == (
        industrial["pressure_psi"].notna().sum()
    )

    # 8. Save the required industrial outputs
    output_columns = [
        "timestamp",
        "well_id",
        "depth_m",
        "pressure_psi",
        "pressure_kpa",
        "temperature_f",
        "temperature_c",
        "las_temperature_c",
        "temperature_difference_c",
        "flow_bpd",
        "rolling_pressure_variance",
        "cumulative_sampled_flow",
    ]

    matched[output_columns].to_csv(
        out_dir / "industrial_features.csv",
        index=False,
    )

    quality.to_csv(
        out_dir / "industrial_quality_report.csv",
        index=False,
    )

    print("Industrial pipeline completed.")
    print(f"SCADA records: {len(scada)}")
    print(f"Matched depth records: {len(matched)}")
    print(
        "Unmatched depth records: "
        f"{int((~industrial['las_match']).sum())}"
    )

    print(
        "Note: cumulative_sampled_flow is an indicator, "
        "not physical barrels produced."
    )

    return matched, quality


# ---------------------------------------------------------
# RUN BOTH PIPELINES
# ---------------------------------------------------------

if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent

    data_dir = root / "data"
    output_dir = root / "outputs"

    run_general(
        data_dir / "general_measurements_PUBLIC_DERIVED.csv",
        data_dir / "site_metadata_SYNTHETIC.json",
        output_dir,
    )

    run_industrial(
        data_dir / "well_log_SYNTHETIC.las",
        data_dir / "scada_SYNTHETIC.csv",
        output_dir,
    )
