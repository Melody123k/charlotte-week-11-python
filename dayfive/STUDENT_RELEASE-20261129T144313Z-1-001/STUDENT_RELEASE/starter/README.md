# Week 11 Class 5 — Independent Capstone

## Project Overview

This project implements a reproducible data preparation and quality pipeline for general measurement data and industrial oil and gas sensor data.

The project is divided into two parts:

- **Part A – General Data Preparation:** Data validation, quality checks, feature engineering, train-test splitting and preprocessing.
- **Part B – Industrial Data Application:** LAS well-log and SCADA data integration, unit conversion, feature engineering and quality reporting.

## Data Sources and Limitations

The project uses the following datasets:

- `general_measurements_PUBLIC_DERIVED.csv` – Public-derived general measurement dataset.
- `site_metadata_SYNTHETIC.json` – Synthetic laboratory site metadata.
- `scada_SYNTHETIC.csv` – Synthetic industrial SCADA measurements.
- `well_log_SYNTHETIC.las` – Synthetic well-log data.

See `../data/DATASET_CARD.md` for additional dataset information.

The industrial dataset is synthetic and is used for demonstration and learning purposes.

## General Data Preparation

The general pipeline performs the following tasks:

1. Validates the required columns and converts measurement fields to numeric values.
2. Flags missing and nonpositive `mean_area` values and excludes those records.
3. Identifies potential outliers using the IQR method without automatically deleting them.
4. Merges laboratory site metadata and flags unmatched sites.
5. Engineers:
   - `area_per_radius_sq`
   - `texture_perimeter_ratio`
6. Splits the data into 80% training and 20% testing using `random_state=42`.
7. Applies imputation, scaling and categorical encoding using preprocessing fitted on training data only.

## Industrial Data Application

The industrial pipeline:

1. Reads LAS data using `lasio`.
2. Reads and validates SCADA measurements using pandas.
3. Matches SCADA depth measurements with LAS depth readings.
4. Reports unmatched depth records.
5. Converts pressure from psi to kPa.
6. Converts temperature from Fahrenheit to Celsius.
7. Engineers:
   - Temperature difference from LAS temperature.
   - Three-record rolling pressure variance.
   - Cumulative sampled flow indicator.

**Important limitation:** Cumulative sampled flow is an indicator, not actual cumulative physical production in barrels. Physical volume calculation requires time integration.

## Generated Outputs

The pipeline generates six files in the `outputs` folder:

| Output | Description |
|---|---|
| `general_train_features.csv` | Processed training features |
| `general_test_features.csv` | Processed testing features |
| `general_quality_report.csv` | General data quality audit |
| `general_feature_schema.json` | Feature and preprocessing schema |
| `industrial_features.csv` | Engineered industrial features |
| `industrial_quality_report.csv` | Industrial data quality report |

## Requirements

Python 3.10 or later is recommended.

Install dependencies from the starter directory:

```bash
python -m pip install -r requirements.txt
```

## How to Run the Project

Open a terminal in the `starter` directory and run:

```bash
python feature_pipeline.py
```

To run automated tests:

```bash
python -m pytest -q
```

The tests check output generation, the train-test split, processed feature completeness and industrial depth matching.

## Validation and Quality Checks

The pipeline includes automated assertions to verify:

- Training and testing features have matching columns.
- Processed features contain no missing values.
- Nonpositive `mean_area` records are excluded.
- Industrial SCADA records are preserved during depth matching.
- Pressure conversion produces valid values.

## Limitations

- The industrial data is synthetic and does not represent live field operations.
- IQR outliers are flagged for investigation rather than automatically removed.
- Unmatched LAS depths are reported and excluded from the matched industrial feature output.
- The general dataset is used for data preparation only, not clinical prediction or diagnosis.
- Cumulative sampled flow is not a physical production-volume calculation.


