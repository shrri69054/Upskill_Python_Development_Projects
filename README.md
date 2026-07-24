# Shrrivathsan S — Machine Learning Internship Projects

This repository contains four standalone machine learning projects built during a Python/ML upskilling internship. Each project corresponds to one week of the internship program and includes a Python implementation, along with notes on the expected dataset format and setup.

> **Note:** Dataset files are intentionally not included in this repository. Add your own data files under the paths described in each project's section below before running the scripts.

## Contents

1. [Week 1 — Agriculture Crop Production Prediction](#week-1--agriculture-crop-production-prediction)
2. [Week 2 — Turbofan Engine Remaining Useful Life (RUL) Prediction](#week-2--turbofan-engine-remaining-useful-life-rul-prediction)
3. [Week 3 — Smart City Traffic Forecasting](#week-3--smart-city-traffic-forecasting)
4. [Week 4 — Crop and Weed Detection using YOLOv8](#week-4--crop-and-weed-detection-using-yolov8)
5. [Repository Structure](#repository-structure)
6. [Global Requirements](#global-requirements)

---

## Week 1 — Agriculture Crop Production Prediction

**Folder:** `week01_crop_production/`
**Script:** `crop_production_prediction.py`

Predicts agricultural crop production using a Random Forest regressor trained on tabular crop data.

### How it works
- Loads a CSV file, drops duplicate and null rows.
- Label-encodes categorical columns: `Crop`, `Variety`, `State`, `Season`, and `Recommended Zone` (any of these present in the data).
- Splits the data 80/20 into train/test sets.
- Trains a `RandomForestRegressor` (300 trees) to predict the `Production` column.
- Reports **MAE** and **R² score** on the held-out test set.
- Saves the trained model, encoders, and column list to a `.joblib` file for later reuse.

### Dataset
Place the agricultural CSV at `datafile.csv` (or pass a custom path with `--data`). The file should include a `Production` column as the prediction target, plus the categorical columns listed above where applicable.

### Setup & Usage
```bash
pip install pandas scikit-learn joblib
python crop_production_prediction.py --data datafile.csv
```

**Optional arguments:**
| Argument | Default | Description |
|---|---|---|
| `--data` | `datafile.csv` | Path to the input CSV file |
| `--model` | `models/crop_production_rf.joblib` | Output path for the trained model |

---

## Week 2 — Turbofan Engine Remaining Useful Life (RUL) Prediction

**Folder:** `week02_turbofan_rul/`
**Script:** `rul_prediction.py`

Predicts the Remaining Useful Life (RUL) of turbofan engines using NASA's C-MAPSS dataset format, and classifies engines into health status categories.

### How it works
- Reads whitespace-separated C-MAPSS-style files (unit ID, cycle, 3 operational settings, 21 sensor readings).
- Computes RUL per row as `(max cycle for that unit − current cycle)`, capped at 125 cycles.
- Drops low-variance/constant sensors (`s1, s5, s10, s16, s18, s19`).
- Engineers rolling mean/std features (window size 10) per unit for each remaining sensor.
- Scales features with `MinMaxScaler`.
- Trains and compares three models: **Linear Regression**, **Random Forest**, and **Gradient Boosting**.
- If test data and true RUL labels are supplied, evaluates each model's RMSE on the last cycle of each test unit.
- Classifies predicted RUL into health status bands:
  - `RUL ≥ 90` → **Healthy**
  - `50 ≤ RUL < 90` → **Monitor**
  - `20 ≤ RUL < 50` → **Warning**
  - `RUL < 20` → **Critical**

### Dataset
Supports NASA C-MAPSS FD001–FD004 style whitespace-separated files (`train_FD00X.txt`, `test_FD00X.txt`, `RUL_FD00X.txt`).

### Setup & Usage
```bash
pip install pandas numpy scikit-learn
python rul_prediction.py --train train_FD001.txt --test test_FD001.txt --rul RUL_FD001.txt
```

**Optional arguments:**
| Argument | Default | Description |
|---|---|---|
| `--train` | *(required)* | Path to training data file |
| `--test` | — | Path to test data file (optional, needed for evaluation) |
| `--rul` | — | Path to true RUL labels file (optional, needed for evaluation) |
| `--cap` | `125` | Maximum RUL value used to cap targets during training |

---

## Week 3 — Smart City Traffic Forecasting

**Folder:** `week03_traffic_forecasting/`
**Script:** `traffic_forecasting.py`

Forecasts vehicle traffic volume at road junctions using a Gradient Boosting regressor with rich time-based feature engineering.

### How it works
- Parses the datetime column (`DateTime` or `Datetime`) and derives calendar features: hour, day, month, year, day-of-week, day-of-year, week-of-year, and quarter.
- Adds contextual flags: `is_weekend`, `is_peak_hour` (7–9 AM, 5–7 PM), and `is_night` (10 PM–6 AM).
- Encodes cyclical time features using sine/cosine transforms for hour, day-of-week, and month, so the model understands that, e.g., hour 23 is close to hour 0.
- One-hot encodes the `Junction` column.
- Trains a `GradientBoostingRegressor` (300 estimators, depth 5, learning rate 0.05, 80% subsampling).
- Validates performance with 5-fold cross-validation, reporting mean ± standard deviation of MAE.

### Dataset
Expected columns include `DateTime`, `Junction`, and a numeric target column such as `Vehicles`.

### Setup & Usage
```bash
pip install pandas numpy scikit-learn
python traffic_forecasting.py --data train.csv --target Vehicles
```

**Optional arguments:**
| Argument | Default | Description |
|---|---|---|
| `--data` | *(required)* | Path to the training CSV file |
| `--target` | `Vehicles` | Name of the column to predict |

---

## Week 4 — Crop and Weed Detection using YOLOv8

**Folder:** `week04_crop_weed_detection/`
**Script:** `crop_weed_pipeline.py`

An end-to-end object detection pipeline that preprocesses field images, augments the dataset, splits it into train/val/test sets, and trains a YOLOv8 model to distinguish crops from weeds.

### How it works
The pipeline runs in four stages:

1. **Preprocessing** — Resizes all supported images (`.jpg`, `.jpeg`, `.png`, `.bmp`) to a uniform 512×512 size using OpenCV.
2. **Augmentation** — Applies Albumentations transforms (horizontal flip, brightness/contrast jitter, rotation up to 15°, Gaussian noise, CLAHE) to each image, generating 2 augmented copies by default, with bounding boxes adjusted to match (YOLO format).
3. **Dataset splitting** — Shuffles and splits augmented images/labels into train/val/test sets (default ratio 80/10/10) and auto-generates a `dataset.yaml` file describing the split and class names.
4. **Training & evaluation** — Fine-tunes a YOLOv8 nano model (`yolov8n.pt`) for 50 epochs (image size 512, batch 16, early stopping patience 15), then evaluates it, reporting **mAP@50**, **mAP@50-95**, **Precision**, and **Recall**.

The script also exposes standalone helpers for running inference (`run_inference`) with a configurable confidence threshold.

### Dataset
Images plus YOLO-format `.txt` label files, where class `0 = crop` and `1 = weed`. Place clean images in `data/clean_images` and corresponding label files in `data/labels_clean` (or override with `--clean-images` / `--labels`).

### Setup & Usage
```bash
pip install ultralytics opencv-python albumentations
python crop_weed_pipeline.py
```

To only run preprocessing, augmentation, and dataset splitting (skip training):
```bash
python crop_weed_pipeline.py --skip-training
```

**Optional arguments:**
| Argument | Default | Description |
|---|---|---|
| `--clean-images` | `data/clean_images` | Directory of raw input images |
| `--labels` | `data/labels_clean` | Directory of YOLO-format label files |
| `--workdir` | `data` | Working directory for intermediate outputs |
| `--weights` | `runs/train/crop_weed/weights/best.pt` | Path to trained weights for evaluation |
| `--skip-training` | `False` | If set, only preprocesses/augments/splits the data |

---

## Repository Structure

```
shrrivathsan_ml_projects/
├── README.md
├── requirements.txt
├── week01_crop_production/
│   ├── README.md
│   └── crop_production_prediction.py
├── week02_turbofan_rul/
│   ├── README.md
│   └── rul_prediction.py
├── week03_traffic_forecasting/
│   ├── README.md
│   └── traffic_forecasting.py
└── week04_crop_weed_detection/
    ├── README.md
    └── crop_weed_pipeline.py
```

## Global Requirements

All dependencies used across the four projects are listed in `requirements.txt`:

```
pandas
numpy
scikit-learn
joblib
opencv-python
albumentations
ultralytics
```

Install everything at once with:
```bash
pip install -r requirements.txt
```

Or install only what's needed per project — see the **Setup & Usage** section for each week above.
