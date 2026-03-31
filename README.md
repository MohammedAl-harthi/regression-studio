<div align="center">

<img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyQt6-6.6%2B-41CD52?style=for-the-badge&logo=qt&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
<img src="https://img.shields.io/badge/XGBoost-3.0%2B-189FDD?style=for-the-badge"/>
<img src="https://img.shields.io/badge/LightGBM-4.0%2B-02AABB?style=for-the-badge"/>
<img src="https://img.shields.io/badge/CatBoost-1.2%2B-FFCC00?style=for-the-badge&logoColor=black"/>

# ⬡ Regression Studio

**A beautiful, dark-themed desktop ML tool for training regression models and making predictions — no code required.**

Load any dataset → pick an algorithm → tune hyperparameters → train → predict → visualize.

</div>

---

## Screenshot

![Regression Studio UI](screenshots/main-ui.png)

---

## Features

### Data Loading
| Format | Extension |
|--------|-----------|
| CSV | `.csv` |
| Text (auto-delimiter) | `.txt` |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |
| XML | `.xml` |

- Live 200-row table preview
- Auto-detect and encode categorical columns
- Drop rows with missing values toggle
- Configurable train/test split and random seed
- Optional `StandardScaler` feature normalization

### Algorithms

| Category | Algorithm | Key Hyperparameters |
|----------|-----------|---------------------|
| **Linear** | Linear Regression | Fit Intercept |
| **Linear** | Polynomial Regression | Degree |
| **Linear** | Ridge | Alpha (λ) |
| **Linear** | Lasso | Alpha (λ), Max Iterations |
| **Linear** | ElasticNet | Alpha, L1 Ratio |
| **Tree** | Decision Tree | Max Depth, Min Samples, Criterion |
| **Ensemble** | Random Forest | N Estimators, Max Depth, N Jobs |
| **Ensemble** | Gradient Boosting | N Estimators, Learning Rate, Subsample |
| **Ensemble** | XGBoost | N Estimators, LR, Depth, L1/L2 Reg |
| **Ensemble** | LightGBM | N Estimators, LR, Num Leaves |
| **Ensemble** | CatBoost | Iterations, Learning Rate, Depth |
| **Kernel** | SVR | Kernel, C, Epsilon, Gamma |

### Training
- Background thread training (UI never freezes)
- Live progress bar with status messages
- Automatic 5-fold cross-validation R² score
- Save trained model + scaler + encoders as `.pkl` via `joblib`

### Metrics Dashboard
| Metric | Description |
|--------|-------------|
| **R² Score** | Coefficient of determination on test set |
| **R² Train** | Training set fit (overfitting indicator) |
| **RMSE** | Root Mean Squared Error |
| **MAE** | Mean Absolute Error |
| **MAPE (%)** | Mean Absolute Percentage Error |
| **CV R² Mean** | Cross-validated R² (mean ± std) |

### Visualizations (6 charts, interactive)
1. **Actual vs Predicted** — scatter with perfect-fit reference line
2. **Residuals vs Predicted** — pattern detection
3. **Residual Distribution** — histogram with zero line
4. **Full Dataset Overlay** — actual vs predicted across all rows
5. **Feature Importance** — bar chart (coefficients / tree importances)
6. **R² Comparison** — train / test / CV side-by-side bars

### Prediction
- **Manual input** — type values for each feature, get instant single-row prediction
- **Batch prediction** — load a new CSV/Excel/JSON/XML file, predict all rows at once
- **Export results** — save predictions with original columns to `.csv` or `.xlsx`

---

## Installation

```bash
# Clone the repo
git clone https://github.com/MohammedAl-harthi/regression-studio.git
cd regression-studio

# Install dependencies
pip install -r requirements.txt
```

> **macOS note:** XGBoost and LightGBM require OpenMP. If you see a `libomp.dylib` error, run:
> ```bash
> brew install libomp
> ```

### Requirements

```
PyQt6>=6.6.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
catboost>=1.2.0
matplotlib>=3.7.0
openpyxl>=3.1.0
lxml>=4.9.0
joblib>=1.3.0
```

---

## Usage

```bash
python main.py
```

### Quick Start

1. **Load Data** — click `Load Dataset` on the Data tab, select your file
2. **Select Columns** — choose feature columns (multi-select) and target column
3. **Pick Algorithm** — click any algorithm in the left sidebar
4. **Tune Parameters** — adjust hyperparameters in the Train tab
5. **Train** — click `Train Model`, watch the progress bar
6. **Predict** — go to the Predict tab, enter values or load a new file
7. **Visualize** — charts auto-open in the Visualize tab after training

---

## Project Structure

```
regression-studio/
├── main.py            # Full application (single file)
├── requirements.txt   # Python dependencies
├── screenshots/
│   └── main-ui.png
└── README.md
```

---

## License

MIT License — free to use, modify, and distribute.
