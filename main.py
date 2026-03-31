import sys
import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QComboBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QSplitter, QScrollArea,
    QFrame, QGroupBox, QGridLayout, QLineEdit, QTextEdit,
    QProgressBar, QCheckBox, QSpinBox, QDoubleSpinBox,
    QListWidget, QListWidgetItem, QMessageBox, QSizePolicy,
    QHeaderView, QAbstractItemView, QSlider, QToolButton,
    QStackedWidget, QDialog, QDialogButtonBox, QRadioButton,
    QButtonGroup
)
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QPropertyAnimation,
    QEasingCurve, QRect, QSize, QPoint
)
from PyQt6.QtGui import (
    QFont, QColor, QPalette, QPixmap, QIcon, QPainter,
    QLinearGradient, QBrush, QPen, QFontDatabase, QCursor,
    QGuiApplication
)

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet
)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
import joblib

try:
    import xgboost as xgb
    # Trigger actual library load
    _ = xgb.XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    _ = lgb.LGBMRegressor
    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

# ── Color Palette ──────────────────────────────────────────────────────────────
COLORS = {
    "bg_dark":      "#0D1117",
    "bg_medium":    "#161B22",
    "bg_light":     "#21262D",
    "bg_card":      "#1C2128",
    "border":       "#30363D",
    "border_light": "#3D444D",
    "accent":       "#7C3AED",
    "accent_light": "#9F67FF",
    "accent_dark":  "#5B21B6",
    "accent2":      "#06B6D4",
    "accent2_dark": "#0891B2",
    "success":      "#10B981",
    "warning":      "#F59E0B",
    "error":        "#EF4444",
    "text_primary": "#E6EDF3",
    "text_secondary": "#8B949E",
    "text_muted":   "#484F58",
    "highlight":    "#2D1B69",
    "hover":        "#2D333B",
}

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {COLORS['bg_dark']};
    color: {COLORS['text_primary']};
    font-family: 'Segoe UI', 'SF Pro Display', 'Inter', sans-serif;
    font-size: 13px;
}}

QTabWidget::pane {{
    border: 1px solid {COLORS['border']};
    background-color: {COLORS['bg_medium']};
    border-radius: 8px;
}}

QTabBar::tab {{
    background-color: {COLORS['bg_light']};
    color: {COLORS['text_secondary']};
    padding: 10px 22px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
    font-size: 13px;
    margin-right: 2px;
}}

QTabBar::tab:selected {{
    background-color: {COLORS['bg_medium']};
    color: {COLORS['accent_light']};
    border-bottom: 2px solid {COLORS['accent']};
}}

QTabBar::tab:hover:!selected {{
    background-color: {COLORS['hover']};
    color: {COLORS['text_primary']};
}}

QPushButton {{
    background-color: {COLORS['accent']};
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
    font-size: 13px;
}}

QPushButton:hover {{
    background-color: {COLORS['accent_light']};
}}

QPushButton:pressed {{
    background-color: {COLORS['accent_dark']};
}}

QPushButton:disabled {{
    background-color: {COLORS['bg_light']};
    color: {COLORS['text_muted']};
}}

QPushButton#secondary {{
    background-color: {COLORS['bg_light']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
}}

QPushButton#secondary:hover {{
    background-color: {COLORS['hover']};
    border-color: {COLORS['border_light']};
}}

QPushButton#success {{
    background-color: {COLORS['success']};
}}
QPushButton#success:hover {{
    background-color: #34D399;
}}

QPushButton#danger {{
    background-color: {COLORS['error']};
}}

QComboBox {{
    background-color: {COLORS['bg_light']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 13px;
    min-height: 20px;
}}

QComboBox:hover {{
    border-color: {COLORS['accent']};
}}

QComboBox::drop-down {{
    border: none;
    width: 30px;
}}

QComboBox::down-arrow {{
    image: none;
    width: 12px;
    height: 12px;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid {COLORS['text_secondary']};
    margin-right: 8px;
}}

QComboBox QAbstractItemView {{
    background-color: {COLORS['bg_card']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 4px;
    selection-background-color: {COLORS['accent']};
}}

QLineEdit, QTextEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {COLORS['bg_light']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
}}

QLineEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {COLORS['accent']};
    background-color: {COLORS['bg_card']};
}}

QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background-color: {COLORS['bg_light']};
    border: none;
    width: 20px;
}}

QTableWidget {{
    background-color: {COLORS['bg_medium']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    gridline-color: {COLORS['border']};
    selection-background-color: {COLORS['highlight']};
    font-size: 12px;
}}

QTableWidget::item {{
    padding: 6px 10px;
    border: none;
}}

QTableWidget::item:selected {{
    background-color: {COLORS['highlight']};
    color: {COLORS['accent_light']};
}}

QHeaderView::section {{
    background-color: {COLORS['bg_light']};
    color: {COLORS['text_secondary']};
    border: none;
    border-bottom: 1px solid {COLORS['border']};
    padding: 8px 10px;
    font-weight: 600;
    font-size: 12px;
}}

QListWidget {{
    background-color: {COLORS['bg_medium']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    padding: 4px;
}}

QListWidget::item {{
    padding: 8px 12px;
    border-radius: 6px;
    margin: 2px 4px;
}}

QListWidget::item:selected {{
    background-color: {COLORS['highlight']};
    color: {COLORS['accent_light']};
    border: 1px solid {COLORS['accent']};
}}

QListWidget::item:hover:!selected {{
    background-color: {COLORS['hover']};
}}

QScrollBar:vertical {{
    background-color: {COLORS['bg_dark']};
    width: 8px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical {{
    background-color: {COLORS['border_light']};
    border-radius: 4px;
    min-height: 30px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {COLORS['accent']};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar:horizontal {{
    background-color: {COLORS['bg_dark']};
    height: 8px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal {{
    background-color: {COLORS['border_light']};
    border-radius: 4px;
    min-width: 30px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {COLORS['accent']};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QGroupBox {{
    border: 1px solid {COLORS['border']};
    border-radius: 10px;
    margin-top: 16px;
    padding: 12px 12px 12px 12px;
    font-weight: 600;
    color: {COLORS['text_secondary']};
    font-size: 12px;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    top: -8px;
    padding: 0 6px;
    background-color: {COLORS['bg_dark']};
    color: {COLORS['accent_light']};
}}

QProgressBar {{
    background-color: {COLORS['bg_light']};
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: center;
}}

QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {COLORS['accent']}, stop:1 {COLORS['accent2']});
    border-radius: 4px;
}}

QCheckBox {{
    color: {COLORS['text_primary']};
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 2px solid {COLORS['border']};
    background-color: {COLORS['bg_light']};
}}

QCheckBox::indicator:checked {{
    background-color: {COLORS['accent']};
    border-color: {COLORS['accent']};
}}

QFrame[class="separator"] {{
    background-color: {COLORS['border']};
    max-height: 1px;
}}

QSplitter::handle {{
    background-color: {COLORS['border']};
    width: 2px;
}}

QToolTip {{
    background-color: {COLORS['bg_card']};
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}}
"""

# ── Matplotlib Style ───────────────────────────────────────────────────────────
MPLSTYLE = {
    "figure.facecolor": COLORS["bg_medium"],
    "axes.facecolor": COLORS["bg_card"],
    "axes.edgecolor": COLORS["border"],
    "axes.labelcolor": COLORS["text_secondary"],
    "axes.titlecolor": COLORS["text_primary"],
    "xtick.color": COLORS["text_muted"],
    "ytick.color": COLORS["text_muted"],
    "text.color": COLORS["text_primary"],
    "grid.color": COLORS["border"],
    "grid.alpha": 0.5,
    "axes.grid": True,
    "legend.facecolor": COLORS["bg_card"],
    "legend.edgecolor": COLORS["border"],
    "legend.labelcolor": COLORS["text_primary"],
    "axes.spines.top": False,
    "axes.spines.right": False,
}

plt.rcParams.update(MPLSTYLE)


# ── Worker Thread ──────────────────────────────────────────────────────────────
class TrainingWorker(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, model, X_train, X_test, y_train, y_test, X_full, y_full, feature_names, cv_folds=5):
        super().__init__()
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.X_full = X_full
        self.y_full = y_full
        self.feature_names = feature_names
        self.cv_folds = cv_folds

    def run(self):
        try:
            self.progress.emit(10, "Fitting model...")
            self.model.fit(self.X_train, self.y_train)

            self.progress.emit(50, "Evaluating on test set...")
            y_pred = self.model.predict(self.X_test)
            y_pred_train = self.model.predict(self.X_train)
            y_pred_full = self.model.predict(self.X_full)

            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            r2_train = r2_score(self.y_train, y_pred_train)
            try:
                mape = mean_absolute_percentage_error(self.y_test, y_pred) * 100
            except Exception:
                mape = float("nan")

            self.progress.emit(75, "Running cross-validation...")
            try:
                cv_scores = cross_val_score(
                    self.model, self.X_full, self.y_full,
                    cv=min(self.cv_folds, len(self.y_full)),
                    scoring="r2"
                )
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
            except Exception:
                cv_scores = np.array([])
                cv_mean = float("nan")
                cv_std = float("nan")

            self.progress.emit(95, "Finishing up...")

            result = {
                "model": self.model,
                "y_test": self.y_test,
                "y_pred": y_pred,
                "y_pred_full": y_pred_full,
                "y_full": self.y_full,
                "residuals": self.y_test - y_pred,
                "metrics": {
                    "R² Score": round(r2, 6),
                    "R² Train": round(r2_train, 6),
                    "RMSE": round(rmse, 6),
                    "MAE": round(mae, 6),
                    "MSE": round(mse, 6),
                    "MAPE (%)": round(mape, 4),
                    "CV R² Mean": round(cv_mean, 6) if not np.isnan(cv_mean) else "N/A",
                    "CV R² Std": round(cv_std, 6) if not np.isnan(cv_std) else "N/A",
                },
                "feature_names": self.feature_names,
            }
            self.progress.emit(100, "Done!")
            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))


# ── Styled Card Widget ─────────────────────────────────────────────────────────
class CardWidget(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            CardWidget {{
                background-color: {COLORS['bg_card']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px;
            }}
        """)


# ── Metric Card ────────────────────────────────────────────────────────────────
class MetricCard(QFrame):
    def __init__(self, label, value="—", color=None, parent=None):
        super().__init__(parent)
        self.color = color or COLORS["accent_light"]
        self.setFixedHeight(90)
        self.setStyleSheet(f"""
            MetricCard {{
                background-color: {COLORS['bg_card']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px;
                border-left: 4px solid {self.color};
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        self.label_w = QLabel(label)
        self.label_w.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px; font-weight: 500; background: transparent; border: none;")
        layout.addWidget(self.label_w)

        self.value_w = QLabel(str(value))
        self.value_w.setStyleSheet(f"color: {self.color}; font-size: 20px; font-weight: 700; background: transparent; border: none;")
        layout.addWidget(self.value_w)

    def update_value(self, value):
        self.value_w.setText(str(value))


# ── Algorithm Sidebar Item ────────────────────────────────────────────────────
ALGORITHMS = [
    {"name": "Linear Regression",      "category": "Linear",   "class": "LinearRegression",    "desc": "Simple linear relationships"},
    {"name": "Polynomial Regression",   "category": "Linear",   "class": "PolynomialRegression","desc": "Curved non-linear relationships"},
    {"name": "Ridge Regression",        "category": "Linear",   "class": "Ridge",               "desc": "L2 regularization"},
    {"name": "Lasso Regression",        "category": "Linear",   "class": "Lasso",               "desc": "L1 regularization + feature selection"},
    {"name": "ElasticNet",              "category": "Linear",   "class": "ElasticNet",          "desc": "L1 + L2 combined regularization"},
    {"name": "Decision Tree",           "category": "Tree",     "class": "DecisionTree",        "desc": "Non-linear tree-based splits"},
    {"name": "Random Forest",           "category": "Ensemble", "class": "RandomForest",        "desc": "High accuracy ensemble of trees"},
    {"name": "Gradient Boosting",       "category": "Ensemble", "class": "GradientBoosting",    "desc": "Sequential boosting ensemble"},
    {"name": "XGBoost",                 "category": "Ensemble", "class": "XGBoost",             "desc": "State-of-the-art gradient boosting", "requires": "xgboost"},
    {"name": "LightGBM",                "category": "Ensemble", "class": "LightGBM",            "desc": "Fast leaf-wise gradient boosting", "requires": "lightgbm"},
    {"name": "CatBoost",                "category": "Ensemble", "class": "CatBoost",            "desc": "Categorical-aware gradient boosting", "requires": "catboost"},
    {"name": "Support Vector (SVR)",    "category": "Kernel",   "class": "SVR",                 "desc": "Complex non-linear patterns via kernels"},
]

CATEGORY_COLORS = {
    "Linear":   COLORS["accent2"],
    "Tree":     COLORS["warning"],
    "Ensemble": COLORS["success"],
    "Kernel":   "#F471B5",
}


# ── Main Window ────────────────────────────────────────────────────────────────
class RegressionStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.df = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.scaler = None
        self.trained_model = None
        self.training_result = None
        self.selected_features = []
        self.target_column = None
        self.feature_encoders = {}
        self.label_encoder = None
        self.worker = None

        self.setWindowTitle("Regression Studio  ·  ML Prediction Toolkit")
        self.setMinimumSize(1400, 860)
        self.resize(1600, 960)
        self.setStyleSheet(STYLESHEET)
        self._build_ui()
        self._apply_accent_gradient()

    def _apply_accent_gradient(self):
        pass

    # ── UI Construction ────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        body.addWidget(self._build_sidebar())

        self.main_tabs = QTabWidget()
        self.main_tabs.setDocumentMode(True)
        self.main_tabs.addTab(self._build_data_tab(),    "  Data  ")
        self.main_tabs.addTab(self._build_train_tab(),   "  Train  ")
        self.main_tabs.addTab(self._build_predict_tab(), "  Predict  ")
        self.main_tabs.addTab(self._build_charts_tab(),  "  Visualize  ")

        body_widget = QWidget()
        body_widget.setLayout(body)
        body.addWidget(self.main_tabs, stretch=1)
        root.addWidget(body_widget, stretch=1)

        root.addWidget(self._build_statusbar())

        # Select first real algorithm AFTER all tabs (and hyperparams_layout) are built
        self.algo_list.setCurrentRow(1)

    # ── Header ─────────────────────────────────────────────────────────────────
    def _build_header(self):
        header = QFrame()
        header.setFixedHeight(64)
        header.setStyleSheet(f"""
            QFrame {{
                background-color: {COLORS['bg_medium']};
                border-bottom: 1px solid {COLORS['border']};
            }}
        """)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(24, 0, 24, 0)

        logo_label = QLabel("⬡")
        logo_label.setStyleSheet(f"color: {COLORS['accent']}; font-size: 26px; background: transparent; border: none;")
        layout.addWidget(logo_label)

        title = QLabel("Regression Studio")
        title.setStyleSheet(f"""
            color: {COLORS['text_primary']};
            font-size: 20px;
            font-weight: 700;
            background: transparent;
            border: none;
            letter-spacing: 0.5px;
        """)
        layout.addWidget(title)

        sub = QLabel("ML Prediction Toolkit")
        sub.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 13px; background: transparent; border: none; padding-left: 8px;")
        layout.addWidget(sub)

        layout.addStretch()

        self.model_badge = QLabel("No model trained")
        self.model_badge.setStyleSheet(f"""
            background-color: {COLORS['bg_light']};
            color: {COLORS['text_muted']};
            border: 1px solid {COLORS['border']};
            border-radius: 14px;
            padding: 4px 14px;
            font-size: 12px;
            font-weight: 500;
        """)
        layout.addWidget(self.model_badge)

        return header

    # ── Sidebar ────────────────────────────────────────────────────────────────
    def _build_sidebar(self):
        sidebar = QFrame()
        sidebar.setFixedWidth(240)
        sidebar.setStyleSheet(f"""
            QFrame {{
                background-color: {COLORS['bg_medium']};
                border-right: 1px solid {COLORS['border']};
            }}
        """)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(4)

        alg_label = QLabel("ALGORITHMS")
        alg_label.setStyleSheet(f"""
            color: {COLORS['text_muted']};
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1.5px;
            background: transparent;
            padding: 4px 8px;
        """)
        layout.addWidget(alg_label)

        self.algo_list = QListWidget()
        self.algo_list.setStyleSheet(f"""
            QListWidget {{
                background: transparent;
                border: none;
            }}
            QListWidget::item {{
                padding: 10px 12px;
                border-radius: 8px;
                margin: 1px 0;
                color: {COLORS['text_secondary']};
                font-size: 13px;
            }}
            QListWidget::item:selected {{
                background-color: {COLORS['highlight']};
                color: {COLORS['accent_light']};
            }}
            QListWidget::item:hover:!selected {{
                background-color: {COLORS['hover']};
                color: {COLORS['text_primary']};
            }}
        """)

        current_cat = None
        for algo in ALGORITHMS:
            req = algo.get("requires")
            available = True
            if req == "xgboost" and not HAS_XGBOOST:
                available = False
            elif req == "lightgbm" and not HAS_LIGHTGBM:
                available = False
            elif req == "catboost" and not HAS_CATBOOST:
                available = False

            if algo["category"] != current_cat:
                current_cat = algo["category"]
                cat_item = QListWidgetItem(f"  {current_cat.upper()}")
                cat_item.setFlags(Qt.ItemFlag.NoItemFlags)
                cat_color = CATEGORY_COLORS.get(current_cat, COLORS["text_muted"])
                cat_item.setForeground(QColor(cat_color))
                font = cat_item.font()
                font.setPointSize(9)
                font.setBold(True)
                cat_item.setFont(font)
                self.algo_list.addItem(cat_item)

            item = QListWidgetItem(f"  {algo['name']}")
            item.setData(Qt.ItemDataRole.UserRole, algo)
            if not available:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                item.setForeground(QColor(COLORS["text_muted"]))
                item.setText(f"  {algo['name']}  ✗")
            self.algo_list.addItem(item)

        self.algo_list.currentItemChanged.connect(self._on_algo_selected)
        layout.addWidget(self.algo_list, stretch=1)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background-color: {COLORS['border']}; max-height: 1px; border: none;")
        layout.addWidget(sep)

        self.algo_info = QLabel("")
        self.algo_info.setWordWrap(True)
        self.algo_info.setStyleSheet(f"""
            color: {COLORS['text_muted']};
            font-size: 11px;
            background: transparent;
            padding: 8px 6px 4px 6px;
        """)
        layout.addWidget(self.algo_info)

        return sidebar

    # ── Data Tab ───────────────────────────────────────────────────────────────
    def _build_data_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        load_btn = QPushButton("  Load Dataset")
        load_btn.setFixedHeight(44)
        load_btn.setFixedWidth(160)
        load_btn.setToolTip("Load CSV, Excel, JSON, XML, or TXT file")
        load_btn.clicked.connect(self._load_data)
        top_row.addWidget(load_btn)

        self.file_label = QLabel("No file loaded")
        self.file_label.setStyleSheet(f"color: {COLORS['text_muted']}; background: transparent;")
        top_row.addWidget(self.file_label)
        top_row.addStretch()

        self.rows_label = QLabel("")
        self.rows_label.setStyleSheet(f"""
            background-color: {COLORS['bg_light']};
            color: {COLORS['text_secondary']};
            border: 1px solid {COLORS['border']};
            border-radius: 14px;
            padding: 4px 14px;
            font-size: 12px;
        """)
        top_row.addWidget(self.rows_label)

        layout.addLayout(top_row)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)

        self.data_table = QTableWidget()
        self.data_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.data_table.setAlternatingRowColors(True)
        self.data_table.setStyleSheet(f"""
            QTableWidget {{
                alternate-background-color: {COLORS['bg_light']};
            }}
        """)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.data_table.horizontalHeader().setStretchLastSection(True)
        splitter.addWidget(self.data_table)

        col_config = QWidget()
        col_config.setMaximumHeight(260)
        col_layout = QHBoxLayout(col_config)
        col_layout.setSpacing(16)

        feat_group = QGroupBox("Feature Columns (X)")
        feat_layout = QVBoxLayout(feat_group)
        self.feature_list = QListWidget()
        self.feature_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.feature_list.setToolTip("Ctrl+Click to select multiple features")
        feat_layout.addWidget(self.feature_list)
        col_layout.addWidget(feat_group)

        target_group = QGroupBox("Target Column (y)")
        target_layout = QVBoxLayout(target_group)
        self.target_combo = QComboBox()
        self.target_combo.currentTextChanged.connect(self._on_target_changed)
        target_layout.addWidget(self.target_combo)

        self.target_stats = QTextEdit()
        self.target_stats.setReadOnly(True)
        self.target_stats.setMaximumHeight(120)
        self.target_stats.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLORS['bg_light']};
                border: 1px solid {COLORS['border']};
                border-radius: 8px;
                font-family: 'Courier New', monospace;
                font-size: 12px;
                color: {COLORS['text_secondary']};
            }}
        """)
        target_layout.addWidget(self.target_stats)
        col_layout.addWidget(target_group)

        options_group = QGroupBox("Split & Scaling")
        options_layout = QGridLayout(options_group)
        options_layout.setSpacing(12)

        options_layout.addWidget(QLabel("Test Size"), 0, 0)
        self.test_size_spin = QDoubleSpinBox()
        self.test_size_spin.setRange(0.05, 0.5)
        self.test_size_spin.setSingleStep(0.05)
        self.test_size_spin.setValue(0.2)
        self.test_size_spin.setSuffix("  (ratio)")
        options_layout.addWidget(self.test_size_spin, 0, 1)

        options_layout.addWidget(QLabel("Random Seed"), 1, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999)
        self.seed_spin.setValue(42)
        options_layout.addWidget(self.seed_spin, 1, 1)

        self.scale_check = QCheckBox("Standardize Features (StandardScaler)")
        self.scale_check.setChecked(True)
        options_layout.addWidget(self.scale_check, 2, 0, 1, 2)

        self.drop_na_check = QCheckBox("Drop rows with missing values")
        self.drop_na_check.setChecked(True)
        options_layout.addWidget(self.drop_na_check, 3, 0, 1, 2)

        self.encode_check = QCheckBox("Auto-encode categorical columns")
        self.encode_check.setChecked(True)
        options_layout.addWidget(self.encode_check, 4, 0, 1, 2)

        col_layout.addWidget(options_group)

        splitter.addWidget(col_config)
        layout.addWidget(splitter, stretch=1)

        return widget

    # ── Train Tab ──────────────────────────────────────────────────────────────
    def _build_train_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        self.train_algo_label = QLabel("Algorithm: —")
        self.train_algo_label.setStyleSheet(f"""
            color: {COLORS['accent_light']};
            font-size: 16px;
            font-weight: 700;
            background: transparent;
        """)
        top_row.addWidget(self.train_algo_label)
        top_row.addStretch()

        self.train_btn = QPushButton("  Train Model")
        self.train_btn.setFixedHeight(44)
        self.train_btn.setFixedWidth(160)
        self.train_btn.setObjectName("success")
        self.train_btn.clicked.connect(self._train_model)
        top_row.addWidget(self.train_btn)

        self.save_btn = QPushButton("  Save Model")
        self.save_btn.setFixedHeight(44)
        self.save_btn.setFixedWidth(140)
        self.save_btn.setObjectName("secondary")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_model)
        top_row.addWidget(self.save_btn)

        layout.addLayout(top_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 12px; background: transparent;")
        layout.addWidget(self.progress_label)

        content_splitter = QSplitter(Qt.Orientation.Horizontal)
        content_splitter.setChildrenCollapsible(False)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(16)

        self.hyperparams_group = QGroupBox("Hyperparameters")
        self.hyperparams_layout = QGridLayout(self.hyperparams_group)
        self.hyperparams_layout.setSpacing(10)
        self.hyperparams_widgets = {}
        left_layout.addWidget(self.hyperparams_group)
        left_layout.addStretch()

        content_splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(16)

        metrics_label = QLabel("Performance Metrics")
        metrics_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; font-weight: 600; background: transparent;")
        right_layout.addWidget(metrics_label)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(10)

        self.metric_cards = {}
        metric_defs = [
            ("R² Score",    COLORS["accent_light"]),
            ("RMSE",        COLORS["error"]),
            ("MAE",         COLORS["warning"]),
            ("MAPE (%)",    "#F471B5"),
            ("R² Train",    COLORS["accent2"]),
            ("CV R² Mean",  COLORS["success"]),
        ]
        for i, (name, color) in enumerate(metric_defs):
            card = MetricCard(name, "—", color)
            self.metric_cards[name] = card
            metrics_grid.addWidget(card, i // 3, i % 3)

        right_layout.addLayout(metrics_grid)

        self.metrics_log = QTextEdit()
        self.metrics_log.setReadOnly(True)
        self.metrics_log.setMaximumHeight(140)
        self.metrics_log.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLORS['bg_card']};
                border: 1px solid {COLORS['border']};
                border-radius: 8px;
                font-family: 'Courier New', monospace;
                font-size: 12px;
                color: {COLORS['text_secondary']};
            }}
        """)
        self.metrics_log.setPlaceholderText("Training log will appear here...")
        right_layout.addWidget(self.metrics_log)

        content_splitter.addWidget(right_panel)
        content_splitter.setSizes([380, 900])
        layout.addWidget(content_splitter, stretch=1)

        return widget

    # ── Predict Tab ────────────────────────────────────────────────────────────
    def _build_predict_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        header_row = QHBoxLayout()
        title = QLabel("Predict New Values")
        title.setStyleSheet(f"color: {COLORS['text_primary']}; font-size: 16px; font-weight: 700; background: transparent;")
        header_row.addWidget(title)
        header_row.addStretch()

        load_new_btn = QPushButton("  Load New Data File")
        load_new_btn.setObjectName("secondary")
        load_new_btn.setFixedHeight(40)
        load_new_btn.clicked.connect(self._load_predict_file)
        header_row.addWidget(load_new_btn)

        self.predict_btn = QPushButton("  Run Prediction")
        self.predict_btn.setFixedHeight(40)
        self.predict_btn.setEnabled(False)
        self.predict_btn.clicked.connect(self._run_prediction)
        header_row.addWidget(self.predict_btn)

        self.export_pred_btn = QPushButton("  Export Results")
        self.export_pred_btn.setObjectName("secondary")
        self.export_pred_btn.setFixedHeight(40)
        self.export_pred_btn.setEnabled(False)
        self.export_pred_btn.clicked.connect(self._export_predictions)
        header_row.addWidget(self.export_pred_btn)

        layout.addLayout(header_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        input_widget = QWidget()
        input_layout = QVBoxLayout(input_widget)
        input_layout.setContentsMargins(0, 0, 0, 0)

        input_label = QLabel("Manual Input (single row)")
        input_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; font-weight: 600; background: transparent;")
        input_layout.addWidget(input_label)

        self.predict_input_area = QScrollArea()
        self.predict_input_area.setWidgetResizable(True)
        self.predict_input_area.setStyleSheet(f"""
            QScrollArea {{
                border: 1px solid {COLORS['border']};
                border-radius: 8px;
                background-color: {COLORS['bg_card']};
            }}
        """)

        self.predict_input_inner = QWidget()
        self.predict_input_grid = QGridLayout(self.predict_input_inner)
        self.predict_input_grid.setSpacing(10)
        self.predict_input_grid.setContentsMargins(12, 12, 12, 12)
        self.predict_input_area.setWidget(self.predict_input_inner)
        input_layout.addWidget(self.predict_input_area)

        manual_predict_btn = QPushButton("  Predict This Row")
        manual_predict_btn.setFixedHeight(40)
        manual_predict_btn.clicked.connect(self._predict_manual)
        input_layout.addWidget(manual_predict_btn)

        self.single_result_label = QLabel("")
        self.single_result_label.setStyleSheet(f"""
            color: {COLORS['accent_light']};
            font-size: 22px;
            font-weight: 700;
            background: transparent;
            padding: 8px 0;
        """)
        self.single_result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        input_layout.addWidget(self.single_result_label)

        splitter.addWidget(input_widget)

        result_widget = QWidget()
        result_layout = QVBoxLayout(result_widget)
        result_layout.setContentsMargins(0, 0, 0, 0)

        result_label = QLabel("Batch Prediction Results")
        result_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; font-weight: 600; background: transparent;")
        result_layout.addWidget(result_label)

        self.prediction_table = QTableWidget()
        self.prediction_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.prediction_table.setAlternatingRowColors(True)
        self.prediction_table.setStyleSheet(f"""
            QTableWidget {{
                alternate-background-color: {COLORS['bg_light']};
            }}
        """)
        self.prediction_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        result_layout.addWidget(self.prediction_table)

        splitter.addWidget(result_widget)
        splitter.setSizes([480, 720])
        layout.addWidget(splitter, stretch=1)

        self.predict_df = None
        return widget

    # ── Charts Tab ─────────────────────────────────────────────────────────────
    def _build_charts_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.fig = Figure(figsize=(14, 9), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setStyleSheet(f"background-color: {COLORS['bg_medium']};")

        toolbar = NavigationToolbar(self.canvas, widget)
        toolbar.setStyleSheet(f"""
            QToolBar {{
                background-color: {COLORS['bg_light']};
                border: none;
                padding: 4px;
                border-radius: 8px;
                spacing: 4px;
            }}
            QToolButton {{
                background-color: transparent;
                color: {COLORS['text_secondary']};
                border: none;
                border-radius: 6px;
                padding: 4px;
            }}
            QToolButton:hover {{
                background-color: {COLORS['hover']};
            }}
        """)
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas)

        return widget

    # ── Statusbar ──────────────────────────────────────────────────────────────
    def _build_statusbar(self):
        bar = QFrame()
        bar.setFixedHeight(32)
        bar.setStyleSheet(f"""
            QFrame {{
                background-color: {COLORS['bg_medium']};
                border-top: 1px solid {COLORS['border']};
            }}
        """)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 0, 20, 0)

        self.status_label = QLabel("Ready  ·  Load a dataset to begin")
        self.status_label.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; background: transparent;")
        layout.addWidget(self.status_label)
        layout.addStretch()

        ver_label = QLabel("Regression Studio v1.0")
        ver_label.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; background: transparent;")
        layout.addWidget(ver_label)

        return bar

    # ── Algo Selection ─────────────────────────────────────────────────────────
    def _on_algo_selected(self, current, previous):
        if not current:
            return
        data = current.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        self.algo_info.setText(f"{data['desc']}\nCategory: {data['category']}")
        self.train_algo_label.setText(f"Algorithm: {data['name']}")
        self._update_hyperparams(data["class"])

    def _get_selected_algo(self):
        item = self.algo_list.currentItem()
        if item:
            return item.data(Qt.ItemDataRole.UserRole)
        return None

    # ── Hyperparameters ────────────────────────────────────────────────────────
    def _clear_hyperparams(self):
        self.hyperparams_widgets.clear()
        while self.hyperparams_layout.count():
            child = self.hyperparams_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def _add_param(self, row, label, widget, tooltip=""):
        lbl = QLabel(label)
        lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        if tooltip:
            widget.setToolTip(tooltip)
        self.hyperparams_layout.addWidget(lbl, row, 0)
        self.hyperparams_layout.addWidget(widget, row, 1)

    def _make_spin(self, val, mn, mx, step=1):
        w = QSpinBox()
        w.setRange(mn, mx)
        w.setValue(val)
        w.setSingleStep(step)
        return w

    def _make_dspin(self, val, mn, mx, step=0.01, decimals=4):
        w = QDoubleSpinBox()
        w.setRange(mn, mx)
        w.setValue(val)
        w.setSingleStep(step)
        w.setDecimals(decimals)
        return w

    def _make_combo(self, items, default=0):
        w = QComboBox()
        w.addItems(items)
        w.setCurrentIndex(default)
        return w

    def _update_hyperparams(self, cls_name):
        self._clear_hyperparams()
        w = self.hyperparams_widgets

        if cls_name == "LinearRegression":
            fit_int = QCheckBox()
            fit_int.setChecked(True)
            self._add_param(0, "Fit Intercept", fit_int)
            w["fit_intercept"] = fit_int

        elif cls_name == "PolynomialRegression":
            deg = self._make_spin(2, 2, 10)
            self._add_param(0, "Degree", deg, "Polynomial degree (2 = quadratic)")
            w["degree"] = deg
            fit_int = QCheckBox(); fit_int.setChecked(True)
            self._add_param(1, "Fit Intercept", fit_int)
            w["fit_intercept"] = fit_int

        elif cls_name == "Ridge":
            alpha = self._make_dspin(1.0, 0.0001, 1000.0, 0.1, 4)
            self._add_param(0, "Alpha (λ)", alpha, "Regularization strength")
            w["alpha"] = alpha
            fit_int = QCheckBox(); fit_int.setChecked(True)
            self._add_param(1, "Fit Intercept", fit_int)
            w["fit_intercept"] = fit_int

        elif cls_name == "Lasso":
            alpha = self._make_dspin(0.01, 0.0001, 100.0, 0.01, 4)
            self._add_param(0, "Alpha (λ)", alpha)
            w["alpha"] = alpha
            max_iter = self._make_spin(1000, 100, 50000, 100)
            self._add_param(1, "Max Iterations", max_iter)
            w["max_iter"] = max_iter

        elif cls_name == "ElasticNet":
            alpha = self._make_dspin(0.1, 0.0001, 100.0, 0.01, 4)
            self._add_param(0, "Alpha (λ)", alpha)
            w["alpha"] = alpha
            l1_ratio = self._make_dspin(0.5, 0.0, 1.0, 0.05, 2)
            self._add_param(1, "L1 Ratio", l1_ratio, "0 = Ridge, 1 = Lasso")
            w["l1_ratio"] = l1_ratio

        elif cls_name == "DecisionTree":
            max_depth = self._make_spin(5, 1, 50)
            self._add_param(0, "Max Depth", max_depth)
            w["max_depth"] = max_depth
            min_samples = self._make_spin(2, 1, 100)
            self._add_param(1, "Min Samples Split", min_samples)
            w["min_samples_split"] = min_samples
            criterion = self._make_combo(["squared_error", "friedman_mse", "absolute_error", "poisson"])
            self._add_param(2, "Criterion", criterion)
            w["criterion"] = criterion

        elif cls_name == "RandomForest":
            n_est = self._make_spin(100, 10, 2000, 10)
            self._add_param(0, "N Estimators", n_est)
            w["n_estimators"] = n_est
            max_depth = self._make_spin(10, 1, 100)
            self._add_param(1, "Max Depth", max_depth)
            w["max_depth"] = max_depth
            min_samples = self._make_spin(2, 1, 50)
            self._add_param(2, "Min Samples Split", min_samples)
            w["min_samples_split"] = min_samples
            n_jobs = self._make_spin(-1, -1, 32)
            self._add_param(3, "N Jobs", n_jobs, "-1 = all cores")
            w["n_jobs"] = n_jobs

        elif cls_name == "GradientBoosting":
            n_est = self._make_spin(100, 10, 2000, 10)
            self._add_param(0, "N Estimators", n_est)
            w["n_estimators"] = n_est
            lr = self._make_dspin(0.1, 0.001, 1.0, 0.01, 3)
            self._add_param(1, "Learning Rate", lr)
            w["learning_rate"] = lr
            max_depth = self._make_spin(3, 1, 20)
            self._add_param(2, "Max Depth", max_depth)
            w["max_depth"] = max_depth
            subsample = self._make_dspin(1.0, 0.1, 1.0, 0.1, 2)
            self._add_param(3, "Subsample", subsample)
            w["subsample"] = subsample

        elif cls_name == "XGBoost":
            n_est = self._make_spin(100, 10, 2000, 10)
            self._add_param(0, "N Estimators", n_est)
            w["n_estimators"] = n_est
            lr = self._make_dspin(0.1, 0.001, 1.0, 0.01, 3)
            self._add_param(1, "Learning Rate", lr)
            w["learning_rate"] = lr
            max_depth = self._make_spin(6, 1, 20)
            self._add_param(2, "Max Depth", max_depth)
            w["max_depth"] = max_depth
            subsample = self._make_dspin(0.8, 0.1, 1.0, 0.1, 2)
            self._add_param(3, "Subsample", subsample)
            w["subsample"] = subsample
            reg_alpha = self._make_dspin(0.0, 0.0, 10.0, 0.1, 3)
            self._add_param(4, "Reg Alpha (L1)", reg_alpha)
            w["reg_alpha"] = reg_alpha
            reg_lambda = self._make_dspin(1.0, 0.0, 10.0, 0.1, 3)
            self._add_param(5, "Reg Lambda (L2)", reg_lambda)
            w["reg_lambda"] = reg_lambda

        elif cls_name == "LightGBM":
            n_est = self._make_spin(100, 10, 2000, 10)
            self._add_param(0, "N Estimators", n_est)
            w["n_estimators"] = n_est
            lr = self._make_dspin(0.1, 0.001, 1.0, 0.01, 3)
            self._add_param(1, "Learning Rate", lr)
            w["learning_rate"] = lr
            max_depth = self._make_spin(-1, -1, 100)
            self._add_param(2, "Max Depth (-1=unlimited)", max_depth)
            w["max_depth"] = max_depth
            num_leaves = self._make_spin(31, 2, 512)
            self._add_param(3, "Num Leaves", num_leaves)
            w["num_leaves"] = num_leaves

        elif cls_name == "CatBoost":
            iterations = self._make_spin(500, 10, 5000, 50)
            self._add_param(0, "Iterations", iterations)
            w["iterations"] = iterations
            lr = self._make_dspin(0.03, 0.001, 1.0, 0.01, 3)
            self._add_param(1, "Learning Rate", lr)
            w["learning_rate"] = lr
            depth = self._make_spin(6, 1, 16)
            self._add_param(2, "Depth", depth)
            w["depth"] = depth

        elif cls_name == "SVR":
            kernel = self._make_combo(["rbf", "linear", "poly", "sigmoid"])
            self._add_param(0, "Kernel", kernel)
            w["kernel"] = kernel
            C = self._make_dspin(1.0, 0.001, 1000.0, 0.1, 3)
            self._add_param(1, "C (Regularization)", C)
            w["C"] = C
            epsilon = self._make_dspin(0.1, 0.0001, 10.0, 0.05, 4)
            self._add_param(2, "Epsilon", epsilon)
            w["epsilon"] = epsilon
            gamma = self._make_combo(["scale", "auto"])
            self._add_param(3, "Gamma", gamma)
            w["gamma"] = gamma

        if not self.hyperparams_widgets:
            lbl = QLabel("No hyperparameters for this algorithm")
            lbl.setStyleSheet(f"color: {COLORS['text_muted']}; background: transparent;")
            self.hyperparams_layout.addWidget(lbl, 0, 0, 1, 2)

    # ── Data Loading ───────────────────────────────────────────────────────────
    def _load_data(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Dataset", "",
            "All Supported (*.csv *.txt *.xlsx *.xls *.json *.xml);;"
            "CSV Files (*.csv);;Text Files (*.txt);;Excel (*.xlsx *.xls);;"
            "JSON (*.json);;XML (*.xml)"
        )
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".csv":
                self.df = pd.read_csv(path)
            elif ext == ".txt":
                for sep in ["\t", ",", ";", " ", "|"]:
                    try:
                        df = pd.read_csv(path, sep=sep)
                        if df.shape[1] > 1:
                            self.df = df
                            break
                    except Exception:
                        pass
                if self.df is None:
                    self.df = pd.read_csv(path)
            elif ext in (".xlsx", ".xls"):
                self.df = pd.read_excel(path)
            elif ext == ".json":
                self.df = pd.read_json(path)
            elif ext == ".xml":
                self.df = pd.read_xml(path)
            else:
                raise ValueError(f"Unsupported file format: {ext}")

            self._populate_data_view(path)
            self.status_label.setText(f"Loaded: {os.path.basename(path)}  ·  {self.df.shape[0]} rows × {self.df.shape[1]} cols")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load file:\n{e}")

    def _populate_data_view(self, path):
        df = self.df
        fname = os.path.basename(path)
        self.file_label.setText(fname)
        self.rows_label.setText(f"{df.shape[0]:,} rows  ×  {df.shape[1]} cols")

        # Table preview (first 200 rows)
        preview = df.head(200)
        self.data_table.clear()
        self.data_table.setColumnCount(len(df.columns))
        self.data_table.setRowCount(len(preview))
        self.data_table.setHorizontalHeaderLabels(list(df.columns))

        for i, row in enumerate(preview.itertuples(index=False)):
            for j, val in enumerate(row):
                item = QTableWidgetItem(str(val) if pd.notna(val) else "")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.data_table.setItem(i, j, item)

        # Feature + target selectors
        self.feature_list.clear()
        self.target_combo.clear()

        for col in df.columns:
            item = QListWidgetItem(col)
            self.feature_list.addItem(item)
            self.target_combo.addItem(col)

        if len(df.columns) >= 2:
            self.target_combo.setCurrentIndex(len(df.columns) - 1)
            for i in range(self.feature_list.count() - 1):
                self.feature_list.item(i).setSelected(True)

        self.predict_btn.setEnabled(True)
        self._build_predict_inputs()

    def _on_target_changed(self, col):
        if self.df is None or not col:
            return
        try:
            stats = self.df[col].describe().round(4)
            text = "\n".join(f"{k:>8}: {v}" for k, v in stats.items())
            self.target_stats.setText(text)
        except Exception:
            pass

    # ── Build Model ────────────────────────────────────────────────────────────
    def _build_model(self, cls_name):
        w = self.hyperparams_widgets

        def gv(key, widget_type=None):
            widget = w.get(key)
            if widget is None:
                return None
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                return widget.value()
            if isinstance(widget, QComboBox):
                return widget.currentText()
            if isinstance(widget, QCheckBox):
                return widget.isChecked()
            return None

        if cls_name == "LinearRegression":
            return LinearRegression(fit_intercept=gv("fit_intercept"))

        elif cls_name == "PolynomialRegression":
            return Pipeline([
                ("poly", PolynomialFeatures(degree=gv("degree"), include_bias=False)),
                ("linear", LinearRegression(fit_intercept=gv("fit_intercept")))
            ])

        elif cls_name == "Ridge":
            return Ridge(alpha=gv("alpha"), fit_intercept=gv("fit_intercept"))

        elif cls_name == "Lasso":
            return Lasso(alpha=gv("alpha"), max_iter=gv("max_iter"))

        elif cls_name == "ElasticNet":
            return ElasticNet(alpha=gv("alpha"), l1_ratio=gv("l1_ratio"))

        elif cls_name == "DecisionTree":
            return DecisionTreeRegressor(
                max_depth=gv("max_depth"),
                min_samples_split=gv("min_samples_split"),
                criterion=gv("criterion"),
                random_state=self.seed_spin.value()
            )

        elif cls_name == "RandomForest":
            return RandomForestRegressor(
                n_estimators=gv("n_estimators"),
                max_depth=gv("max_depth"),
                min_samples_split=gv("min_samples_split"),
                n_jobs=gv("n_jobs"),
                random_state=self.seed_spin.value()
            )

        elif cls_name == "GradientBoosting":
            return GradientBoostingRegressor(
                n_estimators=gv("n_estimators"),
                learning_rate=gv("learning_rate"),
                max_depth=gv("max_depth"),
                subsample=gv("subsample"),
                random_state=self.seed_spin.value()
            )

        elif cls_name == "XGBoost":
            return xgb.XGBRegressor(
                n_estimators=gv("n_estimators"),
                learning_rate=gv("learning_rate"),
                max_depth=gv("max_depth"),
                subsample=gv("subsample"),
                reg_alpha=gv("reg_alpha"),
                reg_lambda=gv("reg_lambda"),
                random_state=self.seed_spin.value(),
                verbosity=0
            )

        elif cls_name == "LightGBM":
            return lgb.LGBMRegressor(
                n_estimators=gv("n_estimators"),
                learning_rate=gv("learning_rate"),
                max_depth=gv("max_depth"),
                num_leaves=gv("num_leaves"),
                random_state=self.seed_spin.value(),
                verbose=-1
            )

        elif cls_name == "CatBoost":
            return CatBoostRegressor(
                iterations=gv("iterations"),
                learning_rate=gv("learning_rate"),
                depth=gv("depth"),
                random_seed=self.seed_spin.value(),
                verbose=False
            )

        elif cls_name == "SVR":
            gamma = gv("gamma")
            return SVR(kernel=gv("kernel"), C=gv("C"), epsilon=gv("epsilon"), gamma=gamma)

        raise ValueError(f"Unknown algorithm class: {cls_name}")

    # ── Preprocessing ──────────────────────────────────────────────────────────
    def _preprocess(self):
        df = self.df.copy()

        target = self.target_combo.currentText()
        selected = [self.feature_list.item(i).text()
                    for i in range(self.feature_list.count())
                    if self.feature_list.item(i).isSelected()]

        if not selected:
            raise ValueError("No feature columns selected.")
        if not target:
            raise ValueError("No target column selected.")
        if target in selected:
            selected.remove(target)

        self.selected_features = selected
        self.target_column = target

        df_used = df[selected + [target]]

        if self.drop_na_check.isChecked():
            df_used = df_used.dropna()

        if self.encode_check.isChecked():
            self.feature_encoders = {}
            for col in selected:
                if df_used[col].dtype == object or str(df_used[col].dtype) == "category":
                    le = LabelEncoder()
                    df_used[col] = le.fit_transform(df_used[col].astype(str))
                    self.feature_encoders[col] = le

            if df_used[target].dtype == object or str(df_used[target].dtype) == "category":
                self.label_encoder = LabelEncoder()
                df_used[target] = self.label_encoder.fit_transform(df_used[target].astype(str))
            else:
                self.label_encoder = None
        else:
            self.feature_encoders = {}
            self.label_encoder = None

        X = df_used[selected].values.astype(float)
        y = df_used[target].values.astype(float)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size_spin.value(),
            random_state=self.seed_spin.value()
        )

        if self.scale_check.isChecked():
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
            X_full = self.scaler.transform(X)
        else:
            self.scaler = None
            X_full = X

        return X_train, X_test, y_train, y_test, X_full, y

    # ── Training ───────────────────────────────────────────────────────────────
    def _train_model(self):
        if self.df is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset first.")
            return

        algo = self._get_selected_algo()
        if not algo:
            QMessageBox.warning(self, "No Algorithm", "Please select an algorithm.")
            return

        try:
            X_train, X_test, y_train, y_test, X_full, y_full = self._preprocess()
        except Exception as e:
            QMessageBox.critical(self, "Preprocessing Error", str(e))
            return

        try:
            model = self._build_model(algo["class"])
        except Exception as e:
            QMessageBox.critical(self, "Model Error", str(e))
            return

        self.train_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.metrics_log.clear()
        self.progress_label.setText("Starting training...")

        self.worker = TrainingWorker(
            model, X_train, X_test, y_train, y_test,
            X_full, y_full, self.selected_features
        )
        self.worker.progress.connect(self._on_training_progress)
        self.worker.finished.connect(self._on_training_done)
        self.worker.error.connect(self._on_training_error)
        self.worker.start()

    def _on_training_progress(self, val, msg):
        self.progress_bar.setValue(val)
        self.progress_label.setText(msg)

    def _on_training_done(self, result):
        self.training_result = result
        self.trained_model = result["model"]
        self.train_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.predict_btn.setEnabled(True)
        self.progress_label.setText("Training complete!")

        algo = self._get_selected_algo()
        algo_name = algo["name"] if algo else "Model"
        self.model_badge.setText(f"  {algo_name}  ")
        self.model_badge.setStyleSheet(f"""
            background-color: {COLORS['highlight']};
            color: {COLORS['accent_light']};
            border: 1px solid {COLORS['accent']};
            border-radius: 14px;
            padding: 4px 14px;
            font-size: 12px;
            font-weight: 600;
        """)

        metrics = result["metrics"]
        for key, card in self.metric_cards.items():
            val = metrics.get(key, "—")
            card.update_value(val)

        log_lines = [f"{'='*40}", f"  {algo_name}", f"{'='*40}"]
        for k, v in metrics.items():
            log_lines.append(f"  {k:<18} {v}")
        log_lines.append(f"  Features: {len(self.selected_features)}")
        log_lines.append(f"  Train/Test: {len(result['y_full']) - len(result['y_test'])} / {len(result['y_test'])}")
        self.metrics_log.setText("\n".join(log_lines))

        self.status_label.setText(f"Trained  ·  {algo_name}  ·  R²={metrics['R² Score']}")
        self._plot_results(result)
        self._build_predict_inputs()

    def _on_training_error(self, msg):
        self.train_btn.setEnabled(True)
        self.progress_label.setText("Training failed!")
        self.progress_bar.setValue(0)
        QMessageBox.critical(self, "Training Error", msg)

    def _save_model(self):
        if not self.trained_model:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Model", "model.pkl", "Pickle (*.pkl)")
        if path:
            payload = {
                "model": self.trained_model,
                "scaler": self.scaler,
                "features": self.selected_features,
                "target": self.target_column,
                "encoders": self.feature_encoders,
            }
            joblib.dump(payload, path)
            self.status_label.setText(f"Model saved to {path}")

    # ── Plotting ───────────────────────────────────────────────────────────────
    def _plot_results(self, result):
        self.fig.clear()
        gs = gridspec.GridSpec(2, 3, figure=self.fig, hspace=0.42, wspace=0.38)

        accent = COLORS["accent"]
        accent2 = COLORS["accent2"]
        success = COLORS["success"]
        warning = COLORS["warning"]
        error_c = COLORS["error"]

        y_test = result["y_test"]
        y_pred = result["y_pred"]
        y_full = result["y_full"]
        y_pred_full = result["y_pred_full"]
        residuals = result["residuals"]
        feature_names = result["feature_names"]

        # 1) Actual vs Predicted
        ax1 = self.fig.add_subplot(gs[0, 0])
        ax1.scatter(y_test, y_pred, alpha=0.6, s=22, color=accent, edgecolors="none", label="Test Points")
        mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        ax1.plot([mn, mx], [mn, mx], "--", color=success, lw=1.5, label="Perfect Fit")
        ax1.set_xlabel("Actual")
        ax1.set_ylabel("Predicted")
        ax1.set_title("Actual vs Predicted")
        ax1.legend(fontsize=9)

        # 2) Residuals vs Predicted
        ax2 = self.fig.add_subplot(gs[0, 1])
        ax2.scatter(y_pred, residuals, alpha=0.6, s=22, color=accent2, edgecolors="none")
        ax2.axhline(0, color=error_c, lw=1.5, linestyle="--")
        ax2.set_xlabel("Predicted")
        ax2.set_ylabel("Residuals")
        ax2.set_title("Residuals vs Predicted")

        # 3) Residual Distribution
        ax3 = self.fig.add_subplot(gs[0, 2])
        ax3.hist(residuals, bins=30, color=accent, alpha=0.75, edgecolor="none")
        ax3.axvline(0, color=error_c, lw=1.5, linestyle="--")
        ax3.set_xlabel("Residual")
        ax3.set_ylabel("Count")
        ax3.set_title("Residual Distribution")

        # 4) Prediction vs Index (full dataset)
        ax4 = self.fig.add_subplot(gs[1, 0])
        idx = np.arange(len(y_full))
        ax4.plot(idx, y_full, color=COLORS["text_muted"], lw=0.8, alpha=0.7, label="Actual")
        ax4.plot(idx, y_pred_full, color=COLORS["accent_light"], lw=1.2, alpha=0.85, label="Predicted")
        ax4.set_xlabel("Index")
        ax4.set_ylabel("Value")
        ax4.set_title("Full Dataset: Actual vs Predicted")
        ax4.legend(fontsize=9)

        # 5) Feature Importance (if available)
        ax5 = self.fig.add_subplot(gs[1, 1])
        importance = None
        model = result["model"]
        actual_model = model
        if hasattr(model, "named_steps"):
            for step in reversed(list(model.named_steps.values())):
                if hasattr(step, "coef_") or hasattr(step, "feature_importances_"):
                    actual_model = step
                    break

        if hasattr(actual_model, "feature_importances_"):
            importance = actual_model.feature_importances_
        elif hasattr(actual_model, "coef_"):
            importance = np.abs(actual_model.coef_)

        if importance is not None and len(importance) == len(feature_names):
            sorted_idx = np.argsort(importance)[-15:]
            colors_bar = [COLORS["accent"] if i == sorted_idx[-1] else COLORS["accent2"]
                          for i in sorted_idx]
            ax5.barh(
                [feature_names[i] for i in sorted_idx],
                importance[sorted_idx],
                color=colors_bar, alpha=0.85
            )
            ax5.set_xlabel("Importance")
            ax5.set_title("Feature Importance")
        else:
            ax5.text(0.5, 0.5, "Feature importance\nnot available",
                     ha="center", va="center", transform=ax5.transAxes,
                     color=COLORS["text_muted"], fontsize=12)
            ax5.set_title("Feature Importance")

        # 6) Metrics bar
        ax6 = self.fig.add_subplot(gs[1, 2])
        metrics = result["metrics"]
        keys = ["R² Score", "R² Train"]
        if metrics.get("CV R² Mean") not in (None, "N/A"):
            keys.append("CV R² Mean")
        vals = [float(metrics[k]) for k in keys]
        bar_colors = [COLORS["accent"], COLORS["accent2"], COLORS["success"]][:len(keys)]
        bars = ax6.bar(keys, vals, color=bar_colors, alpha=0.85, width=0.5)
        ax6.set_ylim(0, 1.15)
        ax6.set_ylabel("R² Score")
        ax6.set_title("R² Comparison")
        for bar, val in zip(bars, vals):
            ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"{val:.4f}", ha="center", va="bottom", fontsize=10,
                     color=COLORS["text_primary"])

        self.canvas.draw()
        self.main_tabs.setCurrentIndex(3)

    # ── Predict Inputs ─────────────────────────────────────────────────────────
    def _build_predict_inputs(self):
        while self.predict_input_grid.count():
            child = self.predict_input_grid.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.predict_input_fields = {}
        features = self.selected_features if self.selected_features else (
            [self.feature_list.item(i).text() for i in range(self.feature_list.count())
             if self.feature_list.item(i).isSelected()]
        )

        if not features and self.df is not None:
            features = list(self.df.columns[:-1])

        for i, feat in enumerate(features):
            lbl = QLabel(feat)
            lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
            field = QLineEdit()
            field.setPlaceholderText(f"Enter {feat}")
            if self.df is not None and feat in self.df.columns:
                sample = self.df[feat].dropna().iloc[0] if len(self.df[feat].dropna()) > 0 else ""
                field.setPlaceholderText(str(sample))
            self.predict_input_grid.addWidget(lbl, i, 0)
            self.predict_input_grid.addWidget(field, i, 1)
            self.predict_input_fields[feat] = field

    def _predict_manual(self):
        if not self.trained_model:
            QMessageBox.warning(self, "No Model", "Train a model first.")
            return
        try:
            row_vals = []
            for feat in self.selected_features:
                field = self.predict_input_fields.get(feat)
                val_text = field.text().strip() if field else "0"
                if feat in self.feature_encoders:
                    val = self.feature_encoders[feat].transform([val_text])[0]
                else:
                    val = float(val_text) if val_text else 0.0
                row_vals.append(val)

            X = np.array(row_vals).reshape(1, -1)
            if self.scaler:
                X = self.scaler.transform(X)
            pred = self.trained_model.predict(X)[0]

            if self.label_encoder:
                pred_label = self.label_encoder.inverse_transform([int(round(pred))])[0]
                self.single_result_label.setText(f"Predicted: {pred_label}")
            else:
                self.single_result_label.setText(f"Predicted: {pred:.6f}")

        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", str(e))

    def _load_predict_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Prediction File", "",
            "All Supported (*.csv *.txt *.xlsx *.xls *.json *.xml);;"
        )
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".csv":
                self.predict_df = pd.read_csv(path)
            elif ext == ".txt":
                self.predict_df = pd.read_csv(path, sep=None, engine="python")
            elif ext in (".xlsx", ".xls"):
                self.predict_df = pd.read_excel(path)
            elif ext == ".json":
                self.predict_df = pd.read_json(path)
            elif ext == ".xml":
                self.predict_df = pd.read_xml(path)
            self.status_label.setText(f"Prediction file loaded: {os.path.basename(path)}")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))

    def _run_prediction(self):
        if not self.trained_model:
            QMessageBox.warning(self, "No Model", "Train a model first.")
            return

        source_df = self.predict_df if self.predict_df is not None else self.df
        if source_df is None:
            QMessageBox.warning(self, "No Data", "Load data first.")
            return

        try:
            df_work = source_df.copy()
            for col, le in self.feature_encoders.items():
                if col in df_work.columns:
                    df_work[col] = le.transform(df_work[col].astype(str))

            missing = [f for f in self.selected_features if f not in df_work.columns]
            if missing:
                raise ValueError(f"Missing columns in data: {missing}")

            X = df_work[self.selected_features].values.astype(float)
            if self.scaler:
                X = self.scaler.transform(X)

            preds = self.trained_model.predict(X)

            if self.label_encoder:
                preds_labels = self.label_encoder.inverse_transform(
                    np.clip(preds.round().astype(int), 0, len(self.label_encoder.classes_) - 1)
                )
                pred_col = preds_labels
            else:
                pred_col = preds

            result_df = source_df.copy()
            result_df["Predicted"] = pred_col

            self._populate_prediction_table(result_df)
            self.export_pred_btn.setEnabled(True)
            self.status_label.setText(f"Predictions generated for {len(preds)} rows")
            self._result_df_export = result_df

        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", str(e))

    def _populate_prediction_table(self, df):
        self.prediction_table.clear()
        cols = list(df.columns)
        self.prediction_table.setColumnCount(len(cols))
        self.prediction_table.setRowCount(min(len(df), 1000))
        self.prediction_table.setHorizontalHeaderLabels(cols)

        pred_col_idx = cols.index("Predicted")
        for i, row in enumerate(df.head(1000).itertuples(index=False)):
            for j, val in enumerate(row):
                item = QTableWidgetItem(str(round(val, 6)) if isinstance(val, float) else str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if j == pred_col_idx:
                    item.setForeground(QColor(COLORS["accent_light"]))
                self.prediction_table.setItem(i, j, item)

    def _export_predictions(self):
        if not hasattr(self, "_result_df_export"):
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Predictions", "predictions.csv", "CSV (*.csv);;Excel (*.xlsx)")
        if path:
            if path.endswith(".xlsx"):
                self._result_df_export.to_excel(path, index=False)
            else:
                self._result_df_export.to_csv(path, index=False)
            self.status_label.setText(f"Predictions exported to {path}")


# ── Entry Point ────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Regression Studio")
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg_dark"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["bg_medium"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["bg_light"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["bg_light"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)

    window = RegressionStudio()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
