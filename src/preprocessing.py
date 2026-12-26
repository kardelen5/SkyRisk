import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COL = "Aircraft Damage"

LEAKAGE_COLS = [
    "Radome Damage", "Windshield Damage", "Nose Damage",
    "Engine1 Damage", "Engine2 Damage", "Engine3 Damage", "Engine4 Damage",
    "Propeller Damage", "Wing or Rotor Damage", "Fuselage Damage",
    "Landing Gear Damage", "Tail Damage", "Lights Damage", "Other Damage",
    "Flight Impact", "Fatalities", "Injuries",
]
ID_COLS = ["Record ID", "Operator ID", "Airport ID", "Species ID"]
DROP_COLS = LEAKAGE_COLS + ID_COLS

STRIKE_COLS = [
    "Radome Strike", "Windshield Strike", "Nose Strike",
    "Engine1 Strike", "Engine2 Strike", "Engine3 Strike", "Engine4 Strike",
    "Propeller Strike", "Wing or Rotor Strike", "Fuselage Strike",
    "Landing Gear Strike", "Tail Strike", "Lights Strike", "Other Strike",
]

SKEWED_NUM_COLS = ["Height", "Speed", "Distance"]
OTHER_NUM_COLS = [
    "Engines", "Aircraft Mass", "Incident Year",
    "Species_Qty_Ord", "Total_Parts_Struck", "Month_Sin", "Month_Cos",
]
BINARY_COLS = STRIKE_COLS + ["Engine Ingested", "Any_Engine_Strike", "Is_Unknown_Species", "Is_Airborne"]

CAT_COLS = [
    "Operator", "Aircraft", "Aircraft Type", "Aircraft Make", "Aircraft Model",
    "Engine Make", "Engine Model", "Engine Type",
    "Engine1 Position", "Engine2 Position", "Engine3 Position", "Engine4 Position",
    "Airport", "State", "FAA Region", "Warning Issued",
    "Flight Phase", "Visibility", "Precipitation", "Species Name",
]


def load_train_test(data_path="../data/database.csv", splits_dir="../outputs/splits"):
    """Kilitli eğitim/test indeksleriyle veriyi yükler ve sızıntı/ID sütunlarını çıkarır."""
    df = pd.read_csv(data_path, low_memory=False)
    train_idx = np.load(f"{splits_dir}/train_idx.npy")
    test_idx = np.load(f"{splits_dir}/test_idx.npy")

    X = df.drop(columns=DROP_COLS + [TARGET_COL])
    y = df[TARGET_COL].astype(int)

    return (
        X.loc[train_idx].reset_index(drop=True),
        X.loc[test_idx].reset_index(drop=True),
        y.loc[train_idx].reset_index(drop=True),
        y.loc[test_idx].reset_index(drop=True),
    )


class FAAFeatureEngineer(BaseEstimator, TransformerMixin):
    """Yalnızca eğitim verisinden (fit) eşik öğrenerek temizleme ve öznitelik türetme yapar."""

    def __init__(self, clip_quantile=0.995):
        self.clip_quantile = clip_quantile

    def fit(self, X, y=None):
        self.upper_bounds_ = {}
        for col in SKEWED_NUM_COLS:
            vals = pd.to_numeric(X[col], errors="coerce").dropna()
            vals = vals[vals >= 0]
            self.upper_bounds_[col] = float(vals.quantile(self.clip_quantile)) if len(vals) else np.inf
        return self

    def transform(self, X):
        df = X.copy()

        for col in SKEWED_NUM_COLS:
            s = pd.to_numeric(df[col], errors="coerce")
            df[col] = s.clip(lower=0.0, upper=self.upper_bounds_[col])

        df["Warning Issued"] = (
            df["Warning Issued"]
            .astype("object")
            .apply(lambda v: v.strip().upper() if isinstance(v, str) else np.nan)
        )

        qty_map = {"1": 1.0, "2-10": 2.0, "11-100": 3.0, "Over 100": 4.0}
        df["Species_Qty_Ord"] = df["Species Quantity"].map(qty_map)

        df["Total_Parts_Struck"] = df[STRIKE_COLS].fillna(0).sum(axis=1)
        eng_strikes = ["Engine1 Strike", "Engine2 Strike", "Engine3 Strike", "Engine4 Strike"]
        df["Any_Engine_Strike"] = (df[eng_strikes].fillna(0).sum(axis=1) > 0).astype(int)

        month = pd.to_numeric(df["Incident Month"], errors="coerce").fillna(6)
        df["Month_Sin"] = np.sin(2 * np.pi * month / 12.0)
        df["Month_Cos"] = np.cos(2 * np.pi * month / 12.0)

        df["Is_Unknown_Species"] = (
            df["Species Name"].fillna("").astype(str).str.upper().str.contains("UNKNOWN").astype(int)
        )
        df["Is_Airborne"] = (df["Height"].fillna(0) > 0).astype(int)

        for col in CAT_COLS:
            df[col] = df[col].where(df[col].notna(), "Missing").astype(str).str.strip()

        return df


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Eğitim katmanında min_freq altındaki nadir kategorileri 'Other' altında toplar."""

    def __init__(self, min_freq=100):
        self.min_freq = min_freq

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.frequent_cats_ = {}
        for col in X_df.columns:
            counts = X_df[col].value_counts()
            keep = set(counts[counts >= self.min_freq].index)
            keep.add("Missing")
            self.frequent_cats_[col] = keep
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col in X_df.columns:
            allowed = self.frequent_cats_[col]
            X_df[col] = X_df[col].where(X_df[col].isin(allowed), "Other")
        return X_df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(min_cat_freq=100, dense_output=False):
    """
    Tüm modellerde ortak kullanılacak sıfır sızıntılı ön işleme Pipeline'ı.
    HistGradientBoosting gibi yoğun matris isteyen modeller için dense_output=True verilebilir.
    """
    skewed_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])

    other_num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])

    bin_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
    ])

    cat_pipe = Pipeline([
        ("rare", RareCategoryGrouper(min_freq=min_cat_freq)),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output)),
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("skewed_num", skewed_pipe, SKEWED_NUM_COLS),
            ("other_num", other_num_pipe, OTHER_NUM_COLS),
            ("binary", bin_pipe, BINARY_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("engineer", FAAFeatureEngineer(clip_quantile=0.995)),
        ("columns", col_transformer),
    ])
