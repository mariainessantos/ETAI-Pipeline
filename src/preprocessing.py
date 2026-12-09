"""
Preprocessing: rule-based cleaning, training-only de-duplication, the feature/target split,
the leak-safe preprocessor and the development/test split.

`clean_dataset` and `split_features_target` learn nothing from the data, so they are safe on
any rows, including label-free data to predict. Everything learned from data (imputation,
encoding, scaling) lives in `build_preprocessor`, inside the model Pipeline.

"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler, MinMaxScaler, RobustScaler,
)
from category_encoders import CountEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies a dict of {column: {"min": ..., "max": ...}} domain rules (either bound is
    optional) and converts violations to NaN **in place** on `df`. An "impossible but
    not missing" value (an age of -3, a COMPAS decile score of 15) counts as missing
    once this runs -- `.isna()` alone would never have caught it.

    Returns a small report: how many violations were found per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def _canonicalize_categories(df: pd.DataFrame, columns_and_maps: dict, placeholder_tokens: set) -> pd.DataFrame:
    out = df.copy()
    for col, mapping in columns_and_maps.items():
        if col not in out.columns:
            continue
        cleaned = out[col].astype(str).str.strip()
        lowered = cleaned.str.lower()
        out[col] = lowered.map(mapping).fillna(cleaned)
        out.loc[out[col].astype(str).str.strip().isin(placeholder_tokens), col] = np.nan
    return out


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """
    Applies the week 3 diagnosis: category cleanup, domain-rule/placeholder -> NaN
    conversion, and redundant-column removal. Target-agnostic -- safe to call on
    label-free inference data, since none of this depends on a target column.

    Row-preserving (week 4): every input row comes out, in the same order. Removing
    duplicate rows is a *training-only* decision and lives in `drop_duplicate_rows()` --
    at prediction time every row needs a prediction (a Kaggle submission needs one per id).
    """
    out = df.copy()
    placeholder_tokens = set(diagnostics_config.get("placeholder_tokens", []))

    # numeric columns that load as text purely because of a placeholder token
    for col in diagnostics_config.get("numeric_text_columns", []):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col].replace(list(placeholder_tokens), np.nan), errors="coerce")

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))

    out = _canonicalize_categories(out, diagnostics_config.get("canonical_categories", {}), placeholder_tokens)

    columns_to_drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    out = out.drop(columns=columns_to_drop)

    return out

def add_engineered_features(df):
    """Create deterministic features from existing offense-history columns."""
    out = df.copy()

    juvenile_cols = [
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
    ]
    available_juvenile_cols = [
        col for col in juvenile_cols if col in out.columns
    ]

    # total juvenile offenses
    if len(available_juvenile_cols) == len(juvenile_cols):
        out["juvenile_total_count"] = out[juvenile_cols].sum(
            axis=1, min_count=len(juvenile_cols)
        )

    # both juvenile-offense history and prior offenses.
    if (
        "priors_count" in out.columns
        and len(available_juvenile_cols) == len(juvenile_cols)
    ):
        priors = pd.to_numeric(out["priors_count"], errors="coerce")
        juvenile_known = out[juvenile_cols].notna().all(axis=1)
        priors_known = priors.notna()
        known = juvenile_known & priors_known

        overlap = pd.Series(np.nan, index=out.index, dtype=float)
        juvenile_history = out[juvenile_cols].gt(0).any(axis=1)

        overlap.loc[known] = (
            (priors.loc[known] > 0)
            & juvenile_history.loc[known]
        ).astype(int)

        out["prior_juvenile_overlap"] = overlap

    return out

def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    TRAINING DATA ONLY (week 4). Drops exact duplicate rows and repeated ids (keeping
    the first), so the same person can't be counted twice -- or land in both the
    development and the locked test set. Must run *before* `split_dev_test()`.

    Never call this on data you're predicting for: every row there needs a prediction.
    """
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out


def add_missingness_indicators(df: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """Adds a `<col>_was_missing` flag for each MNAR-diagnosed column, before that
    column gets imputed -- so a model can still see the pattern even though the fill
    value itself (median/mode) can't carry it. Target-agnostic."""
    out = df.copy()
    for col in mnar_indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def split_features_target(
    df: pd.DataFrame,
    data_config: dict,
    mnar_indicator_sources: list,
    id_column: str = None
):
    """
    Returns (X, y, extras). `y` is `None` and `extras` has no target column when called
    on label-free inference data -- nothing downstream requires the target to be present.
    """
    target = data_config["target"]
    sensitive_attr = data_config["sensitive_attr"]
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources)
    y = df[target] if target in df.columns else None

    extras_cols = [
    c for c in [sensitive_attr, "score_text", id_column]
    if c and c in df.columns]

    extras = df[extras_cols].copy() if extras_cols else None

    always_drop = set(drop_columns) | {target, sensitive_attr}
    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]
    return X, y, extras


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed)),
}

_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),

    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),

    "knn": lambda cfg, seed: KNNImputer(
        n_neighbors=cfg.get("n_neighbors", 5)
    ),

    "iterative": lambda cfg, seed: IterativeImputer(
        max_iter=cfg.get("max_iter", 10),
        random_state=seed
    ),

    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=cfg.get("n_estimators", 50),
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1
        ),
        max_iter=cfg.get("max_iter", 10),
        random_state=seed
    ),
}


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Builds the unfitted ColumnTransformer described by preprocessing_config.
    Scaling and imputation for numeric columns, imputation and encoding
    for categorical columns, and missingness flags passed through.
    """

    imputation = preprocessing_config.get("imputation", {})

    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory

    encoder = _ENCODERS[preprocessing_config["encoder"]](
        preprocessing_config.get("random_state")
    )

    numeric_strategy = imputation.get("numeric_strategy", "median")

    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(
            f"Unknown numeric_strategy: {numeric_strategy}. "
            f"Options: {list(_NUMERIC_IMPUTERS)}"
        )

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        (
            "impute",
            _NUMERIC_IMPUTERS[numeric_strategy](
                imputation,
                preprocessing_config.get("random_state")
            )
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "impute",
            SimpleImputer(
                strategy=imputation.get(
                    "categorical_strategy", "most_frequent"
                )
            )
        ),
        ("encode", encoder),
    ])

    indicator_cols = [
        f"{c}_was_missing"
        for c in preprocessing_config.get(
            "mnar_indicator_sources", []
        )
    ]

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            preprocessing_config["numeric_features"]
        ),
        (
            "categorical",
            categorical_pipeline,
            preprocessing_config["categorical_features"]
        ),
        ("indicators", "passthrough", indicator_cols),
    ])


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Appends one column, `anomaly_score`, to the preprocessed features:
    how unusual each row is compared with the training rows (higher = more unusual).

    Supported methods:
    - isolation_forest
    - lof

    The detector is fitted on training rows only and then scores new rows.
    """

    def __init__(self, method: str = "isolation_forest",
                 n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(
                random_state=self.random_state
            )
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(
                n_neighbors=self.n_neighbors,
                novelty=True
            )
        else:
            raise ValueError(
                f"Unknown anomaly method: {self.method}. "
                "Options: isolation_forest, lof"
            )

        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores its training rows."""
        self.fit(X)

        if self.method == "lof":
            scores = -self.detector_.negative_outlier_factor_
            return np.column_stack([X, scores])

        return self.transform(X)

    def transform(self, X):
        scores = -self.detector_.score_samples(X)
        return np.column_stack([X, scores])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [
                f"x{i}" for i in range(self.n_features_in_)
            ]

        return np.append(
            np.asarray(input_features, dtype=object),
            "anomaly_score"
        )

def split_dev_test(X, y, extras, test_size: float, random_state: int):
    """
    Sets the final test set aside (week 4 -- replaces week 2/3's `split_train_test`).

    Stratified split of X, y and the extras frame (race/score_text, kept for the fairness
    report) together, so all three stay row-aligned. Returns a *development* set and a
    *locked test set*:
      - development set: everything we're allowed to learn from and compare models on.
        Cross-validation (src/evaluate.py) splits it again into train/validation folds.
      - locked test set: never used to fit, tune, compare or choose anything. Its size and seed live in config.yaml's `test_set` section and are never changed after today.
    """
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = train_test_split(
        X, y, extras, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, X_test, y_dev, y_test, extras_dev, extras_test