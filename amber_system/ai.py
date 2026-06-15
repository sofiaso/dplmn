"""AI/ML analysis helpers for amber deposit exploration-well datasets.

This module provides four independent analysis tasks that together form the
complete AI pipeline for amber deposit analysis:

1. **Anomaly detection** — IsolationForest identifies wells with unusual
   combinations of depths, content, or spatial position.  A robust z-score
   method serves as a deterministic fallback when scikit-learn is absent.

2. **Clustering** — KMeans groups wells with similar spatial and geological
   characteristics using StandardScaler-normalised features.

3. **Prospectivity classification** — RandomForestClassifier predicts
   ``prospectivity_class`` (low / medium / high) from geological measurements.
   A quantile-threshold rule is the fallback.

4. **Amber content regression** — RandomForestRegressor predicts
   ``amber_content_kg_m3`` from geological and spatial features, without
   using the target itself or any derivative of it.

All public functions return ``(enriched_df, metrics_dict)``.
:func:`run_full_ai_pipeline` chains all four tasks in sequence.

Design principles
-----------------
- Every sklearn call is wrapped in a try/except ImportError so the module
  works even when scikit-learn is not installed.
- Feature sets are defined as module-level constants so they are easy to
  inspect and adjust.
- Anomaly explanations are generated without ``iterrows`` to avoid the
  per-row Python overhead on large datasets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature-set constants
# ---------------------------------------------------------------------------

#: Features used by the IsolationForest anomaly detector.
#: Includes all available measurements and derived quantities so that
#: unusual combinations anywhere in the feature space are detected.
ANOMALY_FEATURES: list[str] = [
    "x", "y",
    "H0", "H1", "H2", "H3",
    "amber_content_kg_m3",
    "rock_density_t_m3",
    "moisture_percent",
    "sand_content_percent",
    "clay_content_percent",
    "silt_content_percent",
    "sample_mass_kg",
    "productive_thickness_m",
    "overburden_thickness_m",
    "underlying_thickness_m",
    "zone_area_m2",
    "overburden_volume_m3",
    "productive_volume_m3",
    "estimated_reserve_kg",
]

# Backward-compatible alias used by early notebooks / tests.
AI_FEATURES = ANOMALY_FEATURES

#: Features for KMeans clustering — spatial coordinates plus geological
#: properties that characterise zone quality.  Absolute depth values (H0-H3)
#: are excluded because they reflect terrain elevation, not deposit quality.
CLUSTERING_FEATURES: list[str] = [
    "x", "y",
    "productive_thickness_m",
    "overburden_thickness_m",
    "amber_content_kg_m3",
    "moisture_percent",
    "sand_content_percent",
    "clay_content_percent",
]

#: Features for prospectivity classification.
#: Includes amber content (a primary determinant of prospectivity) plus
#: all major geological measurements.  Excludes derived reserve columns
#: that would redundantly encode amber content.
CLASSIFICATION_FEATURES: list[str] = [
    "x", "y",
    "H0", "H1", "H2", "H3",
    "productive_thickness_m",
    "overburden_thickness_m",
    "amber_content_kg_m3",
    "sample_mass_kg",
    "moisture_percent",
    "sand_content_percent",
    "clay_content_percent",
    "rock_density_t_m3",
]

#: Features for amber-content regression.
#: Explicitly excludes ``amber_content_kg_m3`` (the target) and
#: ``estimated_reserve_kg`` (derived from the target — leakage).
REGRESSION_FEATURES: list[str] = [
    "x", "y",
    "H0", "H1", "H2", "H3",
    "productive_thickness_m",
    "overburden_thickness_m",
    "underlying_thickness_m",
    "sample_mass_kg",
    "moisture_percent",
    "sand_content_percent",
    "clay_content_percent",
    "silt_content_percent",
    "rock_density_t_m3",
    "zone_area_m2",
]


# ---------------------------------------------------------------------------
# Shared internal helpers
# ---------------------------------------------------------------------------

def _available_features(df: pd.DataFrame, feature_list: list[str]) -> list[str]:
    """Return the subset of *feature_list* that is present and has numeric data.

    Parameters
    ----------
    df:
        Input DataFrame.
    feature_list:
        Candidate feature column names.

    Returns
    -------
    list[str]
        Column names that exist in *df* and contain at least one non-NaN
        numeric value after coercion.
    """
    available = []
    for col in feature_list:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            available.append(col)
    return available


def _feature_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Build a clean numeric feature matrix from *df*.

    Non-numeric values are coerced to NaN and then imputed with the column
    median (or 0 if the column is entirely NaN).

    Parameters
    ----------
    df:
        Input DataFrame.
    features:
        Column names to include.

    Returns
    -------
    pd.DataFrame
        Float DataFrame of shape ``(len(df), len(features))`` with no NaNs.
    """
    matrix = df[features].apply(pd.to_numeric, errors="coerce")
    col_medians = matrix.median(numeric_only=True)
    return matrix.fillna(col_medians).fillna(0.0)


def _robust_scores(matrix: pd.DataFrame) -> pd.Series:
    """Compute a per-row robust outlier score using the median absolute deviation.

    The score for each row is the maximum normalised absolute deviation across
    all features:

        score_i = max_j( |x_ij - median_j| / (1.4826 × MAD_j) )

    The constant 1.4826 makes the MAD a consistent estimator of the standard
    deviation under a normal distribution.  Features with zero MAD are treated
    as uninformative and contribute 0.

    Parameters
    ----------
    matrix:
        Numeric DataFrame (no NaNs expected).

    Returns
    -------
    pd.Series
        Non-negative score per row; higher means more anomalous.
    """
    median = matrix.median()
    mad = (matrix - median).abs().median().replace(0, np.nan)
    robust_z = (
        ((matrix - median).abs() / (1.4826 * mad))
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    return robust_z.max(axis=1)


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Map raw outlier scores to the [0, 1] interval using min-max scaling.

    Parameters
    ----------
    scores:
        Raw score array (all finite values expected).

    Returns
    -------
    np.ndarray
        Scaled scores in [0, 1]; 1 means the most anomalous observation.
    """
    s_min, s_max = scores.min(), scores.max()
    if s_max - s_min < 1e-12:
        return np.full_like(scores, 0.5, dtype=float)
    return (scores - s_min) / (s_max - s_min)


def _prospectivity_classes_rule_based(df: pd.DataFrame) -> pd.Series:
    """Assign prospectivity classes with simple quantile rules.

    Uses ``estimated_reserve_kg`` if available, falling back to
    ``prospectivity_score`` and then ``amber_content_kg_m3``.
    Thresholds are the 25th and 75th percentiles.

    Parameters
    ----------
    df:
        Input DataFrame.

    Returns
    -------
    pd.Series
        String series with values ``'low'``, ``'medium'``, or ``'high'``.
    """
    for col in ("estimated_reserve_kg", "prospectivity_score", "amber_content_kg_m3"):
        if col in df.columns:
            basis = pd.to_numeric(df[col], errors="coerce")
            if basis.notna().any():
                low_thr = float(basis.quantile(0.25))
                high_thr = float(basis.quantile(0.75))
                labels = pd.Series("medium", index=df.index, dtype="object")
                labels[basis <= low_thr] = "low"
                labels[basis >= high_thr] = "high"
                return labels
    return pd.Series("medium", index=df.index, dtype="object")


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------

def _fallback_anomaly_detection(
    matrix: pd.DataFrame,
    contamination: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Detect anomalies with robust z-score when IsolationForest is unavailable.

    Parameters
    ----------
    matrix:
        Clean numeric feature matrix.
    contamination:
        Expected fraction of anomalies in the data.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, str]
        ``(predicted, scores_normalized, method_name)`` where *predicted* is a
        binary array (1 = anomaly) and *scores_normalized* is in [0, 1].
    """
    scores_raw = _robust_scores(matrix).to_numpy()
    threshold = np.quantile(scores_raw, max(0.0, min(1.0, 1.0 - contamination)))
    predicted = (scores_raw >= threshold).astype(int)
    scores_norm = _normalize_scores(scores_raw)
    return predicted, scores_norm, "robust_zscore_fallback"


def _isolation_forest_detection(
    matrix: pd.DataFrame,
    contamination: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Detect anomalies with IsolationForest.

    Falls back to :func:`_fallback_anomaly_detection` if scikit-learn is
    not installed or raises an unexpected error.

    Parameters
    ----------
    matrix:
        Clean numeric feature matrix.
    contamination:
        Expected fraction of anomalies (passed to IsolationForest).
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, str]
        ``(predicted, scores_normalized, method_name)``.
    """
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        return _fallback_anomaly_detection(matrix, contamination)

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100,
    )
    raw_predictions = model.fit_predict(matrix)
    predicted = (raw_predictions == -1).astype(int)

    # decision_function: larger (less negative) = more normal.  Negate so that
    # higher scores always mean more anomalous, then normalize to [0, 1].
    raw_scores = -model.decision_function(matrix)
    scores_norm = _normalize_scores(raw_scores)
    return predicted, scores_norm, "isolation_forest"


def _build_anomaly_explanations(
    matrix: pd.DataFrame,
    features: list[str],
    predicted: np.ndarray,
) -> pd.Series:
    """Generate per-row text explanations for detected anomalies.

    For each row flagged as anomalous the three features with the highest
    robust z-score are identified and their values are reported.  Non-anomalous
    rows receive a fixed short message.

    This implementation is vectorised: the robust z-scores for the entire
    matrix are computed once, and the top-3 features per anomalous row are
    extracted with ``np.argsort``.

    Parameters
    ----------
    matrix:
        Clean numeric feature matrix (same rows as the original DataFrame).
    features:
        Column names corresponding to *matrix* columns.
    predicted:
        Binary anomaly predictions (1 = anomaly), length ``len(matrix)``.

    Returns
    -------
    pd.Series
        String explanations indexed by ``matrix.index``.
    """
    median = matrix.median()
    mad = (matrix - median).abs().median().replace(0, np.nan)
    robust_z = (
        ((matrix - median).abs() / (1.4826 * mad))
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    z_values = robust_z.to_numpy()          # shape (n, n_features)
    features_arr = np.array(features)

    explanations = np.full(len(matrix), "No strong anomaly detected.", dtype=object)

    anomaly_positions = np.where(predicted == 1)[0]
    for pos in anomaly_positions:
        top3_idx = np.argsort(z_values[pos])[::-1][:3]
        top_features = features_arr[top3_idx]
        if float(z_values[pos, top3_idx[0]]) == 0.0:
            explanations[pos] = "Record differs weakly from the central dataset profile."
            continue
        parts = []
        for feat in top_features:
            val = matrix.iloc[pos][feat]
            parts.append(f"{feat}={val:.4g}")
        explanations[pos] = f"Most unusual feature values: {', '.join(parts)}."

    return pd.Series(explanations, index=matrix.index)


def evaluate_against_labels(df: pd.DataFrame) -> dict[str, float] | None:
    """Compute confusion-matrix metrics comparing predictions to synthetic labels.

    Returns ``None`` when either ``is_anomaly`` (true labels) or
    ``predicted_anomaly`` (model output) is absent from *df*.

    Parameters
    ----------
    df:
        DataFrame that should contain both ``is_anomaly`` and
        ``predicted_anomaly`` columns.

    Returns
    -------
    dict[str, float] | None
        Dictionary with keys ``tp``, ``fp``, ``fn``, ``tn``, ``precision``,
        ``recall``; or ``None`` if evaluation is not possible.
    """
    if "is_anomaly" not in df.columns or "predicted_anomaly" not in df.columns:
        return None

    truth = pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int)
    pred = pd.to_numeric(df["predicted_anomaly"], errors="coerce").fillna(0).astype(int)

    tp = int(((truth == 1) & (pred == 1)).sum())
    fp = int(((truth == 0) & (pred == 1)).sum())
    fn = int(((truth == 1) & (pred == 0)).sum())
    tn = int(((truth == 0) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def analyze_anomalies(
    df: pd.DataFrame,
    *,
    contamination: float | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, float] | None]:
    """Detect anomalous wells with IsolationForest and add a rule-based prospectivity label.

    The contamination rate is derived automatically from the ``is_anomaly``
    column when present; otherwise it defaults to 0.05.

    Added columns
    -------------
    - ``predicted_anomaly``         : int (1 = anomaly, 0 = normal).
    - ``anomaly_score``             : float in [0, 1], higher = more anomalous.
    - ``anomaly_method``            : str, algorithm used.
    - ``anomaly_explanation``       : str, human-readable description.
    - ``prospectivity_class_rule_based`` : str, quantile-threshold class label.

    Parameters
    ----------
    df:
        Processed DataFrame (output of :func:`reserves.calculate_reserves`).
    contamination:
        Expected fraction of anomalous wells.  When ``None``, derived from
        the ``is_anomaly`` column if present, else defaults to 0.05.
    random_state:
        Random seed forwarded to IsolationForest.

    Returns
    -------
    tuple[pd.DataFrame, dict | None]
        Enriched DataFrame and evaluation metrics dict (or ``None`` if
        ``is_anomaly`` labels are absent).
    """
    result = df.copy()
    features = _available_features(result, ANOMALY_FEATURES)

    if not features:
        result["predicted_anomaly"] = 0
        result["anomaly_score"] = 0.0
        result["anomaly_method"] = "skipped"
        result["anomaly_explanation"] = "No numeric features available for anomaly analysis."
        result["prospectivity_class_rule_based"] = "medium"
        return result, evaluate_against_labels(result)

    matrix = _feature_matrix(result, features)

    if contamination is None:
        if "is_anomaly" in result.columns:
            labeled_rate = float(
                pd.to_numeric(result["is_anomaly"], errors="coerce").fillna(0).mean()
            )
            contamination = max(0.01, min(0.20, labeled_rate if labeled_rate > 0 else 0.05))
        else:
            contamination = 0.05

    predicted, scores_norm, method = _isolation_forest_detection(
        matrix, contamination, random_state
    )

    result["predicted_anomaly"] = predicted
    result["anomaly_score"] = np.round(scores_norm, 6)
    result["anomaly_method"] = method
    result["anomaly_explanation"] = _build_anomaly_explanations(matrix, features, predicted)
    result["prospectivity_class_rule_based"] = _prospectivity_classes_rule_based(result)

    return result, evaluate_against_labels(result)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def run_clustering(
    df: pd.DataFrame,
    *,
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Cluster wells by spatial and geological similarity using KMeans.

    Features are standardised with ``StandardScaler`` before clustering so
    that coordinate values (metres) do not dominate over percentage features.
    The optimal number of clusters is validated against the available data:
    if *n_clusters* exceeds ``len(df) - 1``, it is reduced automatically.

    The silhouette score is reported when at least 2 clusters are formed and
    at least ``n_clusters + 1`` wells are available.  Values close to 1
    indicate well-separated clusters; values near 0 indicate overlapping
    clusters.

    Added columns
    -------------
    - ``cluster_id`` : int, zero-based cluster assignment.

    Parameters
    ----------
    df:
        DataFrame with CLUSTERING_FEATURES columns (or a subset thereof).
    n_clusters:
        Target number of clusters.
    random_state:
        Random seed for KMeans initialisation.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Enriched DataFrame and metrics dict with keys:
        ``method``, ``n_clusters``, ``cluster_sizes``,
        ``inertia``, ``silhouette_score``.
    """
    result = df.copy()
    features = _available_features(result, CLUSTERING_FEATURES)

    if len(features) < 2:
        result["cluster_id"] = 0
        return result, {
            "method": "skipped",
            "note": "Insufficient features available for clustering.",
            "n_clusters": 1,
        }

    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        result["cluster_id"] = 0
        return result, {
            "method": "fallback_single_cluster",
            "note": "KMeans requires scikit-learn. All wells assigned to cluster 0.",
            "n_clusters": 1,
        }

    matrix = _feature_matrix(result, features)
    X_scaled = StandardScaler().fit_transform(matrix)

    effective_k = max(1, min(n_clusters, len(df) - 1))
    model = KMeans(n_clusters=effective_k, random_state=random_state, n_init=10)
    labels = model.fit_predict(X_scaled)

    sil_score: float | None = None
    if effective_k > 1 and len(df) > effective_k:
        try:
            sil_score = float(silhouette_score(X_scaled, labels))
        except Exception:
            pass

    cluster_sizes = {
        int(k): int(v)
        for k, v in pd.Series(labels).value_counts().sort_index().items()
    }

    result["cluster_id"] = labels
    return result, {
        "method": "kmeans",
        "n_clusters": int(effective_k),
        "cluster_sizes": cluster_sizes,
        "inertia": float(model.inertia_),
        "silhouette_score": sil_score,
    }


# ---------------------------------------------------------------------------
# Prospectivity classification
# ---------------------------------------------------------------------------

def train_prospectivity_classifier(
    df: pd.DataFrame,
    *,
    random_state: int = 42,
    test_size: float = 0.25,
) -> tuple[pd.DataFrame, dict]:
    """Train a RandomForestClassifier to predict prospectivity class.

    The classifier uses ``CLASSIFICATION_FEATURES`` and targets the
    ``prospectivity_class`` column (values: ``'low'``, ``'medium'``,
    ``'high'``).  When the target column is absent (e.g. real uploaded data
    without labels), a quantile-rule fallback is used instead.

    With a 75/25 stratified split the reported accuracy, precision, recall
    and F1-macro are *test-set* metrics.  For datasets with fewer than 20
    samples, the model is trained and evaluated on the full dataset (metrics
    will be optimistic).

    Added columns
    -------------
    - ``prospectivity_class_predicted`` : str, RandomForest prediction for
      every row in *df* (trained on the training subset).

    Parameters
    ----------
    df:
        DataFrame with CLASSIFICATION_FEATURES and ``prospectivity_class``.
    random_state:
        Random seed for the classifier and the train/test split.
    test_size:
        Fraction of data held out for evaluation (default: 0.25).

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Enriched DataFrame and metrics dict with keys:
        ``method``, ``accuracy``, ``precision_macro``, ``recall_macro``,
        ``f1_macro``, ``classification_report``, ``feature_importances``.
    """
    result = df.copy()
    target = "prospectivity_class"

    if target not in result.columns:
        result["prospectivity_class_predicted"] = _prospectivity_classes_rule_based(result)
        return result, {
            "method": "rule_based_fallback",
            "note": (
                f"Column '{target}' not found. "
                "Using quantile-threshold rules instead of a trained model."
            ),
        }

    features = _available_features(result, CLASSIFICATION_FEATURES)
    if len(features) < 2:
        result["prospectivity_class_predicted"] = _prospectivity_classes_rule_based(result)
        return result, {
            "method": "rule_based_fallback",
            "note": "Insufficient numeric features for classification.",
        }

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            f1_score,
            precision_score,
            recall_score,
        )
        from sklearn.model_selection import train_test_split
    except ImportError:
        result["prospectivity_class_predicted"] = _prospectivity_classes_rule_based(result)
        return result, {
            "method": "rule_based_fallback",
            "note": "RandomForestClassifier requires scikit-learn.",
        }

    matrix = _feature_matrix(result, features)
    y = result[target].fillna("medium").astype(str)

    train_on_all = len(df) < 20 or y.nunique() < 2

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
        class_weight="balanced",
    )

    if train_on_all:
        model.fit(matrix, y)
        y_pred_test = model.predict(matrix)
        y_test = y
        note = "Trained and evaluated on the full dataset (too few samples for a split)."
    else:
        class_counts = y.value_counts()
        can_stratify = (class_counts >= 2).all()
        X_train, X_test, y_train, y_test = train_test_split(
            matrix,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if can_stratify else None,
        )
        model.fit(X_train, y_train)
        y_pred_test = model.predict(X_test)
        note = f"Train/test split: {1 - test_size:.0%} / {test_size:.0%}."

    predictions_all = model.predict(matrix)
    result["prospectivity_class_predicted"] = predictions_all

    labels_order = ["low", "medium", "high"]
    importances = dict(
        sorted(
            zip(features, model.feature_importances_.tolist()),
            key=lambda kv: -kv[1],
        )[:8]
    )

    return result, {
        "method": "random_forest",
        "n_estimators": 100,
        "test_size": test_size,
        "note": note,
        "accuracy": float(accuracy_score(y_test, y_pred_test)),
        "precision_macro": float(
            precision_score(y_test, y_pred_test, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, y_pred_test, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, y_pred_test, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_test, y_pred_test, labels=labels_order, zero_division=0
        ),
        "feature_importances": importances,
    }


# ---------------------------------------------------------------------------
# Amber content regression
# ---------------------------------------------------------------------------

def train_amber_content_regressor(
    df: pd.DataFrame,
    *,
    random_state: int = 42,
    test_size: float = 0.25,
) -> tuple[pd.DataFrame, dict]:
    """Train a RandomForestRegressor to predict amber content.

    Uses ``REGRESSION_FEATURES``, which explicitly excludes
    ``amber_content_kg_m3`` (the target) and ``estimated_reserve_kg``
    (a direct derivative of the target) to prevent data leakage.

    Reports MAE, RMSE and R² on the held-out test set.  For very small
    datasets (< 20 rows) the model is trained and evaluated on the full
    dataset.

    Added columns
    -------------
    - ``amber_content_predicted_kg_m3`` : float, model predictions for every row.

    Parameters
    ----------
    df:
        DataFrame with REGRESSION_FEATURES and ``amber_content_kg_m3``.
    random_state:
        Random seed for the regressor and the train/test split.
    test_size:
        Fraction of data held out for evaluation (default: 0.25).

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Enriched DataFrame and metrics dict with keys:
        ``method``, ``MAE``, ``RMSE``, ``R2``, ``feature_importances``,
        ``y_test``, ``y_pred``.
    """
    result = df.copy()
    target = "amber_content_kg_m3"

    if target not in result.columns:
        return result, {
            "method": "skipped",
            "note": f"Column '{target}' not found. Regression skipped.",
        }

    features = _available_features(result, REGRESSION_FEATURES)
    if len(features) < 2:
        return result, {
            "method": "skipped",
            "note": "Insufficient numeric features for regression.",
        }

    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        from sklearn.model_selection import train_test_split
    except ImportError:
        mean_val = float(
            pd.to_numeric(result[target], errors="coerce").mean(skipna=True)
        )
        result["amber_content_predicted_kg_m3"] = round(mean_val, 4)
        return result, {
            "method": "fallback_mean_prediction",
            "note": "RandomForestRegressor requires scikit-learn. Using mean value instead.",
        }

    matrix = _feature_matrix(result, features)
    y = pd.to_numeric(result[target], errors="coerce")
    col_median = float(y.median(skipna=True)) if y.notna().any() else 0.0
    y = y.fillna(col_median)

    train_on_all = len(df) < 20

    model = RandomForestRegressor(n_estimators=100, random_state=random_state)

    if train_on_all:
        model.fit(matrix, y)
        y_pred_test = model.predict(matrix)
        y_test = y
        note = "Trained and evaluated on the full dataset (too few samples for a split)."
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            matrix, y, test_size=test_size, random_state=random_state
        )
        model.fit(X_train, y_train)
        y_pred_test = model.predict(X_test)
        note = f"Train/test split: {1 - test_size:.0%} / {test_size:.0%}."

    predictions_all = model.predict(matrix)
    result["amber_content_predicted_kg_m3"] = np.round(predictions_all, 4)

    importances = dict(
        sorted(
            zip(features, model.feature_importances_.tolist()),
            key=lambda kv: -kv[1],
        )[:8]
    )

    mae = float(mean_absolute_error(y_test, y_pred_test))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
    r2 = float(r2_score(y_test, y_pred_test))

    return result, {
        "method": "random_forest",
        "n_estimators": 100,
        "test_size": test_size,
        "note": note,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "feature_importances": importances,
        "y_test": y_test.tolist(),
        "y_pred": y_pred_test.tolist(),
    }


# ---------------------------------------------------------------------------
# Full pipeline convenience function
# ---------------------------------------------------------------------------

def run_full_ai_pipeline(
    df: pd.DataFrame,
    *,
    n_clusters: int = 3,
    contamination: float | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Run all four AI tasks in sequence and return combined results.

    The four tasks are applied in this order:

    1. :func:`analyze_anomalies`             — adds anomaly columns.
    2. :func:`run_clustering`                — adds ``cluster_id``.
    3. :func:`train_prospectivity_classifier`— adds ``prospectivity_class_predicted``.
    4. :func:`train_amber_content_regressor` — adds ``amber_content_predicted_kg_m3``.

    Each task receives the DataFrame enriched by the previous task so that
    calculated columns (e.g. ``predicted_anomaly``, ``cluster_id``) are
    available to later tasks if needed.

    Parameters
    ----------
    df:
        Processed DataFrame from :func:`reserves.calculate_reserves`.
    n_clusters:
        Number of KMeans clusters (forwarded to :func:`run_clustering`).
    contamination:
        IsolationForest contamination rate (forwarded to
        :func:`analyze_anomalies`; ``None`` = auto-detect).
    random_state:
        Global random seed forwarded to every stochastic step.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        - Enriched DataFrame with all AI columns added.
        - Metrics dict with keys ``anomaly_detection``, ``clustering``,
          ``classification``, ``regression``.  Each value is itself a dict
          returned by the corresponding task function.
    """
    result, anomaly_metrics = analyze_anomalies(
        df, contamination=contamination, random_state=random_state
    )
    result, cluster_metrics = run_clustering(
        result, n_clusters=n_clusters, random_state=random_state
    )
    result, class_metrics = train_prospectivity_classifier(
        result, random_state=random_state
    )
    result, reg_metrics = train_amber_content_regressor(
        result, random_state=random_state
    )

    return result, {
        "anomaly_detection": anomaly_metrics,
        "clustering": cluster_metrics,
        "classification": class_metrics,
        "regression": reg_metrics,
    }
