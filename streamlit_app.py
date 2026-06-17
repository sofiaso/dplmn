"""Streamlit dashboard for the AI-assisted amber deposit analysis prototype.

Layout
------
Sidebar     — data source selection, deposit dimensions, grid and AI parameters.
Tab 1 Data  — raw input table with column statistics.
Tab 2 Valid — validation issues (critical / warning).
Tab 3 Calc  — BURSHTIN reserve summary (V0, V1, M) + influence-zone map.
Tab 4 AI    — four sub-tabs: anomaly detection, clustering,
              prospectivity classification, amber content regression.
Tab 5 Viz   — spatial scatter maps and distribution histograms.
Tab 6 Report— downloadable Markdown report.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Path bootstrap — allow imports from src/ and project root
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from amber_system.ai import run_full_ai_pipeline
from amber_system.report import build_markdown_report
from amber_system.reserves import calculate_reserves, reserve_summary, zone_assignment_map
from amber_system.validation import validate_dataframe
from generator import generate_amber_input_dataset

try:
    import plotly.express as px
    import plotly.graph_objects as go
    _PLOTLY = True
except ImportError:  # pragma: no cover
    px = None
    go = None
    _PLOTLY = False


# ---------------------------------------------------------------------------
# Cached pipeline steps
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _cached_generate(n: int, seed: int, width: float, height: float, anomaly_rate: float) -> pd.DataFrame:
    """Prepare a modeled demonstration well dataset and cache it by parameter values."""
    return generate_amber_input_dataset(
        n=n, seed=seed, width=width, height=height, anomaly_rate=anomaly_rate
    )


@st.cache_data(show_spinner=False)
def _cached_validate(df: pd.DataFrame, width: float, height: float) -> pd.DataFrame:
    """Cache the validation step keyed on data content and deposit dimensions."""
    return validate_dataframe(df, width=width, height=height)


@st.cache_data(show_spinner=False)
def _cached_reserves(
    df: pd.DataFrame, width: float, height: float, grid_resolution: int
) -> pd.DataFrame:
    """Cache reserve calculations keyed on data content and grid settings."""
    return calculate_reserves(df, width=width, height=height, grid_resolution=grid_resolution)


@st.cache_data(show_spinner=False)
def _cached_ai(
    df: pd.DataFrame, n_clusters: int, random_state: int
) -> tuple[pd.DataFrame, dict]:
    """Cache the full four-task AI pipeline keyed on data content and parameters."""
    return run_full_ai_pipeline(df, n_clusters=n_clusters, random_state=random_state)


@st.cache_data(show_spinner=False)
def _cached_zone_map(
    df: pd.DataFrame, width: float, height: float, grid_resolution: int
) -> dict:
    """Cache the visualisation zone-assignment grid."""
    return zone_assignment_map(df, width=width, height=height, grid_resolution=grid_resolution)


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def _read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Parse an uploaded CSV or Excel file into a DataFrame.

    Parameters
    ----------
    uploaded_file:
        Streamlit ``UploadedFile`` object.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        For unsupported file extensions.
    """
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(uploaded_file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="cp1251")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file format. Please upload a CSV or Excel file.")


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to UTF-8 encoded CSV bytes for download buttons."""
    return df.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _scatter_map(df: pd.DataFrame, color_col: str, title: str) -> None:
    """Render a spatial scatter plot coloured by *color_col*.

    Falls back to a plain table preview when Plotly is not installed.

    Parameters
    ----------
    df:
        DataFrame with at least ``x``, ``y``, and *color_col* columns.
    color_col:
        Column used to colour the markers.
    title:
        Chart title.
    """
    if not _PLOTLY:
        st.warning("Plotly is not installed — showing a table preview instead.")
        preview_cols = [c for c in ["well_id", "x", "y", color_col] if c in df.columns]
        st.dataframe(df[preview_cols].head(50))
        return

    hover_cols = [
        c for c in [
            "well_id", "amber_content_kg_m3", "estimated_reserve_kg",
            "predicted_anomaly", "cluster_id", "prospectivity_class_predicted",
        ]
        if c in df.columns
    ]
    fig = px.scatter(
        df, x="x", y="y", color=color_col,
        hover_data=hover_cols,
        title=title,
    )
    fig.update_layout(yaxis_scaleanchor="x", height=500)
    st.plotly_chart(fig, use_container_width=True)


def _zone_influence_map(
    processed_df: pd.DataFrame,
    zone_info: dict,
    color_attribute: str,
    title: str,
) -> None:
    """Render a colour-coded influence-zone map with well locations overlaid.

    Each grid cell is coloured by the value of *color_attribute* for the
    well that owns that cell.  This visualises the BURSHTIN S_i zone areas.

    Parameters
    ----------
    processed_df:
        Processed DataFrame (must contain *color_attribute*).
    zone_info:
        Dict returned by :func:`reserves.zone_assignment_map`.
    color_attribute:
        Column in *processed_df* used to colour zone cells.
    title:
        Chart title.
    """
    if not _PLOTLY:
        st.info("Plotly is required to render the zone map.")
        return
    if color_attribute not in processed_df.columns:
        st.info(f"Column '{color_attribute}' is not available for zone colouring.")
        return

    grid = zone_info["zone_grid"]                   # shape (R, R), positional indices
    xs_grid = zone_info["xs"]
    ys_grid = zone_info["ys"]

    attribute_values = processed_df[color_attribute].to_numpy()

    xx, yy = np.meshgrid(xs_grid, ys_grid)
    cell_x = xx.ravel()
    cell_y = yy.ravel()
    cell_color = attribute_values[grid.ravel()]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cell_x,
            y=cell_y,
            mode="markers",
            marker=dict(
                color=cell_color,
                colorscale="Viridis",
                size=6,
                opacity=0.6,
                colorbar=dict(title=color_attribute),
            ),
            name="Zone cells",
            hovertemplate=f"{color_attribute}: %{{marker.color:.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=processed_df["x"],
            y=processed_df["y"],
            mode="markers",
            marker=dict(color="red", size=7, symbol="x"),
            name="Wells",
            text=processed_df.get("well_id", pd.Series(range(len(processed_df)))).astype(str),
            hovertemplate="Well %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="x (m)",
        yaxis_title="y (m)",
        yaxis_scaleanchor="x",
        height=520,
    )
    st.plotly_chart(fig, use_container_width=True)


def _feature_importance_bar(importances: dict, title: str) -> None:
    """Render a horizontal bar chart of feature importances.

    Parameters
    ----------
    importances:
        ``{feature_name: importance_score}`` dict (top N features already
        selected by the caller).
    title:
        Chart title.
    """
    if not _PLOTLY or not importances:
        return
    feat_df = pd.DataFrame(
        {"Feature": list(importances.keys()), "Importance": list(importances.values())}
    ).sort_values("Importance")
    fig = px.bar(feat_df, x="Importance", y="Feature", orientation="h", title=title)
    fig.update_layout(height=max(200, len(importances) * 35))
    st.plotly_chart(fig, use_container_width=True)


def _actual_vs_predicted_scatter(
    y_test: list[float], y_pred: list[float], title: str
) -> None:
    """Render an actual-vs-predicted scatter plot for regression evaluation.

    A diagonal reference line (perfect prediction) is included.

    Parameters
    ----------
    y_test:
        True target values (test set).
    y_pred:
        Model predictions (test set).
    title:
        Chart title.
    """
    if not _PLOTLY or not y_test:
        return
    df_plot = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
    fig = px.scatter(
        df_plot, x="Actual", y="Predicted", title=title,
        labels={"Actual": "Actual (kg/m³)", "Predicted": "Predicted (kg/m³)"},
    )
    lo = min(min(y_test), min(y_pred))
    hi = max(max(y_test), max(y_pred))
    fig.add_trace(
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                   line=dict(dash="dash", color="red"), name="Perfect fit")
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point for the Streamlit dashboard.

    The function builds the sidebar, loads or generates data, runs the
    three-stage pipeline (validation → reserves → AI), and renders the
    six-tab layout.
    """
    st.set_page_config(
        page_title="Amber Deposit Analysis",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Amber Deposit Analysis")


    # ------------------------------------------------------------------ sidebar
    with st.sidebar:
        st.header("Configuration")
        mode = st.radio("Dataset source", ["Model demonstration dataset", "Upload CSV / Excel"])

        st.subheader("Deposit dimensions")
        width = st.number_input("Width (m)", min_value=100.0, value=1200.0, step=100.0)
        height = st.number_input("Height (m)", min_value=100.0, value=900.0, step=100.0)

        st.subheader("Calculation")
        grid_resolution = st.slider(
            "Zone grid resolution", min_value=40, max_value=240, value=140, step=20,
            help="Higher values give more accurate zone areas but are slower."
        )

        st.subheader("AI parameters")
        n_clusters = st.slider(
            "KMeans clusters", min_value=2, max_value=8, value=3, step=1
        )
        ai_random_state = st.number_input(
            "AI random seed", min_value=0, value=42, step=1
        )

    # ----------------------------------------------------------------- data loading
    generation_params: dict | None = None
    source_label: str = "modeled demonstration dataset"
    df: pd.DataFrame | None = None

    if mode == "Model demonstration dataset":
        with st.sidebar:
            st.subheader("Generator")
            n_wells = st.number_input(
                "Well count", min_value=10, max_value=800, value=150, step=10
            )
            seed = st.number_input("Random seed", min_value=0, value=42, step=1)
            anomaly_rate = st.slider(
                "Anomaly rate", min_value=0.0, max_value=0.19, value=0.05, step=0.01,
                help="Fraction of wells with controlled anomalies."
            )

        generation_params = {
            "n": int(n_wells),
            "seed": int(seed),
            "width": float(width),
            "height": float(height),
            "anomaly_rate": float(anomaly_rate),
        }
        with st.spinner("Preparing modeled demonstration dataset …"):
            df = _cached_generate(**generation_params)

        st.download_button(
            "⬇ Download modeled CSV",
            _df_to_csv_bytes(df),
             file_name="modeled_wells.csv",
            mime="text/csv",
        )
    else:
        uploaded = st.file_uploader(
            "Upload exploration-well data", type=["csv", "xlsx", "xls"]
        )
        if uploaded is not None:
            try:
                df = _read_uploaded_file(uploaded)
                source_label = f"uploaded: {uploaded.name}"
            except ValueError as exc:
                st.error(str(exc))

    if df is None:
        st.info("Model or upload a dataset to begin the analysis.")
        return

    # ------------------------------------------------------------------ pipeline
    with st.spinner("Running pipeline …"):
        issues = _cached_validate(df, float(width), float(height))
        processed = _cached_reserves(df, float(width), float(height), int(grid_resolution))
        analyzed, ai_results = _cached_ai(processed, int(n_clusters), int(ai_random_state))
        summary = reserve_summary(analyzed)
        zone_info = _cached_zone_map(processed, float(width), float(height), 80)

    # ------------------------------------------------------------------ tabs
    tab_data, tab_valid, tab_calc, tab_ai, tab_viz, tab_report = st.tabs([
        "Data", "Validation", "Reserve Calculation", "AI Analysis", "Visualizations", "Report"
    ])

    # ===== Tab 1 — Data =====================================================
    with tab_data:
        st.subheader("Input data")
        st.dataframe(df, use_container_width=True)
        st.caption(f"{len(df)} wells × {len(df.columns)} columns")

    # ===== Tab 2 — Validation ===============================================
    with tab_valid:
        st.subheader("Validation issues")
        critical = int((issues["severity"] == "critical").sum()) if not issues.empty else 0
        warnings = int((issues["severity"] == "warning").sum()) if not issues.empty else 0
        if critical == 0 and warnings == 0:
            st.success("No validation issues detected.")
        else:
            cols_v = st.columns(2)
            cols_v[0].metric("Critical", critical, delta_color="inverse")
            cols_v[1].metric("Warnings", warnings, delta_color="off")
            st.dataframe(issues, use_container_width=True)

    # ===== Tab 3 — Reserve Calculation ======================================
    with tab_calc:
        st.subheader("Reserve Summary")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Wells", int(summary["well_count"]))
        c2.metric("Zone area m²", f"{summary['total_zone_area_m2']:,.0f}")
        c3.metric("V0 (m³)", f"{summary['total_overburden_volume_m3']:,.0f}")
        c4.metric("V1 (m³)", f"{summary['total_productive_volume_m3']:,.0f}")
        c5.metric("Reserve (kg)", f"{summary['total_estimated_reserve_kg']:,.0f}")

        st.subheader("Influence-zone map — coloured by estimated reserve")
        _zone_influence_map(
            analyzed, zone_info,
            color_attribute="estimated_reserve_kg",
            title="Well Influence Zones (grid nearest-neighbour approximation)",
        )

        st.subheader("Full calculation table")
        st.dataframe(analyzed, use_container_width=True)
        st.download_button(
            "⬇ Download processed CSV",
            _df_to_csv_bytes(analyzed),
            file_name="processed_wells.csv",
            mime="text/csv",
        )

        with st.expander("How the reserve is calculated"):
            st.markdown("#### Step 1 — Layer thicknesses")
            st.latex(r"\text{overburden thickness} = H_0 - H_1")
            st.latex(r"\text{productive thickness} = H_1 - H_2")
            st.markdown(
                "**H₀** is the surface elevation, **H₁** is the top of the amber-bearing layer, "
                "and **H₂** is its base. The difference H₀ − H₁ gives the thickness of rock "
                "sitting above the deposit; H₁ − H₂ gives the thickness of the deposit itself."
            )

            st.markdown("#### Step 2 — Influence-zone area (Sᵢ)")
            st.latex(r"S_i = \text{grid cells assigned to well } i \times \text{cell area (m}^2\text{)}")
            st.markdown(
                "The deposit footprint is divided into a fine grid. Each grid cell is assigned "
                "to the nearest well (Voronoi / nearest-neighbour rule). The total area of a "
                "well's cells is its influence zone **Sᵢ**."
            )

            st.markdown("#### Step 3 — Volumes")
            st.latex(r"V_{0,i} = S_i \times (H_0 - H_1)")
            st.latex(r"V_{1,i} = S_i \times (H_1 - H_2)")
            st.markdown(
                "**V₀** is the overburden volume — the rock that would need to be removed to "
                "reach the amber layer. **V₁** is the productive volume — the actual volume of "
                "amber-bearing sediment within this well's influence zone."
            )

            st.markdown("#### Step 4 — Estimated reserve")
            st.latex(r"M_i = V_{1,i} \times Q_i")
            st.markdown(
                "**Qᵢ** is the amber content of well *i* in kg/m³ (measured from core samples). "
                "Multiplying the productive volume by the amber content gives the estimated "
                "amber mass **Mᵢ** in kilograms for that well's zone."
            )

            st.markdown("#### Deposit total")
            st.latex(r"M_{\text{total}} = \sum_{i} M_i")
            st.markdown(
                "The deposit-wide reserve is the sum of all individual well estimates. "
                "Only wells with positive productive thickness contribute to the total."
            )

    # ===== Tab 4 — AI Analysis ==============================================
    with tab_ai:
        ai_tab1, ai_tab2, ai_tab3, ai_tab4 = st.tabs([
            "Anomaly Detection", "Clustering", "Classification", "Regression"
        ])

        # ---- Anomaly Detection -------------------------------------------
        with ai_tab1:
            st.subheader("Anomaly Detection")
            anom_metrics = ai_results.get("anomaly_detection") or {}
            if anom_metrics:
                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("TP", int(anom_metrics.get("tp", 0)))
                col_b.metric("FP", int(anom_metrics.get("fp", 0)))
                col_c.metric("Precision", f"{anom_metrics.get('precision', 0):.2f}")
                col_d.metric("Recall", f"{anom_metrics.get('recall', 0):.2f}")
                st.caption(
                    "TP/FP/Precision/Recall compare AI predictions against controlled "
                    "model anomaly labels (is_anomaly column). "
                    "IsolationForest detects statistical outliers — not all controlled "
                    "anomalies are statistical outliers, so imperfect overlap is expected. "
                    "TP (True Positives) — wells correctly flagged as anomalous by the model. "
                    "FP (False Positives) — wells flagged as anomalous that are actually normal; "
                    "these represent statistical outliers the model found but that were not marked as control anomalies. "
                    "Precision — of all wells the model flagged, the share that were genuinely anomalous; "
                    "high precision means few false alarms. "
                    "Recall — of all truly anomalous wells, the share the model actually caught; "
                    "high recall means fewer anomalies missed."
                )

            anom_cols = [
                c for c in [
                    "well_id", "predicted_anomaly", "anomaly_score",
                    "anomaly_method", "anomaly_type", "anomaly_explanation",
                ]
                if c in analyzed.columns
            ]
            st.dataframe(
                analyzed.sort_values("anomaly_score", ascending=False)[anom_cols],
                use_container_width=True,
            )

        # ---- Clustering --------------------------------------------------
        with ai_tab2:
            st.subheader("Clustering")
            clust_metrics = ai_results.get("clustering") or {}
            method = clust_metrics.get("method", "unknown")
            if method == "kmeans":
                col_k1, col_k2, col_k3 = st.columns(3)
                col_k1.metric("Clusters", clust_metrics.get("n_clusters", "n/a"))
                col_k2.metric(
                    "Inertia",
                    f"{clust_metrics.get('inertia', 0.0):,.1f}"
                    if clust_metrics.get("inertia") is not None else "n/a"
                )
                sil = clust_metrics.get("silhouette_score")
                col_k3.metric(
                    "Silhouette",
                    f"{sil:.3f}" if sil is not None else "n/a",
                    help="Range [-1, 1]. Higher = better separated clusters.",
                )

                sizes = clust_metrics.get("cluster_sizes", {})
                if sizes:
                    size_df = pd.DataFrame(
                        [{"Cluster": k, "Wells": v} for k, v in sorted(sizes.items())]
                    )
                    st.dataframe(size_df, use_container_width=True)
            else:
                st.info(clust_metrics.get("note", "Clustering result unavailable."))

            if "cluster_id" in analyzed.columns:
                _scatter_map(analyzed, "cluster_id", "Cluster map")

        # ---- Classification ----------------------------------------------
        with ai_tab3:
            st.subheader("Prospectivity Classification")
            clf_metrics = ai_results.get("classification") or {}
            if clf_metrics.get("method") == "random_forest":
                col_c1, col_c2, col_c3, col_c4 = st.columns(4)
                col_c1.metric("Accuracy", f"{clf_metrics.get('accuracy', 0):.3f}")
                col_c2.metric("F1-macro", f"{clf_metrics.get('f1_macro', 0):.3f}")
                col_c3.metric("Precision", f"{clf_metrics.get('precision_macro', 0):.3f}")
                col_c4.metric("Recall", f"{clf_metrics.get('recall_macro', 0):.3f}")

                if clf_metrics.get("note"):
                    st.caption(clf_metrics["note"])

                report_text = clf_metrics.get("classification_report", "")
                if report_text:
                    st.subheader("Classification report")
                    st.code(report_text, language=None)

                _feature_importance_bar(
                    clf_metrics.get("feature_importances", {}),
                    "Top feature importances — prospectivity classifier"
                )
            else:
                note = clf_metrics.get("note", "Classification result unavailable.")
                st.info(note)

            if "prospectivity_class_predicted" in analyzed.columns:
                _scatter_map(
                    analyzed, "prospectivity_class_predicted",
                    "Predicted prospectivity class map"
                )

        # ---- Regression --------------------------------------------------
        with ai_tab4:
            st.subheader("Amber Content Regression")
            reg_metrics = ai_results.get("regression") or {}
            if reg_metrics.get("method") == "random_forest":
                col_r1, col_r2, col_r3 = st.columns(3)
                col_r1.metric("MAE (kg/m³)", f"{reg_metrics.get('MAE', 0):.4f}")
                col_r2.metric("RMSE (kg/m³)", f"{reg_metrics.get('RMSE', 0):.4f}")
                col_r3.metric("R²", f"{reg_metrics.get('R2', 0):.4f}",
                              help="1.0 = perfect prediction. 0.0 = mean baseline.")

                if reg_metrics.get("note"):
                    st.caption(reg_metrics["note"])

                _actual_vs_predicted_scatter(
                    reg_metrics.get("y_test", []),
                    reg_metrics.get("y_pred", []),
                    "Actual vs Predicted amber content (test set)"
                )

                _feature_importance_bar(
                    reg_metrics.get("feature_importances", {}),
                    "Top feature importances — amber content regressor"
                )
            else:
                note = reg_metrics.get("note", "Regression result unavailable.")
                st.info(note)

    # ===== Tab 5 — Visualizations ==========================================
    with tab_viz:
        st.subheader("Spatial maps")

        _scatter_map(analyzed, "amber_content_kg_m3", "Amber content by well (kg/m³)")
        st.caption(
            "Each point is a well positioned by its survey coordinates (x, y). "
            "Colour encodes the measured amber content in kg per cubic metre of sediment — "
            "darker or warmer tones indicate richer amber-bearing zones. "
            "Use this map to spot high-concentration clusters and assess lateral continuity across the deposit."
        )

        _scatter_map(analyzed, "estimated_reserve_kg", "Estimated reserve by well (kg)")
        st.caption(
            "Colour encodes the estimated amber mass (kg) attributed to each well's influence zone "
            "(productive volume × amber content). "
            "This combines both the richness of the sediment and the spatial area a well represents, "
            "so a well with moderate content but a large zone may show a higher reserve than a richer but isolated well."
        )

        _scatter_map(analyzed, "productive_thickness_m", "Productive thickness by well (m)")
        st.caption(
            "Colour encodes the thickness of the amber-bearing layer at each well location, "
            "computed as H₁ − H₂ (top minus base of the productive horizon). "
            "Thicker zones generally contribute more volume to the reserve estimate. "
            "Wells with zero or negative productive thickness are excluded from reserve calculations."
        )

        if "predicted_anomaly" in analyzed.columns:
            _scatter_map(analyzed, "predicted_anomaly", "AI anomaly map (1 = anomalous)")
            st.caption(
                "Colour encodes the anomaly label assigned by the IsolationForest model — "
                "1 (anomalous) marks wells whose combination of geological attributes is statistically unusual "
                "relative to the rest of the dataset. "
                "Anomalous wells may indicate measurement errors, localised geological features, "
                "or genuinely exceptional zones worth manual follow-up."
            )

        if _PLOTLY:
            st.subheader("Distributions")
            fig_hist1 = px.histogram(
                analyzed, x="amber_content_kg_m3",
                title="Amber content distribution (kg/m³)",
                nbins=30,
            )
            fig_hist1.update_traces(marker_line_color="white", marker_line_width=1)
            fig_hist1.update_layout(bargap=0.05)
            st.plotly_chart(fig_hist1, use_container_width=True)

            fig_hist2 = px.histogram(
                analyzed, x="productive_thickness_m",
                title="Productive layer thickness distribution (m)",
                nbins=30,
            )
            fig_hist2.update_traces(marker_line_color="white", marker_line_width=1)
            fig_hist2.update_layout(bargap=0.05)
            st.plotly_chart(fig_hist2, use_container_width=True)

            if "estimated_reserve_kg" in analyzed.columns:
                fig_bar = px.bar(
                    analyzed.sort_values("estimated_reserve_kg", ascending=False).head(20),
                    x="well_id" if "well_id" in analyzed.columns else analyzed.index,
                    y="estimated_reserve_kg",
                    title="Top-20 wells by estimated reserve (kg)",
                )
                fig_bar.update_traces(marker_line_color="white", marker_line_width=1)
                fig_bar.update_layout(bargap=0.2)
                st.plotly_chart(fig_bar, use_container_width=True)

    # ===== Tab 6 — Report ==================================================
    with tab_report:
        report_md = build_markdown_report(
            analyzed,
            source=source_label,
            validation_issues=issues,
            ai_results=ai_results,
            generation_params=generation_params,
        )
        st.markdown(report_md)
        st.download_button(
            "⬇ Download Markdown report",
            report_md.encode("utf-8"),
            file_name="amber_analysis_report.md",
            mime="text/markdown",
        )


if __name__ == "__main__":
    main()
