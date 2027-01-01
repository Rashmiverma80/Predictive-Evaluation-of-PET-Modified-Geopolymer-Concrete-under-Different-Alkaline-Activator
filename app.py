"""PET-Modified GGBS Geopolymer Concrete — CS Predictor & XAI Lab.

Publication-grade, zero-pickle, fast-loading Streamlit companion using exact
locked experimental results and native cross-platform model artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    fig_bivariate_kde,
    fig_conformal_bands,
    fig_correlation_heatmap,
    fig_curing_evolution,
    fig_cv_vs_test_bars,
    fig_distributions_grid,
    fig_global_shap_bar,
    fig_gwo_convergence,
    fig_instance_shap_heatmap,
    fig_local_shap_waterfall,
    fig_parametric_sweep,
    fig_parity_and_residuals,
    fig_pdp_2d_contour,
    fig_pdp_ice_grid,
    fig_rec_curve,
    fig_regime_error,
    fig_ridge_weights,
    fig_samplewise_residuals,
    fig_shap_beeswarm,
    fig_shap_dependence,
    fig_taylor_diagram,
)
from src.data_loader import (
    load_cleaned_data,
    load_eval_predictions,
    load_locked_tables,
    load_xai_precomputed,
)
from src.inference import (
    FEATURES,
    FIXED_BASELINE,
    QUICK_PRESETS,
    compute_derived_mix,
    predict_batch_df,
    predict_curing_curve,
    predict_parametric_sweep,
    predict_single,
)
from src.theme import get_palette, inject_theme_css

st.set_page_config(
    page_title="PET-Modified Geopolymer Concrete | CS Predictor & XAI Lab",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# SESSION STATE DEFAULTS & CALLBACKS
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "dark_mode": False,
        "in_pet": 90.0,
        "in_ss": 96.25,
        "in_sp": 5.625,
        "in_days": 28,
        "conf_label": "90% (±1.46 MPa)",
        "show_stacking": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(preset_name: str) -> None:
    cfg = QUICK_PRESETS[preset_name]
    st.session_state["in_pet"] = float(cfg["PET"])
    st.session_state["in_ss"] = float(cfg["SS"])
    st.session_state["in_sp"] = float(cfg["SP"])
    st.session_state["in_days"] = int(cfg["Curing Days"])


def _set_days(day_val: int) -> None:
    st.session_state["in_days"] = int(day_val)


_init_state()
theme_mode = "Dark" if st.session_state["dark_mode"] else "Light"
inject_theme_css(theme_mode)
palette = get_palette(theme_mode)

# Cached lightweight data & locked tables (<150 ms after first load)
df_data = load_cleaned_data()
locked = load_locked_tables()
eval_npz = load_eval_predictions()
xai_npz = load_xai_precomputed()

# ---------------------------------------------------------------------------
# SIDEBAR — MIX INPUTS & UNCERTAINTY CONTROLS ONLY
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="sidebar-section-label" style="margin-top:2px;">Appearance</div>',
        unsafe_allow_html=True,
    )
    st.toggle(
        "Dark Mode",
        key="dark_mode",
        help="Switch between default Light publication theme and pure-black OLED Dark mode.",
    )

    st.markdown(
        '<div class="sidebar-section-label">Quick Mix Presets</div>',
        unsafe_allow_html=True,
    )
    pc1, pc2 = st.columns(2)
    with pc1:
        st.button(
            "Optimal High-CS",
            help="PET=90, SS=96.25, SP=4.5, Days=90",
            on_click=_apply_preset,
            args=("Optimal High-Strength",),
            use_container_width=True,
        )
        st.button(
            "High-PET (30%)",
            help="PET=135, SS=96.25, SP=5.625, Days=56",
            on_click=_apply_preset,
            args=("High-PET (30% Repl.)",),
            use_container_width=True,
        )
    with pc2:
        st.button(
            "Control (0% PET)",
            help="PET=0, SS=96.25, SP=5.625, Days=28",
            on_click=_apply_preset,
            args=("Control (0% PET)",),
            use_container_width=True,
        )
        st.button(
            "Early-Age 7d",
            help="PET=45, SS=77.0, SP=4.5, Days=7",
            on_click=_apply_preset,
            args=("Early-Age 7d",),
            use_container_width=True,
        )

    st.markdown('<div class="sidebar-section-label">Active Mix Constituents</div>', unsafe_allow_html=True)

    pet_val = st.slider(
        "Recycled PET (kg/m³)",
        min_value=0.0,
        max_value=135.0,
        step=1.0,
        key="in_pet",
        help="Experimental levels: 0, 45, 90, 135 kg/m³. Automatically coupled to FA = 450 − PET.",
    )
    derived_live = compute_derived_mix(pet_val, st.session_state["in_ss"], st.session_state["in_sp"], st.session_state["in_days"])
    st.markdown(
        f'<div class="coupled-readout">'
        f'<span>FA: <strong>{derived_live["FA"]:.1f} kg/m³</strong></span>'
        f'<span>Repl: <strong>{derived_live["PET_pct"]:.1f}%</strong></span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    ss_val = st.slider(
        "Sodium Silicate, SS (kg/m³)",
        min_value=57.75,
        max_value=115.50,
        step=0.25,
        key="in_ss",
        help="Experimental levels: 57.75, 77.0, 96.25, 115.5 kg/m³ (SS/SH = 1.5, 2.0, 2.5, 3.0).",
    )
    derived_live = compute_derived_mix(pet_val, ss_val, st.session_state["in_sp"], st.session_state["in_days"])
    st.markdown(
        f'<div class="coupled-readout">'
        f'<span>SS/SH: <strong>{derived_live["SS_SH_ratio"]:.2f}</strong></span>'
        f'<span>Act.: <strong>{derived_live["total_activator"]:.2f} kg/m³</strong></span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    sp_val = st.slider(
        "Superplasticizer, SP (kg/m³)",
        min_value=4.50,
        max_value=6.75,
        step=0.125,
        key="in_sp",
        help="Experimental levels: 4.50, 5.625, 6.75 kg/m³.",
    )

    days_val = st.slider(
        "Curing Age (Days)",
        min_value=7,
        max_value=90,
        step=1,
        key="in_days",
        help="Experimental ages: 7, 28, 56, 90 days.",
    )
    dc1, dc2, dc3, dc4 = st.columns(4)
    for col, d_opt in zip([dc1, dc2, dc3, dc4], [7, 28, 56, 90]):
        with col:
            st.button(f"{d_opt}d", key=f"pill_{d_opt}d", on_click=_set_days, args=(d_opt,), use_container_width=True)

    st.markdown('<div class="sidebar-section-label">Uncertainty Options</div>', unsafe_allow_html=True)
    conf_label = st.radio(
        "Conformal Prediction Interval",
        options=["90% (±1.46 MPa)", "95% (±3.65 MPa)"],
        key="conf_label",
        help="Exact OOF-calibrated split-conformal half-widths on holdout test set (n=40).",
    )
    conf_level = "95" if conf_label.startswith("95") else "90"

    show_stacking = st.checkbox(
        "Compare with Optuna-Stacking Co-Champion",
        key="show_stacking",
    )

    st.markdown(
        f"""
        <div class="baseline-card">
            <div class="baseline-card-title">Fixed Baseline Mix (Constant, n=192)</div>
            <div class="baseline-grid">
                <span>GGBS: {FIXED_BASELINE['GGBS']:.0f} kg/m³</span>
                <span>CA: {FIXED_BASELINE['CA']:.0f} kg/m³</span>
                <span>SH: {FIXED_BASELINE['SH']:.1f} kg/m³</span>
                <span>PET+FA: 450 kg/m³</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# TOP HEADER BAR & THEME SWITCH
# ---------------------------------------------------------------------------

hdr_left, hdr_right = st.columns([4.2, 1.8], vertical_alignment="center")
with hdr_left:
    st.markdown(
        """
        <div style="padding-bottom:10px;">
            <div class="sci-title">PET-Modified Geopolymer Concrete — CS Predictor &amp; XAI Lab</div>
            <div class="sci-subtitle">
                Alkaline-Activated GGBS Geopolymer Concrete (n = 192, 48 Mixes) &bull;
                Leakage-Free Mix-Grouped Validation &bull; GWO-CatBoost &amp; Conformal Uncertainty
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right:
    st.markdown(
        '<div style="display:flex; justify-content:flex-end; align-items:center; width:100%;">'
        '<div class="sci-headline-badge" title="Headline Holdout Test Metrics">'
        '<span class="sci-dot"></span>GWO-CatBoost &bull; R² 0.9982 &bull; 0.42 MPa'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    f'<div style="border-bottom:1px solid {palette["border"]}; margin:-4px 0 12px 0;"></div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------

tab_predict, tab_bench, tab_xai, tab_data = st.tabs(
    ["Predict", "Benchmarks", "Explainability", "Dataset"]
)


# ===========================================================================
# TAB 1: PREDICT
# ===========================================================================
with tab_predict:
    res = predict_single(pet_val, ss_val, sp_val, days_val, conf_level=conf_level)
    nearest = res["nearest_mix"]
    derived = res["derived"]

    # Hero 4-KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card primary">
                <div class="kpi-label">Predicted CS (GWO-CatBoost)</div>
                <div class="kpi-value">{res['gwo_pred']:.2f}<span class="kpi-unit">MPa</span></div>
                <div class="kpi-pill {res['grade_tone']}">{res['grade_label']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card emerald">
                <div class="kpi-label">{res['conf_level']}% Conformal Interval</div>
                <div class="kpi-value compact">[{res['gwo_lower']:.2f} – {res['gwo_upper']:.2f}]<span class="kpi-unit">MPa</span></div>
                <div class="kpi-meta">
                    Half-width: ±{res['gwo_q']:.4f} MPa &bull;
                    Holdout coverage: {res['gwo_coverage']:.1f}% (n = 40)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        if show_stacking:
            delta_sign = "+" if res["stack_delta"] >= 0 else ""
            st.markdown(
                f"""
                <div class="kpi-card amber">
                    <div class="kpi-label">Co-Champion (Optuna-Stacking)</div>
                    <div class="kpi-value">{res['stack_pred']:.2f}<span class="kpi-unit">MPa</span></div>
                    <div class="kpi-meta">
                        Δ vs. GWO: {delta_sign}{res['stack_delta']:.3f} MPa &bull;
                        {res['conf_level']}% PI: ±{res['stack_q']:.4f} MPa
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="kpi-card amber">
                    <div class="kpi-label">Derived Mix Chemistry</div>
                    <div class="kpi-value compact">FA {derived['FA']:.1f}<span class="kpi-unit">kg/m³</span></div>
                    <div class="kpi-meta">
                        PET Repl.: {derived['PET_pct']:.1f}% &bull;
                        SS/SH: {derived['SS_SH_ratio']:.2f} &bull;
                        Act.: {derived['total_activator']:.2f} kg/m³
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with k4:
        match_badge = (
            '<div class="kpi-pill success">Exact Lab Specimen Match</div>'
            if nearest["exact_match"]
            else f'<div class="kpi-pill">Std. Dist. d = {nearest["distance"]:.3f} ({nearest["Split"]})</div>'
        )
        st.markdown(
            f"""
            <div class="kpi-card rose">
                <div class="kpi-label">Nearest Experimental Match</div>
                <div class="kpi-value compact">Mix #{nearest['Mix_ID']} &bull; {nearest['CS']:.2f}<span class="kpi-unit">MPa</span></div>
                <div class="kpi-meta">
                    Sample #{nearest['Sample No.']} (PET={nearest['PET']:g}, SS={nearest['SS']:g}, SP={nearest['SP']:g}, {nearest['Curing Days']:g}d)
                </div>
                {match_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Two-Column Analytical Row: Local SHAP Waterfall + Curing Evolution
    c_left, c_right = st.columns(2)
    with c_left:
        wf_fig = fig_local_shap_waterfall(
            base_value=res["base_value"],
            shap_dict=res["shap_values"],
            feature_values={"PET": pet_val, "SS": ss_val, "SP": sp_val, "Curing Days": float(days_val)},
            pred_cs=res["gwo_pred"],
            mode=theme_mode,
            title="Live Local TreeSHAP Attribution Waterfall",
            height=400,
        )
        st.plotly_chart(wf_fig, use_container_width=True, config={"displayModeBar": False})

    with c_right:
        curve_df = predict_curing_curve(pet_val, ss_val, sp_val, conf_level=conf_level)
        matching_lab = df_data[
            np.isclose(df_data["PET"], pet_val, atol=1e-6)
            & np.isclose(df_data["SS"], ss_val, atol=1e-6)
            & np.isclose(df_data["SP"], sp_val, atol=1e-6)
        ]
        ev_fig = fig_curing_evolution(
            curve_df=curve_df,
            selected_day=float(days_val),
            selected_cs=res["gwo_pred"],
            conf_level=conf_level,
            q_half=res["gwo_q"],
            show_stacking=show_stacking,
            lab_points=matching_lab,
            mode=theme_mode,
            height=400,
        )
        st.plotly_chart(ev_fig, use_container_width=True, config={"displayModeBar": False})

    # Parametric Sweep Explorer
    with st.expander("Interactive One-Factor Parametric Sweep (PET, SS, or SP)", expanded=False):
        sw_c1, sw_c2 = st.columns([1.2, 3.8], vertical_alignment="center")
        with sw_c1:
            sweep_param = st.selectbox(
                "Parameter to Sweep",
                options=["PET", "SS", "SP"],
                index=0,
                help="Sweeps one parameter across its full experimental range while holding the other three inputs constant.",
            )
            cur_map = {"PET": pet_val, "SS": ss_val, "SP": sp_val}
            sweep_df = predict_parametric_sweep(
                sweep_param, pet_val, ss_val, sp_val, float(days_val), conf_level=conf_level, n_points=60
            )
            peak_row = sweep_df.loc[sweep_df["GWO_CS"].idxmax()]
            st.caption(
                f"Peak CS within domain: **{peak_row['GWO_CS']:.2f} MPa** at "
                f"**{sweep_param} = {peak_row['Value']:.2f}** (all other inputs held fixed)."
            )
        with sw_c2:
            sw_fig = fig_parametric_sweep(
                sweep_df=sweep_df,
                param_name=sweep_param,
                current_val=cur_map[sweep_param],
                current_cs=res["gwo_pred"],
                conf_level=conf_level,
                q_half=res["gwo_q"],
                show_stacking=show_stacking,
                mode=theme_mode,
                height=315,
            )
            st.plotly_chart(sw_fig, use_container_width=True, config={"displayModeBar": False})

    # Batch CSV Prediction
    with st.expander("Batch CSV Prediction (Upload Multiple Mix Designs)", expanded=False):
        template_df = pd.DataFrame(
            [
                {"PET": 0.0, "SS": 96.25, "SP": 5.625, "Curing Days": 28},
                {"PET": 45.0, "SS": 77.0, "SP": 4.5, "Curing Days": 28},
                {"PET": 90.0, "SS": 96.25, "SP": 4.5, "Curing Days": 90},
                {"PET": 135.0, "SS": 115.5, "SP": 6.75, "Curing Days": 56},
            ]
        )
        bc1, bc2 = st.columns([1.4, 2.6])
        with bc1:
            st.markdown(
                "<div class='section-caption' style='margin-top:0;'>"
                "Required CSV columns: <code>PET, SS, SP, Curing Days</code>. "
                "Fine aggregate (FA = 450 − PET) and SS/SH ratios are calculated automatically."
                "</div>",
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download Sample CSV Template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="pet_geopolymer_batch_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with bc2:
            uploaded = st.file_uploader(
                "Upload Mix CSV",
                type=["csv"],
                label_visibility="collapsed",
            )
        if uploaded is not None:
            try:
                batch_in = pd.read_csv(uploaded)
                batch_out = predict_batch_df(batch_in, conf_level=conf_level, include_stacking=show_stacking)
                st.dataframe(batch_out, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=batch_out.to_csv(index=False).encode("utf-8"),
                    file_name="pet_geopolymer_batch_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch prediction failed: {exc}")


# ===========================================================================
# TAB 2: BENCHMARKS
# ===========================================================================
with tab_bench:
    t2_df = pd.DataFrame(locked["table2_models"])
    t3_rows = locked["table3_hyperparameters"]
    t4_df = pd.DataFrame(locked["table4_stat_tests"])
    t5_df = pd.DataFrame(locked["table5_conformal"])
    t6_df = pd.DataFrame(locked["table6_subgroups"])

    # KPI Summary Strip
    bk1, bk2, bk3, bk4 = st.columns(4)
    with bk1:
        st.markdown(
            """
            <div class="kpi-card rose">
                <div class="kpi-label">Headline Model (Best Test)</div>
                <div class="kpi-value compact">GWO-CatBoost</div>
                <div class="kpi-meta">Test R² = 0.9982 &bull; RMSE = 0.4206 MPa &bull; MAE = 0.3620 MPa</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bk2:
        st.markdown(
            """
            <div class="kpi-card primary">
                <div class="kpi-label">Co-Champion (Best 5-Fold CV)</div>
                <div class="kpi-value compact">Optuna-Stacking</div>
                <div class="kpi-meta">CV R² = 0.9898 &bull; RMSE = 1.0208 MPa &bull; MAE = 0.6907 MPa</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bk3:
        st.markdown(
            """
            <div class="kpi-card emerald">
                <div class="kpi-label">Zero-Leakage Protocol</div>
                <div class="kpi-value compact">38 / 10 Mixes</div>
                <div class="kpi-meta">GroupShuffleSplit (152 Train / 40 Test) &bull; 0 Mix_ID overlap</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bk4:
        st.markdown(
            """
            <div class="kpi-card amber">
                <div class="kpi-label">Engineering Accuracy (a20)</div>
                <div class="kpi-value">100.0<span class="kpi-unit">%</span></div>
                <div class="kpi-meta">All 10 models within ±20% error envelope on holdout test</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Table 2 Leaderboard
    st.markdown(
        '<div class="section-title">Table 2 — Predictive Performance Comparison (5-Fold Mix-Grouped CV &amp; Holdout Test)</div>',
        unsafe_allow_html=True,
    )
    t2_hdr_l, t2_hdr_r = st.columns([4.2, 1.0], vertical_alignment="center")
    with t2_hdr_l:
        st.markdown(
            '<div class="section-caption">Locked notebook values verbatim (4 decimal places). Highlighted cells denote best CV and Holdout Test performance.</div>',
            unsafe_allow_html=True,
        )
    with t2_hdr_r:
        st.download_button(
            "Download Table 2 CSV",
            data=t2_df.to_csv(index=False).encode("utf-8"),
            file_name="Table2_Model_Comparison_Metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )

    fmt_t2 = {
        "Train_R2": "{:.4f}",
        "Train_RMSE": "{:.4f}",
        "Train_MAE": "{:.4f}",
        "CV_R2": "{:.4f}",
        "CV_RMSE": "{:.4f}",
        "CV_MAE": "{:.4f}",
        "Test_R2": "{:.4f}",
        "Test_RMSE": "{:.4f}",
        "Test_MAE": "{:.4f}",
        "Test_MAPE (%)": "{:.4f}",
        "Test_a20 (%)": "{:.1f}",
        "Time (s)": "{:.2f}",
    }
    hi_color = "rgba(56, 189, 248, 0.22)" if theme_mode == "Dark" else "rgba(29, 78, 216, 0.14)"
    styler_t2 = (
        t2_df.style.format(fmt_t2)
        .highlight_max(subset=["CV_R2", "Test_R2"], color=hi_color)
        .highlight_min(subset=["CV_RMSE", "CV_MAE", "Test_RMSE", "Test_MAE", "Test_MAPE (%)"], color=hi_color)
    )
    st.dataframe(styler_t2, use_container_width=True, hide_index=True)

    # Interactive Comparison Visuals
    st.markdown('<div class="section-title">Interactive Performance &amp; Diagnostic Plots</div>', unsafe_allow_html=True)
    bench_view = st.radio(
        "Diagnostic View",
        options=[
            "CV vs. Test Bars",
            "Parity & Residuals",
            "Sample-Wise Residuals",
            "Taylor Diagram & REC",
            "Optimization & Weights",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    y_train_arr = eval_npz["y_train"]
    y_test_arr = eval_npz["y_test"]
    all_models = t2_df["Model"].tolist()
    oof_dict = {m: eval_npz[f"oof_{m}"] for m in all_models}
    test_dict = {m: eval_npz[f"test_{m}"] for m in all_models}

    if bench_view == "CV vs. Test Bars":
        st.plotly_chart(fig_cv_vs_test_bars(t2_df, mode=theme_mode, height=445), use_container_width=True)

    elif bench_view == "Parity & Residuals":
        pm1, pm2 = st.columns(2)
        with pm1:
            sel_m = st.selectbox("Primary Model", options=all_models, index=all_models.index("GWO-CatBoost"))
        with pm2:
            cmp_opts = ["None"] + [m for m in all_models if m != sel_m]
            cmp_m = st.selectbox("Overlay Residuals With", options=cmp_opts, index=cmp_opts.index("Optuna-Stacking") if "Optuna-Stacking" in cmp_opts else 0)
        fig_pr = fig_parity_and_residuals(
            y_train=y_train_arr,
            y_test=y_test_arr,
            oof_pred=oof_dict[sel_m],
            test_pred=test_dict[sel_m],
            model_name=sel_m,
            compare_name=None if cmp_m == "None" else cmp_m,
            compare_test_pred=None if cmp_m == "None" else test_dict[cmp_m],
            mode=theme_mode,
            height=420,
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    elif bench_view == "Sample-Wise Residuals":
        sw_m = st.selectbox("Select Model for Sample-Wise Profile", options=all_models, index=all_models.index("GWO-CatBoost"))
        st.plotly_chart(
            fig_samplewise_residuals(
                y_train=y_train_arr,
                y_test=y_test_arr,
                oof_pred=oof_dict[sw_m],
                test_pred=test_dict[sw_m],
                model_name=sw_m,
                mode=theme_mode,
                height=445,
            ),
            use_container_width=True,
        )

    elif bench_view == "Taylor Diagram & REC":
        tr_split = st.radio("Evaluation Split", options=["Holdout Test (n = 40)", "Training OOF (n = 152)"], horizontal=True)
        is_test = tr_split.startswith("Holdout")
        y_ref = y_test_arr if is_test else y_train_arr
        p_src = test_dict if is_test else oof_dict
        s_lbl = "Holdout Test" if is_test else "Training OOF"

        tc1, tc2 = st.columns(2)
        with tc1:
            st.plotly_chart(fig_taylor_diagram(y_ref, p_src, split_label=s_lbl, mode=theme_mode, height=415), use_container_width=True)
        with tc2:
            st.plotly_chart(fig_rec_curve(y_ref, p_src, split_label=s_lbl, mode=theme_mode, height=415), use_container_width=True)

    elif bench_view == "Optimization & Weights":
        oc1, oc2 = st.columns(2)
        with oc1:
            st.plotly_chart(fig_gwo_convergence(locked["gwo_convergence"], mode=theme_mode, height=340), use_container_width=True)
        with oc2:
            st.plotly_chart(fig_ridge_weights(locked["ridge_weights"], mode=theme_mode, height=340), use_container_width=True)

        st.markdown('<div class="section-caption" style="margin-top:8px;"><strong>Table 3 — Exact Optimal Hyperparameters (Inner 5-Fold Mix-Grouped CV)</strong></div>', unsafe_allow_html=True)
        t3_display = pd.DataFrame(
            [
                {
                    "Model": r["Model"],
                    "Best Inner CV RMSE (MPa)": f"{r['Best_Inner_CV_RMSE']:.4f}",
                    "Optimal Hyperparameters": str(r["Hyperparameters"]),
                }
                for r in t3_rows
            ]
        )
        st.dataframe(t3_display, use_container_width=True, hide_index=True)

    # Statistical Rigor (Table 4)
    st.markdown(
        '<div class="section-title">Table 4 — Paired Statistical Tests on OOF Absolute Errors (GWO-CatBoost vs. Others)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-caption">GWO-CatBoost significantly outperforms all 8 baselines (Wilcoxon p &lt; 0.05) and is statistically tied with Optuna-Stacking (p = 0.5475).</div>',
        unsafe_allow_html=True,
    )
    fmt_t4 = {
        "Mean_AE_Head": "{:.4f}",
        "Mean_AE_Other": "{:.4f}",
        "Mean_Diff (Other - Head)": "{:.4f}",
        "Paired_t_stat": "{:.4f}",
        "Paired_t_pval": "{:.4f}",
        "Wilcoxon_stat": "{:.1f}",
        "Wilcoxon_pval": "{:.4f}",
    }
    st.dataframe(t4_df.style.format(fmt_t4), use_container_width=True, hide_index=True)

    # Conformal Prediction Intervals (Table 5 + Fig 7)
    st.markdown(
        '<div class="section-title">Table 5 — OOF-Calibrated Conformal Prediction Intervals (Holdout Test, n = 40)</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        fig_conformal_bands(
            y_test=y_test_arr,
            y_pred=test_dict["GWO-CatBoost"],
            q90=1.4615,
            q95=3.6535,
            model_name="GWO-CatBoost",
            mode=theme_mode,
            height=385,
        ),
        use_container_width=True,
    )
    fmt_t5 = {
        "Empirical_Coverage (%)": "{:.1f}",
        "Half_Width_q (MPa)": "{:.4f}",
        "Avg_Interval_Width (MPa)": "{:.4f}",
        "Coverage_Gap (%)": "{:.1f}",
    }
    st.dataframe(t5_df.style.format(fmt_t5), use_container_width=True, hide_index=True)

    # Subgroup Error Analysis (Table 6 + Fig 18)
    st.markdown(
        '<div class="section-title">Table 6 — Regime-Wise Subgroup Error Analysis (GWO-CatBoost, Holdout Test, n = 40)</div>',
        unsafe_allow_html=True,
    )
    sg_c1, sg_c2 = st.columns([1.3, 2.7])
    with sg_c1:
        sg_factor = st.selectbox("Select Regime Factor", options=FEATURES, index=0)
        df_test_full = df_data.iloc[eval_npz["test_idx"]].reset_index(drop=True)
        t6_sub = t6_df[t6_df["Factor"] == sg_factor].copy()
        st.dataframe(
            t6_sub.style.format(
                {
                    "Level": "{:.3f}",
                    "Mean_Actual_CS": "{:.4f}",
                    "Mean_Pred_CS": "{:.4f}",
                    "RMSE (MPa)": "{:.4f}",
                    "MAE (MPa)": "{:.4f}",
                    "MAPE (%)": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    with sg_c2:
        st.plotly_chart(
            fig_regime_error(df_test_full, test_dict["GWO-CatBoost"], factor=sg_factor, mode=theme_mode, height=340),
            use_container_width=True,
        )

    with st.expander("View Full Table 6 (All 14 Factor Levels)", expanded=False):
        st.dataframe(
            t6_df.style.format(
                {
                    "Level": "{:.3f}",
                    "Mean_Actual_CS": "{:.4f}",
                    "Mean_Pred_CS": "{:.4f}",
                    "RMSE (MPa)": "{:.4f}",
                    "MAE (MPa)": "{:.4f}",
                    "MAPE (%)": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


# ===========================================================================
# TAB 3: EXPLAINABILITY
# ===========================================================================
with tab_xai:
    t7_df = pd.DataFrame(locked["table7_shap_global"])
    shap_full = xai_npz["shap_full"]
    shap_test = xai_npz["shap_test"]
    base_val_xai = float(xai_npz["expected_value"][0])
    ordered_feats = t7_df["Feature"].tolist()

    # Global SHAP Ranking + Beeswarm
    st.markdown(
        '<div class="section-title">Global SHAP Feature Attribution (Table 7, GWO-CatBoost, n = 192)</div>',
        unsafe_allow_html=True,
    )
    xc1, xc2 = st.columns([1.05, 1.35])
    with xc1:
        st.plotly_chart(fig_global_shap_bar(t7_df, mode=theme_mode, height=330), use_container_width=True)
    with xc2:
        st.plotly_chart(
            fig_shap_beeswarm(shap_full, df_data, ordered_features=ordered_feats, mode=theme_mode, height=330),
            use_container_width=True,
        )
    st.dataframe(
        t7_df.style.format({"Mean_Abs_SHAP (MPa)": "{:.4f}", "Relative_Importance (%)": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    # SHAP Dependence & Interaction Explorer
    st.markdown('<div class="section-title">SHAP Dependence &amp; Interaction Explorer</div>', unsafe_allow_html=True)
    dep_c1, dep_c2, dep_c3 = st.columns([1.1, 1.1, 1.8], vertical_alignment="bottom")
    with dep_c1:
        dep_primary = st.selectbox("Primary Feature", options=ordered_feats, index=0)
    with dep_c2:
        default_inter_map = {"Curing Days": "PET", "PET": "Curing Days", "SS": "PET", "SP": "SS"}
        inter_opts = [f for f in FEATURES if f != dep_primary]
        def_idx = inter_opts.index(default_inter_map[dep_primary]) if default_inter_map[dep_primary] in inter_opts else 0
        dep_inter = st.selectbox("Color by Interaction Feature", options=inter_opts, index=def_idx)
    with dep_c3:
        st.markdown(
            '<div class="section-caption" style="margin-bottom:8px;">'
            'Key manuscript pairs: <code>Curing Days × PET</code>, <code>PET × Curing Days</code>, '
            '<code>SS × PET</code>, and <code>SP × SS</code>. Hover any point for exact mix ID and observed CS.'
            '</div>',
            unsafe_allow_html=True,
        )

    st.plotly_chart(
        fig_shap_dependence(shap_full, df_data, dep_primary, dep_inter, mode=theme_mode, height=385),
        use_container_width=True,
    )

    # 1D PDP + ICE
    st.markdown(
        '<div class="section-title">1D Partial Dependence (PDP) &amp; Individual Conditional Expectation (ICE) Curves</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(fig_pdp_ice_grid(xai_npz, mode=theme_mode, height=555), use_container_width=True)

    # 2D Synergy Contour Surfaces
    st.markdown('<div class="section-title">2D Partial Dependence Synergy Surfaces</div>', unsafe_allow_html=True)
    syn_options = {
        "PET × Curing Days": ("pet_days", "PET", "Curing Days"),
        "SS × SP": ("ss_sp", "SS", "SP"),
        "PET × SS": ("pet_ss", "PET", "SS"),
    }
    syn_col1, syn_col2 = st.columns(2)
    with syn_col1:
        pair_left = st.selectbox("Surface A", options=list(syn_options.keys()), index=0)
        kl, fxl, fyl = syn_options[pair_left]
        st.plotly_chart(
            fig_pdp_2d_contour(
                xai_npz[f"pdp2d_x_{kl}"],
                xai_npz[f"pdp2d_y_{kl}"],
                xai_npz[f"pdp2d_z_{kl}"],
                fxl,
                fyl,
                mode=theme_mode,
                height=390,
            ),
            use_container_width=True,
        )
    with syn_col2:
        pair_right = st.selectbox("Surface B", options=list(syn_options.keys()), index=1)
        kr, fxr, fyr = syn_options[pair_right]
        st.plotly_chart(
            fig_pdp_2d_contour(
                xai_npz[f"pdp2d_x_{kr}"],
                xai_npz[f"pdp2d_y_{kr}"],
                xai_npz[f"pdp2d_z_{kr}"],
                fxr,
                fyr,
                mode=theme_mode,
                height=390,
            ),
            use_container_width=True,
        )

    # Instance-Level Holdout SHAP Heatmap & Extreme Case Waterfalls
    st.markdown(
        '<div class="section-title">Instance-Level Holdout SHAP Heatmap &amp; Extreme Cases (n = 40)</div>',
        unsafe_allow_html=True,
    )
    df_test_xai = df_data.iloc[eval_npz["test_idx"]].reset_index(drop=True)
    y_test_xai = eval_npz["y_test"]
    y_pred_gwo_test = eval_npz["test_GWO-CatBoost"]

    st.plotly_chart(
        fig_instance_shap_heatmap(
            shap_test=shap_test,
            y_test=y_test_xai,
            y_pred_test=y_pred_gwo_test,
            base_value=base_val_xai,
            df_test=df_test_xai,
            mode=theme_mode,
            height=470,
        ),
        use_container_width=True,
    )

    idx_low = int(np.argmin(y_pred_gwo_test))
    idx_high = int(np.argmax(y_pred_gwo_test))
    ex1, ex2 = st.columns(2)
    with ex1:
        r_low = df_test_xai.iloc[idx_low]
        st.plotly_chart(
            fig_local_shap_waterfall(
                base_value=base_val_xai,
                shap_dict=dict(zip(FEATURES, shap_test[idx_low].tolist())),
                feature_values={f: float(r_low[f]) for f in FEATURES},
                pred_cs=float(y_pred_gwo_test[idx_low]),
                mode=theme_mode,
                title=f"Lowest Holdout Mix (#{int(r_low['Mix_ID'])}) — Actual {y_test_xai[idx_low]:.2f} vs Pred {y_pred_gwo_test[idx_low]:.2f} MPa",
                height=355,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with ex2:
        r_high = df_test_xai.iloc[idx_high]
        st.plotly_chart(
            fig_local_shap_waterfall(
                base_value=base_val_xai,
                shap_dict=dict(zip(FEATURES, shap_test[idx_high].tolist())),
                feature_values={f: float(r_high[f]) for f in FEATURES},
                pred_cs=float(y_pred_gwo_test[idx_high]),
                mode=theme_mode,
                title=f"Highest Holdout Mix (#{int(r_high['Mix_ID'])}) — Actual {y_test_xai[idx_high]:.2f} vs Pred {y_pred_gwo_test[idx_high]:.2f} MPa",
                height=355,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )


# ===========================================================================
# TAB 4: DATASET
# ===========================================================================
with tab_data:
    t1_df = pd.DataFrame(locked["table1_descriptive"])

    # Dataset Summary Strip
    dk1, dk2, dk3, dk4 = st.columns(4)
    with dk1:
        st.markdown(
            """
            <div class="kpi-card primary">
                <div class="kpi-label">Experimental Samples</div>
                <div class="kpi-value">192</div>
                <div class="kpi-meta">48 unique mixes &times; 4 curing ages (7, 28, 56, 90 d)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with dk2:
        st.markdown(
            """
            <div class="kpi-card emerald">
                <div class="kpi-label">Model Input Space</div>
                <div class="kpi-value compact">4 Active + 3 Fixed</div>
                <div class="kpi-meta">Hard coupling: PET + FA = 450 kg/m³ (r = −1.00)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with dk3:
        st.markdown(
            """
            <div class="kpi-card amber">
                <div class="kpi-label">Target Range (CS)</div>
                <div class="kpi-value compact">29.31 – 71.56<span class="kpi-unit">MPa</span></div>
                <div class="kpi-meta">Mean 52.3985 &bull; SD 10.1142 &bull; Skew −0.4557</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with dk4:
        st.markdown(
            """
            <div class="kpi-card rose">
                <div class="kpi-label">Data Integrity Audit</div>
                <div class="kpi-value compact">0 NaN / 0 Dup</div>
                <div class="kpi-meta">Source: Testing Data for ML.xlsx (Data for soft computing)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Table 1 Descriptive Statistics
    st.markdown('<div class="section-title">Table 1 — Descriptive Statistics (n = 192)</div>', unsafe_allow_html=True)
    d_hdr_l, d_hdr_r = st.columns([4.2, 1.1], vertical_alignment="center")
    with d_hdr_l:
        st.markdown(
            '<div class="section-caption">Locked summary statistics from the cleaned full-factorial dataset.</div>',
            unsafe_allow_html=True,
        )
    with d_hdr_r:
        st.download_button(
            "Download Cleaned CSV",
            data=df_data.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_pet_geopolymer_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
    fmt_t1 = {
        "Mean": "{:.4f}",
        "SD": "{:.4f}",
        "Min": "{:.2f}",
        "Q1": "{:.4f}",
        "Median": "{:.3f}",
        "Q3": "{:.4f}",
        "Max": "{:.2f}",
        "Skewness": "{:.4f}",
    }
    st.dataframe(t1_df.style.format(fmt_t1), use_container_width=True, hide_index=True)

    # Correlation Heatmap + Feature Distributions
    st.markdown('<div class="section-title">Exploratory Structure &amp; Feature Distributions</div>', unsafe_allow_html=True)
    ed1, ed2 = st.columns([1.0, 1.35])
    with ed1:
        st.plotly_chart(fig_correlation_heatmap(df_data, mode=theme_mode, height=440), use_container_width=True)
    with ed2:
        st.plotly_chart(fig_distributions_grid(df_data, mode=theme_mode, height=440), use_container_width=True)

    # Bivariate KDE Explorer
    st.markdown('<div class="section-title">Bivariate Kernel Density Contour Explorer</div>', unsafe_allow_html=True)
    kde_feat = st.selectbox("Select Active Feature vs. CS", options=FEATURES, index=0)
    st.plotly_chart(fig_bivariate_kde(df_data, xai_npz, kde_feat, mode=theme_mode, height=405), use_container_width=True)

    # Filterable Experimental Data Explorer
    st.markdown('<div class="section-title">Filterable Experimental Data Explorer</div>', unsafe_allow_html=True)
    fc1, fc2, fc3, fc4, fc5 = st.columns(5)
    with fc1:
        f_pet = st.multiselect("PET (kg/m³)", sorted(df_data["PET"].unique().tolist()), default=[])
    with fc2:
        f_ss = st.multiselect("SS (kg/m³)", sorted(df_data["SS"].unique().tolist()), default=[])
    with fc3:
        f_sp = st.multiselect("SP (kg/m³)", sorted(df_data["SP"].unique().tolist()), default=[])
    with fc4:
        f_days = st.multiselect("Curing Days", sorted(df_data["Curing Days"].unique().tolist()), default=[])
    with fc5:
        f_split = st.multiselect("Validation Split", ["Train", "Holdout Test"], default=[])

    df_filt = df_data.copy()
    if f_pet:
        df_filt = df_filt[df_filt["PET"].isin(f_pet)]
    if f_ss:
        df_filt = df_filt[df_filt["SS"].isin(f_ss)]
    if f_sp:
        df_filt = df_filt[df_filt["SP"].isin(f_sp)]
    if f_days:
        df_filt = df_filt[df_filt["Curing Days"].isin(f_days)]
    if f_split:
        df_filt = df_filt[df_filt["Split"].isin(f_split)]

    st.caption(f"Showing **{len(df_filt)}** of {len(df_data)} experimental specimens ({df_filt['Mix_ID'].nunique()} unique mixes).")
    st.dataframe(df_filt, use_container_width=True, hide_index=True, height=340)


# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="sci-footnote">
        <span>PET-Modified Alkaline-Activated GGBS Geopolymer Concrete &bull; Native Zero-Pickle Serialization (.cbm / .json / .txt / .npz)</span>
        <span>Locked Notebook Metrics Verified &bull; n = 192 Samples (48 Mixes)</span>
    </div>
    """,
    unsafe_allow_html=True,
)
