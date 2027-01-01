"""Interactive Plotly visualization library for all four dashboard tabs.

Every figure dynamically adapts to Dark (pure-black OLED) and Light (publication) themes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde
from sklearn.metrics import r2_score, mean_squared_error

from src.inference import FEATURES, FEATURE_UNITS
from src.theme import get_model_colors, get_palette, hex_to_rgba, style_plotly


# ---------------------------------------------------------------------------
# TAB 1: PREDICT
# ---------------------------------------------------------------------------

def fig_local_shap_waterfall(
    base_value: float,
    shap_dict: dict[str, float],
    feature_values: dict[str, float],
    pred_cs: float,
    mode: str = "Dark",
    title: str = "Local TreeSHAP Attribution Waterfall",
    height: int = 385,
) -> go.Figure:
    p = get_palette(mode)
    items = sorted(shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)

    labels = ["Base E[f(X)]"]
    measures = ["absolute"]
    values = [base_value]
    texts = [f"{base_value:.2f}"]
    hover_lines = [f"Baseline expected CS: {base_value:.4f} MPa"]

    for feat, sval in items:
        fval = feature_values[feat]
        unit = FEATURE_UNITS.get(feat, "")
        labels.append(f"{feat}<br>({fval:g} {unit})".strip())
        measures.append("relative")
        values.append(sval)
        texts.append(f"{sval:+.2f}")
        hover_lines.append(f"{feat} = {fval:g} {unit}<br>SHAP impact: {sval:+.4f} MPa")

    labels.append("Predicted CS")
    measures.append("total")
    values.append(pred_cs)
    texts.append(f"{pred_cs:.2f}")
    hover_lines.append(f"GWO-CatBoost prediction: {pred_cs:.4f} MPa")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            textfont=dict(size=10.5, family="JetBrains Mono, monospace", color=p["text"]),
            customdata=hover_lines,
            hovertemplate="%{customdata}<extra></extra>",
            connector=dict(line=dict(color=p["border_strong"], width=1.1, dash="dot")),
            increasing=dict(marker=dict(color=p["success"], line=dict(width=0))),
            decreasing=dict(marker=dict(color=p["danger"], line=dict(width=0))),
            totals=dict(marker=dict(color=p["accent"], line=dict(width=0))),
        )
    )

    all_y = [base_value, pred_cs]
    running = base_value
    for _, sval in items:
        running += sval
        all_y.append(running)
    y_min = min(all_y) - max(4.5, (max(all_y) - min(all_y)) * 0.16)
    y_max = max(all_y) + max(4.5, (max(all_y) - min(all_y)) * 0.20)

    style_plotly(fig, mode, height=height, title=title, margin=dict(l=52, r=20, t=54, b=64))
    fig.update_yaxes(title_text="Compressive Strength (MPa)", range=[y_min, y_max])
    fig.update_xaxes(tickangle=0)
    return fig


def fig_curing_evolution(
    curve_df: pd.DataFrame,
    selected_day: float,
    selected_cs: float,
    conf_level: str,
    q_half: float,
    show_stacking: bool,
    lab_points: pd.DataFrame | None,
    mode: str = "Dark",
    height: int = 385,
) -> go.Figure:
    p = get_palette(mode)
    fig = go.Figure()

    # Shaded conformal band
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([curve_df["Curing Days"], curve_df["Curing Days"][::-1]]),
            y=np.concatenate([curve_df["Upper"], curve_df["Lower"][::-1]]),
            fill="toself",
            fillcolor=p["band90_fill"] if conf_level == "90" else p["band95_fill"],
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name=f"{conf_level}% Conformal Band (±{q_half:.2f} MPa)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=curve_df["Curing Days"],
            y=curve_df["GWO_CS"],
            mode="lines",
            line=dict(color=p["accent"], width=2.4),
            name="GWO-CatBoost",
            hovertemplate="Day %{x:.0f}<br>GWO-CatBoost: %{y:.2f} MPa<extra></extra>",
        )
    )

    if show_stacking:
        fig.add_trace(
            go.Scatter(
                x=curve_df["Curing Days"],
                y=curve_df["Stacking_CS"],
                mode="lines",
                line=dict(color=p["accent_2"], width=1.8, dash="dash"),
                name="Optuna-Stacking",
                hovertemplate="Day %{x:.0f}<br>Optuna-Stacking: %{y:.2f} MPa<extra></extra>",
            )
        )

    if lab_points is not None and not lab_points.empty:
        fig.add_trace(
            go.Scatter(
                x=lab_points["Curing Days"],
                y=lab_points["CS"],
                mode="markers",
                marker=dict(
                    color=p["text"],
                    size=8,
                    symbol="diamond",
                    line=dict(color=p["card"], width=1.0),
                ),
                name="Exact Lab Mix Obs.",
                hovertemplate="Lab Mix #%{customdata[0]} (Day %{x:.0f})<br>Actual CS: %{y:.2f} MPa<extra></extra>",
                customdata=lab_points[["Mix_ID"]].to_numpy(),
            )
        )

    # Highlight selected curing day
    fig.add_vline(
        x=selected_day,
        line_dash="dot",
        line_color=p["text_muted"],
        line_width=1.1,
    )
    fig.add_trace(
        go.Scatter(
            x=[selected_day],
            y=[selected_cs],
            mode="markers",
            marker=dict(color=p["danger"], size=11, line=dict(color=p["bg"], width=1.6)),
            name=f"Selected ({selected_day:.0f} d: {selected_cs:.2f} MPa)",
            hovertemplate="Selected Day %{x:.0f}<br>Predicted CS: %{y:.2f} MPa<extra></extra>",
        )
    )

    style_plotly(
        fig,
        mode,
        height=height,
        title="Curing Age Strength Evolution (7–90 Days)",
        margin=dict(l=52, r=20, t=54, b=52),
    )
    fig.update_xaxes(title_text="Curing Age (days)", tickvals=[7, 14, 28, 42, 56, 70, 90], range=[5, 92])
    fig.update_yaxes(title_text="Predicted CS (MPa)")
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0.0),
        margin=dict(l=52, r=20, t=52, b=76),
    )
    return fig


def fig_parametric_sweep(
    sweep_df: pd.DataFrame,
    param_name: str,
    current_val: float,
    current_cs: float,
    conf_level: str,
    q_half: float,
    show_stacking: bool,
    mode: str = "Dark",
    height: int = 330,
) -> go.Figure:
    p = get_palette(mode)
    unit = FEATURE_UNITS.get(param_name, "")
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([sweep_df["Value"], sweep_df["Value"][::-1]]),
            y=np.concatenate([sweep_df["Upper"], sweep_df["Lower"][::-1]]),
            fill="toself",
            fillcolor=p["envelope_fill"],
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name=f"{conf_level}% Conformal Band (±{q_half:.2f} MPa)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df["Value"],
            y=sweep_df["GWO_CS"],
            mode="lines",
            line=dict(color=p["accent"], width=2.3),
            name="GWO-CatBoost",
            hovertemplate=f"{param_name}: %{{x:.2f}} {unit}<br>CS: %{{y:.2f}} MPa<extra></extra>",
        )
    )
    if show_stacking:
        fig.add_trace(
            go.Scatter(
                x=sweep_df["Value"],
                y=sweep_df["Stacking_CS"],
                mode="lines",
                line=dict(color=p["accent_2"], width=1.6, dash="dash"),
                name="Optuna-Stacking",
                hovertemplate=f"{param_name}: %{{x:.2f}} {unit}<br>Stacking: %{{y:.2f}} MPa<extra></extra>",
            )
        )

    peak_idx = int(sweep_df["GWO_CS"].idxmax())
    peak_x = float(sweep_df.loc[peak_idx, "Value"])
    peak_y = float(sweep_df.loc[peak_idx, "GWO_CS"])

    fig.add_trace(
        go.Scatter(
            x=[peak_x],
            y=[peak_y],
            mode="markers+text",
            marker=dict(color=p["success"], size=10, symbol="star", line=dict(color=p["bg"], width=1)),
            text=[f"Peak {peak_y:.2f} MPa @ {peak_x:.2f}"],
            textposition="top center",
            textfont=dict(size=10, color=p["success"], family="JetBrains Mono, monospace"),
            name="Peak Predicted CS",
            hovertemplate=f"Peak @ {param_name}=%{{x:.2f}} {unit}<br>CS=%{{y:.2f}} MPa<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_val],
            y=[current_cs],
            mode="markers",
            marker=dict(color=p["danger"], size=10, line=dict(color=p["bg"], width=1.4)),
            name="Current Mix",
            hovertemplate=f"Current {param_name}=%{{x:.2f}} {unit}<br>CS=%{{y:.2f}} MPa<extra></extra>",
        )
    )

    style_plotly(
        fig,
        mode,
        height=height,
        title=f"One-Factor Parametric Sweep: {param_name} ({unit})",
        margin=dict(l=52, r=20, t=50, b=66),
    )
    fig.update_xaxes(title_text=f"{param_name} ({unit})")
    fig.update_yaxes(title_text="Predicted CS (MPa)")
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.32, xanchor="left", x=0.0))
    return fig


# ---------------------------------------------------------------------------
# TAB 2: BENCHMARKS
# ---------------------------------------------------------------------------

def fig_cv_vs_test_bars(table2_df: pd.DataFrame, mode: str = "Dark", height: int = 440) -> go.Figure:
    p = get_palette(mode)
    df_p = table2_df.sort_values("Test_R2", ascending=True).copy()

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=("(a) Coefficient of Determination (R²)", "(b) Root Mean Squared Error (RMSE, MPa)"),
    )

    fig.add_trace(
        go.Bar(
            y=df_p["Model"],
            x=df_p["CV_R2"],
            name="5-Fold Grouped CV",
            orientation="h",
            marker_color=p["accent"],
            hovertemplate="%{y} | CV R² = %{x:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=df_p["Model"],
            x=df_p["Test_R2"],
            name="Holdout Test",
            orientation="h",
            marker_color=p["accent_2"],
            hovertemplate="%{y} | Test R² = %{x:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            y=df_p["Model"],
            x=df_p["CV_RMSE"],
            name="5-Fold Grouped CV",
            orientation="h",
            marker_color=p["accent"],
            showlegend=False,
            hovertemplate="%{y} | CV RMSE = %{x:.4f} MPa<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            y=df_p["Model"],
            x=df_p["Test_RMSE"],
            name="Holdout Test",
            orientation="h",
            marker_color=p["success"],
            showlegend=True,
            hovertemplate="%{y} | Test RMSE = %{x:.4f} MPa<extra></extra>",
        ),
        row=1,
        col=2,
    )

    style_plotly(fig, mode, height=height, title="CV vs. Holdout Test Performance Comparison (All 10 Models)")
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=118, r=22, t=64, b=66),
    )
    fig.update_xaxes(title_text="R² Score", range=[0.88, 1.008], row=1, col=1)
    fig.update_xaxes(title_text="RMSE (MPa)", row=1, col=2)
    fig.update_annotations(font=dict(size=11.5, color=p["text"]))
    return fig


def fig_parity_and_residuals(
    y_train: np.ndarray,
    y_test: np.ndarray,
    oof_pred: np.ndarray,
    test_pred: np.ndarray,
    model_name: str,
    compare_name: str | None = None,
    compare_test_pred: np.ndarray | None = None,
    mode: str = "Dark",
    height: int = 410,
) -> go.Figure:
    p = get_palette(mode)
    mc = get_model_colors(mode)
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.10,
        subplot_titles=(
            f"(a) Parity Plot — {model_name} (±20% Bounds)",
            f"(b) Holdout Residual Distribution (n = {len(y_test)})",
        ),
    )

    lims = [24.0, 78.0]
    grid_l = np.linspace(lims[0], lims[1], 80)
    # ±20% envelope
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([grid_l, grid_l[::-1]]),
            y=np.concatenate([1.2 * grid_l, 0.8 * grid_l[::-1]]),
            fill="toself",
            fillcolor=p["envelope_fill"],
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="±20% Error Envelope",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=grid_l,
            y=grid_l,
            mode="lines",
            line=dict(color=p["text_muted"], width=1.4, dash="dash"),
            name="1:1 Ideal Fit",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=y_train,
            y=oof_pred,
            mode="markers",
            marker=dict(color=p["accent"], size=6, opacity=0.68),
            name=f"Train OOF (n={len(y_train)})",
            hovertemplate="Actual: %{x:.2f} | OOF Pred: %{y:.2f} MPa<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=y_test,
            y=test_pred,
            mode="markers",
            marker=dict(color=mc.get(model_name, p["danger"]), size=8, symbol="diamond", line=dict(color=p["card"], width=0.6)),
            name=f"{model_name} Test (n={len(y_test)})",
            hovertemplate="Actual: %{x:.2f} | Test Pred: %{y:.2f} MPa<extra></extra>",
        ),
        row=1,
        col=1,
    )

    r2_oof = r2_score(y_train, oof_pred)
    rmse_oof = np.sqrt(mean_squared_error(y_train, oof_pred))
    r2_te = r2_score(y_test, test_pred)
    rmse_te = np.sqrt(mean_squared_error(y_test, test_pred))

    fig.add_annotation(
        x=26.0,
        y=73.0,
        text=f"OOF: R²={r2_oof:.4f}, RMSE={rmse_oof:.2f}<br>Test: R²={r2_te:.4f}, RMSE={rmse_te:.2f}",
        showarrow=False,
        align="left",
        xanchor="left",
        bgcolor=p["card_alt"],
        bordercolor=p["border_strong"],
        borderwidth=1,
        font=dict(size=10, family="JetBrains Mono, monospace", color=p["text"]),
        row=1,
        col=1,
    )

    # Residuals histogram
    res_main = y_test - test_pred
    fig.add_trace(
        go.Histogram(
            x=res_main,
            nbinsx=12,
            name=f"{model_name} Residuals",
            marker_color=mc.get(model_name, p["danger"]),
            opacity=0.65,
            hovertemplate="Residual bin: %{x:.2f} MPa<br>Count: %{y}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    if compare_name and compare_test_pred is not None and compare_name != model_name:
        res_cmp = y_test - compare_test_pred
        fig.add_trace(
            go.Histogram(
                x=res_cmp,
                nbinsx=12,
                name=f"{compare_name} Residuals",
                marker_color=mc.get(compare_name, p["accent"]),
                opacity=0.45,
                hovertemplate="Residual bin: %{x:.2f} MPa<br>Count: %{y}<extra></extra>",
            ),
            row=1,
            col=2,
        )
    fig.add_vline(x=0.0, line_dash="dash", line_color=p["text_muted"], line_width=1.3, row=1, col=2)

    style_plotly(fig, mode, height=height, margin=dict(l=54, r=20, t=54, b=72))
    fig.update_layout(
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="Observed CS (MPa)", range=lims, row=1, col=1)
    fig.update_yaxes(title_text="Predicted CS (MPa)", range=lims, row=1, col=1)
    fig.update_xaxes(title_text="Residual: Actual − Predicted (MPa)", row=1, col=2)
    fig.update_yaxes(title_text="Frequency", row=1, col=2)
    fig.update_annotations(font=dict(size=11.5, color=p["text"]))
    return fig


def fig_samplewise_residuals(
    y_train: np.ndarray,
    y_test: np.ndarray,
    oof_pred: np.ndarray,
    test_pred: np.ndarray,
    model_name: str,
    mode: str = "Dark",
    height: int = 440,
) -> go.Figure:
    p = get_palette(mode)
    n_tr, n_te = len(y_train), len(y_test)
    idx_tr = np.arange(1, n_tr + 1)
    idx_te = np.arange(n_tr + 1, n_tr + n_te + 1)
    y_all = np.concatenate([y_train, y_test])
    idx_all = np.arange(1, n_tr + n_te + 1)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.66, 0.34],
    )

    fig.add_trace(
        go.Scatter(
            x=idx_all,
            y=y_all,
            mode="markers",
            marker=dict(color=p["text_muted"], size=4.5, symbol="square"),
            name="Observed CS",
            hovertemplate="Index %{x} | Actual: %{y:.2f} MPa<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx_tr,
            y=oof_pred,
            mode="markers",
            marker=dict(color=p["accent"], size=4.8, opacity=0.82),
            name="OOF Pred (Train)",
            hovertemplate="Train Index %{x} | OOF Pred: %{y:.2f} MPa<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx_te,
            y=test_pred,
            mode="markers",
            marker=dict(color=p["accent_2"], size=6.2, symbol="triangle-up"),
            name="Pred (Holdout Test)",
            hovertemplate="Test Index %{x} | Pred: %{y:.2f} MPa<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=idx_tr,
            y=y_train - oof_pred,
            marker_color=hex_to_rgba(p["accent"], 0.72),
            name="Train OOF Residual",
            hovertemplate="Train Index %{x} | Residual: %{y:+.2f} MPa<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=idx_te,
            y=y_test - test_pred,
            marker_color=hex_to_rgba(p["accent_2"], 0.85),
            name="Test Residual",
            hovertemplate="Test Index %{x} | Residual: %{y:+.2f} MPa<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.add_vline(x=n_tr + 0.5, line_dash="dash", line_color=p["border_strong"], line_width=1.4)
    fig.add_hline(y=0.0, line_dash="dot", line_color=p["text_muted"], line_width=1.0, row=2, col=1)

    te_rmse = float(np.sqrt(mean_squared_error(y_test, test_pred)))
    style_plotly(
        fig,
        mode,
        height=height,
        title=f"Sample-Wise Observed vs. Predicted & Residuals — {model_name} (Test RMSE = {te_rmse:.4f} MPa)",
        margin=dict(l=54, r=20, t=54, b=72),
    )
    fig.update_yaxes(title_text="CS (MPa)", row=1, col=1)
    fig.update_yaxes(title_text="Residual (MPa)", row=2, col=1)
    fig.update_xaxes(title_text=f"Sample Index (Train OOF: 1–{n_tr} | Holdout Test: {n_tr+1}–{n_tr+n_te})", row=2, col=1)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5))
    return fig


def fig_taylor_diagram(
    y_ref: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    split_label: str = "Holdout Test",
    mode: str = "Dark",
    height: int = 415,
) -> go.Figure:
    p = get_palette(mode)
    mc = get_model_colors(mode)
    std_ref = float(np.std(y_ref, ddof=1))
    r_max = std_ref * 1.28

    fig = go.Figure()

    # Reference SD arc
    thetas = np.linspace(0, 90, 120)
    fig.add_trace(
        go.Scatterpolar(
            r=np.full_like(thetas, std_ref),
            theta=thetas,
            mode="lines",
            line=dict(color=p["text_muted"], width=1.1, dash="dash"),
            name="Ref. SD Arc",
            hoverinfo="skip",
        )
    )

    # Observed reference point
    fig.add_trace(
        go.Scatterpolar(
            r=[std_ref],
            theta=[0.0],
            mode="markers",
            marker=dict(color=p["text"], size=13, symbol="star"),
            name=f"Observed (SD={std_ref:.2f})",
            hovertemplate=f"Observed<br>SD = {std_ref:.3f} MPa<br>r = 1.0000<extra></extra>",
        )
    )

    plot_order = ["GWO-CatBoost", "Optuna-Stacking", "XGB", "CatB", "GBR", "RF", "SVR"]
    symbols = ["circle", "triangle-up", "square", "diamond", "cross", "triangle-down", "x"]
    for m, sym in zip(plot_order, symbols):
        if m not in preds_dict:
            continue
        pred = preds_dict[m]
        std_p = float(np.std(pred, ddof=1))
        r_val = float(np.clip(np.corrcoef(y_ref, pred)[0, 1], -1.0, 1.0))
        theta_deg = float(np.degrees(np.arccos(r_val)))
        fig.add_trace(
            go.Scatterpolar(
                r=[std_p],
                theta=[theta_deg],
                mode="markers",
                marker=dict(
                    color=mc.get(m, p["accent"]),
                    size=10.5 if m in ("GWO-CatBoost", "Optuna-Stacking") else 8.5,
                    symbol=sym,
                    line=dict(color=p["card"], width=0.8),
                ),
                name=m,
                hovertemplate=f"{m}<br>SD = {std_p:.3f} MPa<br>r = {r_val:.4f}<extra></extra>",
            )
        )

    corr_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0]
    fig.update_layout(
        template=p["plotly_template"],
        height=height,
        paper_bgcolor=p["card"],
        font=dict(color=p["text"], family="Inter, sans-serif", size=11.5),
        title=dict(text=f"Polar Taylor Diagram ({split_label})", x=0.02, font=dict(size=13, color=p["text"])),
        polar=dict(
            bgcolor=p["card"],
            sector=[0, 90],
            radialaxis=dict(
                range=[0, r_max],
                gridcolor=p["grid"],
                linecolor=p["border_strong"],
                tickfont=dict(size=9.5, color=p["text_muted"]),
                title=dict(text="SD (MPa)", font=dict(size=10.5, color=p["text"])),
            ),
            angularaxis=dict(
                direction="counterclockwise",
                rotation=0,
                tickmode="array",
                tickvals=[float(np.degrees(np.arccos(c))) for c in corr_ticks],
                ticktext=[f"{c:.2f}" for c in corr_ticks],
                gridcolor=p["grid"],
                linecolor=p["border_strong"],
                tickfont=dict(size=9.5, color=p["text_muted"]),
            ),
        ),
        legend=dict(x=1.02, y=0.98, bgcolor="rgba(0,0,0,0)", font=dict(size=10.5, color=p["text_muted"])),
        margin=dict(l=46, r=120, t=54, b=42),
    )
    return fig


def fig_rec_curve(
    y_ref: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    split_label: str = "Holdout Test",
    mode: str = "Dark",
    height: int = 415,
) -> go.Figure:
    p = get_palette(mode)
    mc = get_model_colors(mode)
    tol_grid = np.linspace(0.0, 5.0, 220)
    plot_order = ["GWO-CatBoost", "Optuna-Stacking", "XGB", "CatB", "GBR", "RF", "SVR"]

    fig = go.Figure()
    for m in plot_order:
        if m not in preds_dict:
            continue
        ae = np.abs(y_ref - preds_dict[m])
        acc = (ae[:, None] <= tol_grid[None, :]).mean(axis=0)
        fig.add_trace(
            go.Scatter(
                x=tol_grid,
                y=acc,
                mode="lines",
                line=dict(
                    color=mc.get(m, p["accent"]),
                    width=2.6 if m in ("GWO-CatBoost", "Optuna-Stacking") else 1.5,
                ),
                name=m,
                hovertemplate=f"{m}<br>Tol ≤ %{{x:.2f}} MPa: %{{y:.1%}}<extra></extra>",
            )
        )

    style_plotly(
        fig,
        mode,
        height=height,
        title=f"REC Curve — Error Tolerance Accuracy ({split_label})",
        margin=dict(l=54, r=20, t=54, b=52),
    )
    fig.update_xaxes(title_text="Absolute Error Tolerance (MPa)", range=[0, 5.0])
    fig.update_yaxes(title_text="Fraction Within Tolerance", range=[0, 1.04], tickformat=".0%")
    fig.update_layout(legend=dict(x=0.66, y=0.04, yanchor="bottom", xanchor="left"))
    return fig


def fig_gwo_convergence(gwo_curve: list[float], mode: str = "Dark", height: int = 330) -> go.Figure:
    p = get_palette(mode)
    iters = list(range(1, len(gwo_curve) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=gwo_curve,
            mode="lines+markers",
            line=dict(color=p["danger"], width=2.4),
            marker=dict(size=7, color=p["danger"], line=dict(color=p["card"], width=1)),
            name="Best Inner CV RMSE",
            hovertemplate="Iter %{x}<br>Best Inner CV RMSE: %{y:.4f} MPa<extra></extra>",
        )
    )
    fig.add_annotation(
        x=iters[-1],
        y=gwo_curve[-1],
        text=f"Optimum: {gwo_curve[-1]:.4f} MPa",
        showarrow=True,
        arrowhead=2,
        ax=-58,
        ay=-28,
        font=dict(size=10.5, family="JetBrains Mono, monospace", color=p["text"]),
        bgcolor=p["card_alt"],
        bordercolor=p["border_strong"],
    )
    style_plotly(fig, mode, height=height, title="GWO-CatBoost 15-Iteration Convergence Curve", margin=dict(l=56, r=24, t=50, b=48))
    fig.update_xaxes(title_text="Iteration", dtick=1)
    fig.update_yaxes(title_text="Best Inner CV RMSE (MPa)")
    return fig


def fig_ridge_weights(weights: dict[str, float], mode: str = "Dark", height: int = 330) -> go.Figure:
    p = get_palette(mode)
    names = list(weights.keys())
    vals = [weights[k] for k in names]
    colors = [p["accent"] if v > 0 else p["border_strong"] for v in vals]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker_color=colors,
            text=[f"{v:.4f}" for v in vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color=p["text"]),
            hovertemplate="%{x}: Ridge weight = %{y:.4f}<extra></extra>",
        )
    )
    style_plotly(fig, mode, height=height, title="Optuna-Stacking Positive Ridge Meta-Weights", margin=dict(l=54, r=20, t=50, b=48))
    fig.update_yaxes(title_text="Meta-Learner Weight (α=1.0, positive=True)", range=[0, 1.18])
    fig.update_xaxes(title_text="Optuna-Tuned Base Learner")
    return fig


def fig_conformal_bands(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    q90: float,
    q95: float,
    model_name: str = "GWO-CatBoost",
    mode: str = "Dark",
    height: int = 390,
) -> go.Figure:
    p = get_palette(mode)
    order = np.argsort(y_test)
    x_idx = np.arange(1, len(y_test) + 1)
    yp = y_pred[order]
    yt = y_test[order]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_idx, x_idx[::-1]]),
            y=np.concatenate([yp + q95, (yp - q95)[::-1]]),
            fill="toself",
            fillcolor=p["band95_fill"],
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name=f"95% Conformal Band (±{q95:.2f} MPa)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_idx, x_idx[::-1]]),
            y=np.concatenate([yp + q90, (yp - q90)[::-1]]),
            fill="toself",
            fillcolor=p["band90_fill"],
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name=f"90% Conformal Band (±{q90:.2f} MPa)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_idx,
            y=yp,
            mode="lines+markers",
            line=dict(color=p["danger"], width=1.8),
            marker=dict(size=4.5, color=p["danger"]),
            name=f"{model_name} Prediction",
            hovertemplate="Rank %{x} | Pred: %{y:.2f} MPa<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_idx,
            y=yt,
            mode="markers",
            marker=dict(size=6, color=p["text"], line=dict(color=p["card"], width=0.6)),
            name="Actual CS (Test)",
            hovertemplate="Rank %{x} | Actual: %{y:.2f} MPa<extra></extra>",
        )
    )

    style_plotly(
        fig,
        mode,
        height=height,
        title=f"OOF-Calibrated Conformal Prediction Intervals — {model_name} (Holdout Test, n = {len(y_test)})",
        margin=dict(l=54, r=20, t=54, b=72),
    )
    fig.update_xaxes(title_text="Holdout Test Sample Rank (Sorted by Actual CS)")
    fig.update_yaxes(title_text="Compressive Strength (MPa)")
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5))
    return fig


def fig_regime_error(
    df_test: pd.DataFrame,
    y_pred_test: np.ndarray,
    factor: str,
    mode: str = "Dark",
    height: int = 340,
) -> go.Figure:
    p = get_palette(mode)
    work = df_test.copy()
    work["AE"] = np.abs(work["CS"] - y_pred_test)
    stats_df = work.groupby(factor)["AE"].agg(["mean", "median", "count"]).reset_index()
    x_labels = [f"{v:g} (n={int(n)})" for v, n in zip(stats_df[factor], stats_df["count"])]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=stats_df["mean"],
            name="MAE (MPa)",
            marker_color=p["accent"],
            text=[f"{v:.3f}" for v in stats_df["mean"]],
            textposition="outside",
            textfont=dict(size=10, family="JetBrains Mono, monospace", color=p["text"]),
            hovertemplate="%{x}<br>MAE: %{y:.4f} MPa<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=stats_df["median"],
            name="Median AE (MPa)",
            marker_color=p["accent_2"],
            text=[f"{v:.3f}" for v in stats_df["median"]],
            textposition="outside",
            textfont=dict(size=10, family="JetBrains Mono, monospace", color=p["text"]),
            hovertemplate="%{x}<br>Median AE: %{y:.4f} MPa<extra></extra>",
        )
    )

    y_top = max(float(stats_df["mean"].max()), float(stats_df["median"].max())) * 1.32
    style_plotly(
        fig,
        mode,
        height=height,
        title=f"Regime-Wise Holdout Error Diagnostics — {factor} (GWO-CatBoost)",
        margin=dict(l=54, r=20, t=50, b=52),
    )
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))
    fig.update_yaxes(title_text="Absolute Error (MPa)", range=[0, y_top])
    fig.update_xaxes(title_text=f"{factor} ({FEATURE_UNITS.get(factor, '')})")
    return fig


# ---------------------------------------------------------------------------
# TAB 3: EXPLAINABILITY
# ---------------------------------------------------------------------------

def fig_global_shap_bar(table7_df: pd.DataFrame, mode: str = "Dark", height: int = 340) -> go.Figure:
    p = get_palette(mode)
    df_p = table7_df.sort_values("Mean_Abs_SHAP (MPa)", ascending=True)
    fig = go.Figure(
        go.Bar(
            y=df_p["Feature"],
            x=df_p["Mean_Abs_SHAP (MPa)"],
            orientation="h",
            marker_color=p["accent"],
            text=[
                f"{m:.4f} MPa ({pct:.2f}%)"
                for m, pct in zip(df_p["Mean_Abs_SHAP (MPa)"], df_p["Relative_Importance (%)"])
            ],
            textposition="outside",
            textfont=dict(size=10.5, family="JetBrains Mono, monospace", color=p["text"]),
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f} MPa<extra></extra>",
        )
    )
    style_plotly(fig, mode, height=height, title="(a) Global Feature Importance (Table 7, n = 192)", margin=dict(l=98, r=28, t=50, b=48))
    fig.update_xaxes(title_text="Mean |SHAP Value| (MPa)", range=[0, float(df_p["Mean_Abs_SHAP (MPa)"].max()) * 1.48])
    return fig


def fig_shap_beeswarm(
    shap_full: np.ndarray,
    df_full: pd.DataFrame,
    ordered_features: list[str],
    mode: str = "Dark",
    height: int = 360,
) -> go.Figure:
    p = get_palette(mode)
    rng = np.random.RandomState(42)
    fig = go.Figure()

    # Plot lowest to highest so top feature sits at top
    rev_feats = list(reversed(ordered_features))
    for row_idx, feat in enumerate(rev_feats):
        col_idx = FEATURES.index(feat)
        sv = shap_full[:, col_idx]
        fv = df_full[feat].to_numpy(dtype=float)
        fv_norm = (fv - fv.min()) / max(fv.max() - fv.min(), 1e-9)

        # Deterministic density-like vertical jitter
        bins = np.histogram_bin_edges(sv, bins=18)
        bidx = np.digitize(sv, bins)
        jitter = np.zeros_like(sv)
        for b in np.unique(bidx):
            mask = bidx == b
            cnt = int(mask.sum())
            spread = min(0.32, 0.04 * np.sqrt(cnt))
            jitter[mask] = rng.uniform(-spread, spread, size=cnt)

        fig.add_trace(
            go.Scatter(
                x=sv,
                y=row_idx + jitter,
                mode="markers",
                marker=dict(
                    size=5.8,
                    color=fv_norm,
                    colorscale="RdBu_r",
                    cmin=0.0,
                    cmax=1.0,
                    opacity=0.86,
                    showscale=(row_idx == len(rev_feats) - 1),
                    colorbar=dict(
                        title=dict(text="Feature<br>Value", side="top", font=dict(size=10, color=p["text_muted"])),
                        tickvals=[0, 1],
                        ticktext=["Low", "High"],
                        thickness=12,
                        len=0.78,
                        tickfont=dict(size=9.5, color=p["text_muted"]),
                    ),
                ),
                name=feat,
                showlegend=False,
                customdata=np.column_stack([df_full["Mix_ID"], fv, df_full["CS"]]),
                hovertemplate=(
                    f"{feat} = %{{customdata[1]:g}} {FEATURE_UNITS[feat]}<br>"
                    "SHAP: %{x:+.4f} MPa<br>"
                    "Mix #%{customdata[0]:.0f} | Actual CS: %{customdata[2]:.2f} MPa<extra></extra>"
                ),
            )
        )

    fig.add_vline(x=0.0, line_dash="dash", line_color=p["zero_line"], line_width=1.2)
    style_plotly(fig, mode, height=height, title="(b) Interactive SHAP Beeswarm Summary (n = 192)", margin=dict(l=98, r=56, t=50, b=48))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(rev_feats))), ticktext=rev_feats)
    fig.update_xaxes(title_text="SHAP Value (Impact on Predicted CS, MPa)")
    return fig


def fig_shap_dependence(
    shap_full: np.ndarray,
    df_full: pd.DataFrame,
    primary_feat: str,
    inter_feat: str,
    mode: str = "Dark",
    height: int = 380,
) -> go.Figure:
    p = get_palette(mode)
    idx_p = FEATURES.index(primary_feat)
    x_vals = df_full[primary_feat].to_numpy(dtype=float)
    y_vals = shap_full[:, idx_p]
    c_vals = df_full[inter_feat].to_numpy(dtype=float)

    # Small horizontal jitter so discrete levels don't completely overlap
    span = float(x_vals.max() - x_vals.min())
    rng = np.random.RandomState(42)
    x_jit = x_vals + rng.uniform(-0.015 * span, 0.015 * span, size=len(x_vals))

    fig = go.Figure(
        go.Scatter(
            x=x_jit,
            y=y_vals,
            mode="markers",
            marker=dict(
                size=7.5,
                color=c_vals,
                colorscale="Plasma" if mode == "Dark" else "Viridis",
                opacity=0.88,
                line=dict(color=p["card"], width=0.5),
                colorbar=dict(
                    title=dict(text=f"{inter_feat}<br>({FEATURE_UNITS[inter_feat]})", font=dict(size=10, color=p["text_muted"])),
                    thickness=12,
                    tickfont=dict(size=9.5, color=p["text_muted"]),
                ),
            ),
            customdata=np.column_stack([df_full["Mix_ID"], x_vals, c_vals, df_full["CS"]]),
            hovertemplate=(
                f"Mix #%{{customdata[0]:.0f}}<br>"
                f"{primary_feat}: %{{customdata[1]:g}} {FEATURE_UNITS[primary_feat]}<br>"
                f"{inter_feat}: %{{customdata[2]:g}} {FEATURE_UNITS[inter_feat]}<br>"
                "SHAP: %{y:+.4f} MPa<br>"
                "Actual CS: %{customdata[3]:.2f} MPa<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color=p["zero_line"], line_width=1.0)
    style_plotly(
        fig,
        mode,
        height=height,
        title=f"SHAP Dependence: {primary_feat} (colored by {inter_feat})",
        margin=dict(l=54, r=64, t=50, b=48),
    )
    fig.update_xaxes(title_text=f"{primary_feat} ({FEATURE_UNITS[primary_feat]})")
    fig.update_yaxes(title_text=f"SHAP Value for {primary_feat} (MPa)")
    return fig


def fig_pdp_ice_grid(xai: dict[str, np.ndarray], mode: str = "Dark", height: int = 560) -> go.Figure:
    p = get_palette(mode)
    fig = make_subplots(
        rows=2,
        cols=2,
        horizontal_spacing=0.09,
        vertical_spacing=0.16,
        subplot_titles=[f"({chr(97+i)}) {f} ({FEATURE_UNITS[f]})" for i, f in enumerate(FEATURES)],
    )

    ice_color = hex_to_rgba(p["accent"], 0.16)
    for i, feat in enumerate(FEATURES):
        r, c = (i // 2) + 1, (i % 2) + 1
        grid = xai[f"pdp_grid_{i}"]
        pdp_m = xai[f"pdp_mean_{i}"]
        ice = xai[f"ice_{i}"]

        # Add subset of ICE curves cleanly as one NaN-separated trace (super fast rendering)
        xs_ice = []
        ys_ice = []
        for k in range(ice.shape[0]):
            xs_ice.extend(grid.tolist())
            xs_ice.append(None)
            ys_ice.extend(ice[k].tolist())
            ys_ice.append(None)

        fig.add_trace(
            go.Scatter(
                x=xs_ice,
                y=ys_ice,
                mode="lines",
                line=dict(color=ice_color, width=0.9),
                hoverinfo="skip",
                name="ICE Curves (n=80)" if i == 0 else None,
                showlegend=(i == 0),
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=pdp_m,
                mode="lines",
                line=dict(color=p["danger"], width=2.8),
                name="PDP Mean" if i == 0 else None,
                showlegend=(i == 0),
                hovertemplate=f"{feat}: %{{x:.2f}}<br>Mean PDP CS: %{{y:.2f}} MPa<extra></extra>",
            ),
            row=r,
            col=c,
        )
        fig.update_xaxes(title_text=f"{feat} ({FEATURE_UNITS[feat]})", row=r, col=c)
        fig.update_yaxes(title_text="Predicted CS (MPa)", row=r, col=c)

    style_plotly(fig, mode, height=height, title="Partial Dependence (PDP) & Individual Conditional Expectation (ICE) Curves", margin=dict(l=54, r=20, t=64, b=66))
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.14, xanchor="center", x=0.5))
    fig.update_annotations(font=dict(size=11.5, color=p["text"]))
    return fig


def fig_pdp_2d_contour(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    feat_x: str,
    feat_y: str,
    mode: str = "Dark",
    height: int = 390,
) -> go.Figure:
    p = get_palette(mode)
    fig = go.Figure(
        go.Contour(
            x=gx,
            y=gy,
            z=gz,
            colorscale=p["seq_scale"],
            contours=dict(showlabels=True, labelfont=dict(size=9.5, color="white")),
            colorbar=dict(
                title=dict(text="Predicted<br>CS (MPa)", font=dict(size=10, color=p["text_muted"])),
                thickness=13,
                tickfont=dict(size=9.5, color=p["text_muted"]),
            ),
            hovertemplate=(
                f"{feat_x}: %{{x:.2f}} {FEATURE_UNITS[feat_x]}<br>"
                f"{feat_y}: %{{y:.2f}} {FEATURE_UNITS[feat_y]}<br>"
                "Mean Pred CS: %{z:.2f} MPa<extra></extra>"
            ),
        )
    )
    style_plotly(
        fig,
        mode,
        height=height,
        title=f"2D Synergy Surface: {feat_x} × {feat_y}",
        margin=dict(l=56, r=60, t=50, b=50),
    )
    fig.update_xaxes(title_text=f"{feat_x} ({FEATURE_UNITS[feat_x]})")
    fig.update_yaxes(title_text=f"{feat_y} ({FEATURE_UNITS[feat_y]})")
    return fig


def fig_instance_shap_heatmap(
    shap_test: np.ndarray,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    base_value: float,
    df_test: pd.DataFrame,
    mode: str = "Dark",
    height: int = 470,
) -> go.Figure:
    p = get_palette(mode)
    order = np.argsort(y_pred_test)
    shap_ord = shap_test[order].T  # (4, 40)
    y_obs_ord = y_test[order]
    y_pred_ord = y_pred_test[order]
    mix_labels = [f"M{int(m)}" for m in df_test["Mix_ID"].to_numpy()[order]]
    x_pos = np.arange(1, len(order) + 1)

    vmax = float(np.max(np.abs(shap_ord)))
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.36, 0.64],
    )

    fig.add_trace(
        go.Scatter(
            x=x_pos,
            y=y_pred_ord,
            mode="lines+markers",
            line=dict(color=p["accent"], width=1.8),
            marker=dict(size=4.5, color=p["accent"]),
            name="GWO-CatBoost Pred",
            customdata=mix_labels,
            hovertemplate="Rank %{x} (%{customdata})<br>Pred: %{y:.2f} MPa<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_pos,
            y=y_obs_ord,
            mode="markers",
            marker=dict(size=5.8, color=p["accent_2"], symbol="triangle-up"),
            name="Actual CS",
            customdata=mix_labels,
            hovertemplate="Rank %{x} (%{customdata})<br>Actual: %{y:.2f} MPa<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=base_value, line_dash="dash", line_color=p["text_muted"], line_width=1.0, row=1, col=1)

    fig.add_trace(
        go.Heatmap(
            z=shap_ord,
            x=x_pos,
            y=FEATURES,
            zmin=-vmax,
            zmax=vmax,
            colorscale=p["div_scale"],
            colorbar=dict(
                title=dict(text="SHAP<br>(MPa)", font=dict(size=10, color=p["text_muted"])),
                len=0.58,
                y=0.29,
                thickness=12,
                tickfont=dict(size=9.5, color=p["text_muted"]),
            ),
            hovertemplate="Rank %{x} | %{y}<br>SHAP: %{z:+.4f} MPa<extra></extra>",
        ),
        row=2,
        col=1,
    )

    style_plotly(
        fig,
        mode,
        height=height,
        title="Instance-Level SHAP Attribution Heatmap Across Holdout Test Samples (n = 40, Sorted by Predicted CS)",
        margin=dict(l=92, r=60, t=54, b=52),
    )
    fig.update_yaxes(title_text="CS (MPa)", row=1, col=1)
    fig.update_xaxes(title_text="Holdout Test Samples (Lowest to Highest Predicted CS)", row=2, col=1)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0))
    return fig


# ---------------------------------------------------------------------------
# TAB 4: DATASET
# ---------------------------------------------------------------------------

def fig_correlation_heatmap(df: pd.DataFrame, mode: str = "Dark", height: int = 410) -> go.Figure:
    p = get_palette(mode)
    cols = ["PET", "FA", "SS", "SP", "Curing Days", "CS"]
    corr = df[cols].corr().to_numpy()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    z_masked = np.where(mask, np.nan, corr)
    text_mat = np.where(mask, "", np.vectorize(lambda v: f"{v:.2f}")(corr))

    fig = go.Figure(
        go.Heatmap(
            z=z_masked,
            x=cols,
            y=cols,
            zmin=-1.0,
            zmax=1.0,
            colorscale=p["div_scale"],
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=11.5, family="JetBrains Mono, monospace"),
            colorbar=dict(
                title=dict(text="Pearson r", font=dict(size=10, color=p["text_muted"])),
                thickness=12,
                tickfont=dict(size=9.5, color=p["text_muted"]),
            ),
            hovertemplate="%{y} vs %{x}<br>r = %{z:.4f}<extra></extra>",
        )
    )
    style_plotly(
        fig,
        mode,
        height=height,
        title="Pearson Correlation Matrix (PET–FA Substitution Identity r = −1.00)",
        margin=dict(l=84, r=52, t=54, b=52),
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_distributions_grid(df: pd.DataFrame, mode: str = "Dark", height: int = 470) -> go.Figure:
    p = get_palette(mode)
    meta = [
        ("PET", "PET (kg/m³)", p["accent"]),
        ("FA", "FA (kg/m³)", p["accent_2"]),
        ("SS", "SS (kg/m³)", p["success"]),
        ("SP", "SP (kg/m³)", p["purple"]),
        ("Curing Days", "Curing Days", p["warning"]),
        ("CS", "CS (MPa)", p["danger"]),
    ]
    fig = make_subplots(
        rows=2,
        cols=3,
        horizontal_spacing=0.08,
        vertical_spacing=0.18,
        subplot_titles=[f"({chr(97+i)}) {c}" for i, (c, _, _) in enumerate(meta)],
    )

    for i, (col, xlabel, color) in enumerate(meta):
        r, c = (i // 3) + 1, (i % 3) + 1
        if col == "CS":
            vals = df[col].to_numpy(dtype=float)
            fig.add_trace(
                go.Histogram(
                    x=vals,
                    nbinsx=16,
                    histnorm="probability density",
                    marker_color=hex_to_rgba(color, 0.65),
                    marker_line_color=p["card"],
                    marker_line_width=0.6,
                    showlegend=False,
                    hovertemplate="CS: %{x:.1f} MPa<br>Density: %{y:.4f}<extra></extra>",
                ),
                row=r,
                col=c,
            )
            kde = gaussian_kde(vals)
            gx = np.linspace(vals.min() - 2, vals.max() + 2, 120)
            fig.add_trace(
                go.Scatter(
                    x=gx,
                    y=kde(gx),
                    mode="lines",
                    line=dict(color=color, width=2.2),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=r,
                col=c,
            )
            fig.update_yaxes(title_text="Density", row=r, col=c)
        else:
            counts = df[col].value_counts().sort_index()
            fig.add_trace(
                go.Bar(
                    x=[f"{v:g}" for v in counts.index],
                    y=counts.values,
                    marker_color=color,
                    text=[str(int(v)) for v in counts.values],
                    textposition="outside",
                    textfont=dict(size=9.5, family="JetBrains Mono, monospace", color=p["text"]),
                    showlegend=False,
                    hovertemplate=f"{col}=%{{x}}<br>Count: %{{y}}<extra></extra>",
                ),
                row=r,
                col=c,
            )
            fig.update_yaxes(title_text="Count", range=[0, float(counts.max()) * 1.24], row=r, col=c)
        fig.update_xaxes(title_text=xlabel, row=r, col=c)

    style_plotly(fig, mode, height=height, title="Experimental Design & Target Distributions (n = 192, 48 Full-Factorial Mixes)", margin=dict(l=48, r=20, t=62, b=52))
    fig.update_annotations(font=dict(size=11, color=p["text"]))
    return fig


def fig_bivariate_kde(
    df: pd.DataFrame,
    xai: dict[str, np.ndarray],
    feature: str,
    mode: str = "Dark",
    height: int = 410,
) -> go.Figure:
    p = get_palette(mode)
    idx = FEATURES.index(feature)
    kx = xai[f"kde_x_{idx}"]
    ky = xai[f"kde_y_{idx}"]
    kz = xai[f"kde_z_{idx}"]

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=kx,
            y=ky,
            z=kz,
            colorscale=p["kde_scale"],
            ncontours=10,
            showscale=False,
            line=dict(width=0.4, color=hex_to_rgba(p["accent"], 0.35)),
            hoverinfo="skip",
        )
    )

    for split_name, col, sym in [
        ("Train", p["text"], "circle"),
        ("Holdout Test", p["accent_2"], "diamond"),
    ]:
        sub = df[df["Split"] == split_name]
        fig.add_trace(
            go.Scatter(
                x=sub[feature],
                y=sub["CS"],
                mode="markers",
                marker=dict(size=6.5 if split_name == "Holdout Test" else 5.2, color=col, symbol=sym, opacity=0.82, line=dict(color=p["card"], width=0.5)),
                name=f"{split_name} (n={len(sub)})",
                customdata=sub[["Mix_ID"]].to_numpy(),
                hovertemplate=f"Mix #%{{customdata[0]:.0f}} ({split_name})<br>{feature}: %{{x:g}} {FEATURE_UNITS[feature]}<br>CS: %{{y:.2f}} MPa<extra></extra>",
            )
        )

    style_plotly(
        fig,
        mode,
        height=height,
        title=f"Bivariate KDE Density Contour: {feature} vs. Compressive Strength",
        margin=dict(l=54, r=20, t=54, b=52),
    )
    fig.update_xaxes(title_text=f"{feature} ({FEATURE_UNITS[feature]})")
    fig.update_yaxes(title_text="Compressive Strength (MPa)")
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0))
    return fig
