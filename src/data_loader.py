"""Cached loaders for precomputed artifacts and native zero-pickle models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import streamlit as st
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
ART_DIR = ROOT / "artifacts"


@st.cache_resource(show_spinner=False)
def load_gwo_model() -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(str(ART_DIR / "gwo_catboost.cbm"))
    return model


@st.cache_resource(show_spinner=False)
def load_tree_explainer() -> shap.TreeExplainer:
    return shap.TreeExplainer(load_gwo_model())


@st.cache_resource(show_spinner=False)
def load_stacking_models() -> dict[str, Any]:
    xgb_model = XGBRegressor()
    xgb_model.load_model(str(ART_DIR / "optuna_xgb.json"))

    lgbm_booster = lgb.Booster(model_file=str(ART_DIR / "optuna_lgbm.txt"))

    with open(ART_DIR / "stacking_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    return {
        "xgb": xgb_model,
        "lgbm": lgbm_booster,
        "meta": meta,
    }


@st.cache_data(show_spinner=False)
def load_cleaned_data() -> pd.DataFrame:
    return pd.read_csv(ART_DIR / "cleaned_data.csv")


@st.cache_data(show_spinner=False)
def load_locked_tables() -> dict[str, Any]:
    with open(ART_DIR / "locked_tables.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_eval_predictions() -> dict[str, np.ndarray]:
    with np.load(ART_DIR / "eval_predictions.npz", allow_pickle=False) as npz:
        return {k: npz[k].copy() for k in npz.files}


@st.cache_data(show_spinner=False)
def load_xai_precomputed() -> dict[str, np.ndarray]:
    with np.load(ART_DIR / "xai_precomputed.npz", allow_pickle=False) as npz:
        return {k: npz[k].copy() for k in npz.files}
