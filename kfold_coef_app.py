"""
kfold_coef_app.py — Subcutaneous PK prediction app (B-only K-Fold ensemble)
===========================================================================
Loads the 5 fold B(coef) models trained by coef_surrogate_B_only.py and
predicts using the ensemble mean.
Prerequisite: run `python coef_surrogate_B_only.py` to create outputs_B_only/
Run:          streamlit run kfold_coef_app.py
"""

import matplotlib
import matplotlib.pyplot as plt
import io
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from pathlib import Path

# BA 계산 모듈 (SimBiology 로직 이식). 같은 폴더에 bioavailability.py 필요.
try:
    from bioavailability import (compute_bioavailability, fit_biexp,
                                  compute_pk_metrics_ci)
    from drug_pk_params import DRUG_PARAMS
    _BA_AVAILABLE = True
except Exception:
    _BA_AVAILABLE = False
    DRUG_PARAMS = {"IgG": {}, "ALB": {}, "INS": {}}

BASE_DIR    = Path(__file__).resolve().parent
OUTPUT_DIR  = BASE_DIR / "outputs_kfold"
FOLDS_DIR   = OUTPUT_DIR / "folds"

PARAM_NAMES  = ["Lp_ve", "K", "p_le", "sigma_ve", "sigma_le",
                "p_ve", "D_gel", "k_decay", "kf_m", "kr_m"]
OUTPUT_NAMES = ["c_lymph", "c_vessel", "c_decay", "c_ecm"]
LOG_TRANSFORM_PARAMS = {"K", "p_le", "p_ve", "D_gel", "k_decay", "kr_m"}
N_PARAMS  = 10
N_OUTPUTS = 4

# === Model structure (must match coef_surrogate_B_only.py) ===
HIDDEN_DIMS = [128, 256, 256, 128]
L2          = 1e-4

# ── 예측구간(Conformal Prediction) 설정 ──
# 밴드 = 예측값 ± conformal 폭. honest 5-fold OOF 잔차(380케이스)로 보정된
# split-conformal 분위수를 사용한다 → marginal coverage 95%/99% 보장.
# (검증: 100회 split에서 명목 95%→실측 94.6~94.9%, 99%→98.8~99.0%)
# 옛 방식(앙상블 σ×1.96/2.58)은 명목 95%가 실측 55%로 과신 → 폐기.
_CONF_ALPHA = {0.95: 0.24, 0.99: 0.10}   # 95%(안쪽) 진하게, 99%(바깥) 연하게

CONF_PATH = BASE_DIR / "conformal_quantiles.npz"
OOF_PATH  = BASE_DIR / "outputs_B_only" / "oof_predictions.npz"


def _conformal_q(absres, level):
    """유한표본 보정 split-conformal 분위수.  k = ceil((n+1)(1-alpha))"""
    n = absres.shape[0]
    k = int(np.ceil((n + 1) * level))
    if k > n:                       # 표본 부족 → 최댓값(보수적)
        return absres.max(axis=0)
    return np.sort(absres, axis=0)[k - 1]


def build_conformal(oof_path=None, out_path=None):
    """honest 5-fold OOF 잔차에서 conformal 분위수를 계산한다.

    A+B 앙상블용으로 보정된 분위수를 B-only에 쓰면 구간이 좁아져 coverage가
    깨지므로, 이 앱이 쓰는 모델(outputs_B_only)의 OOF 잔차로 직접 보정한다.
    계산 결과는 conformal_quantiles.npz로 캐시한다(쓰기 실패해도 진행)."""
    oof_path = Path(oof_path) if oof_path else OOF_PATH
    out_path = Path(out_path) if out_path else CONF_PATH
    d = np.load(oof_path, allow_pickle=True)
    absres = np.abs(d["C"].astype(np.float64) - d["oofB"].astype(np.float64))
    n_out = absres.shape[2]
    res = {
        "out_names": np.array([str(x) for x in d["coef_names"]]),
        "time_arr":  d["t"],
        "q95_time":   _conformal_q(absres, 0.95),                    # (n_t, 4)
        "q99_time":   _conformal_q(absres, 0.99),
        "q95_global": _conformal_q(absres.reshape(-1, n_out), 0.95),  # (4,)
        "q99_global": _conformal_q(absres.reshape(-1, n_out), 0.99),
    }
    try:
        np.savez(out_path, **res)
    except OSError:
        pass                        # 읽기전용 배포본 — 메모리에만 두고 계속
    res["n_cal"] = absres.shape[0]
    return res


@st.cache_resource
def load_conformal(path=None):
    """Split-conformal 분위수. 파일이 없으면 OOF에서 즉시 계산한다.
    둘 다 없을 때만 None(밴드 생략)."""
    p = Path(path) if path is not None else CONF_PATH
    if p.exists():
        d = np.load(p, allow_pickle=True)
        out = {k: d[k] for k in ("q95_time", "q99_time", "q95_global", "q99_global")}
        out["out_names"] = [str(x) for x in d["out_names"]]
        out["source"] = p.name
        return out
    if OOF_PATH.exists():
        res = build_conformal()
        res["out_names"] = [str(x) for x in res["out_names"]]
        res["source"] = f"{OOF_PATH.name}에서 자동 보정 ({res.pop('n_cal')} cases)"
        return res
    return None

PARAM_RANGES = {
    "Lp_ve":    (4e-12,  1.6e-11),
    "K":        (1e-16,  1e-13),
    "p_le":     (1e-9,   1e-7),
    "sigma_ve": (0.01,   0.99),
    "sigma_le": (0.01,   0.50),
    "p_ve":     (1e-11,  1e-8),
    "D_gel":    (1e-12,  1e-9),
    "k_decay":  (1e-8,   1e-4),
    "kf_m":     (0.1,    3.0),
    "kr_m":     (2.5,    200.0),
}
DEFAULT_VALUES = np.array([
    8e-12, 1e-15, 1e-8, 0.9, 0.1,
    1e-9, 45e-12, 1.7e-6, 0.48, 4.2,
])
COLORS = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def _setup_font():
    # English-only UI; just disable the broken unicode minus glyph.
    matplotlib.rc("axes", unicode_minus=False)

_setup_font()


# ── B 단독 모델 (coef_surrogate_B_only.py 이식) ──
# B(coef): params → 16계수 → 지수합 재구성
COEF_PER_COMP = 4
N_COEF = N_OUTPUTS * COEF_PER_COMP          # 16
DECAY_COMP = 3                              # c_ecm (감소 구획)
COEF_DIR = BASE_DIR / "outputs_B_only"      # coef_surrogate_B_only.py --outdir 기본값


class CoefSurrogate(nn.Module):
    """B: params → 16계수 → 지수합 곡선. coef_surrogate_kfold.py와 동일."""
    def __init__(self, coef_mean, coef_std, tn):
        super().__init__()
        L = []; p = N_PARAMS
        for h in HIDDEN_DIMS:
            L += [nn.Linear(p, h), nn.SiLU()]; p = h
        L += [nn.Linear(p, N_COEF)]
        self.net = nn.Sequential(*L)
        self.register_buffer("cm", torch.tensor(coef_mean, dtype=torch.float32))
        self.register_buffer("csd", torch.tensor(coef_std, dtype=torch.float32))
        self.register_buffer("tn", torch.tensor(tn, dtype=torch.float32))

    def forward(self, x):
        coef = self.net(x) * self.csd + self.cm
        outs = []
        for j in range(N_OUTPUTS):
            b = coef[:, j * COEF_PER_COMP:(j + 1) * COEF_PER_COMP]
            Amax = torch.clamp(b[:, 0:1], 0, None)
            w = torch.sigmoid(b[:, 1:2])
            k1 = torch.exp(torch.clamp(b[:, 2:3], -3, 7))
            k2 = k1 / (1 + torch.exp(torch.clamp(b[:, 3:4], -12, 12)))
            e1 = torch.exp(-k1 * self.tn); e2 = torch.exp(-k2 * self.tn)
            if j == DECAY_COMP:
                c = Amax * (w * e1 + (1 - w) * e2)
            else:
                c = Amax * (w * (1 - e1) + (1 - w) * (1 - e2))
            outs.append(c)
        return torch.stack(outs, 2)            # (B, n_t, 4)


@st.cache_resource
def load_folds():
    """Load B(coef) fold models from outputs_B_only/."""
    if not COEF_DIR.exists():
        raise FileNotFoundError(
            f"Could not find the model output directory.\nPath: {COEF_DIR.resolve()}\n\n"
            "Train the model first:\n  python coef_surrogate_B_only.py"
        )
    fold_ids = []
    for i in range(1, 21):
        if (COEF_DIR / f"fold{i}_coef_model.pt").exists():
            fold_ids.append(i)
    if not fold_ids:
        raise FileNotFoundError(f"No fold models found in {COEF_DIR.resolve()}")

    sc0 = np.load(COEF_DIR / f"fold{fold_ids[0]}_scalers.npz")
    time_arr = sc0["time_arr"]
    n_t = len(time_arr)
    tn = (time_arr / time_arr.max()).astype(np.float32)

    folds = []
    for i in fold_ids:
        sc = np.load(COEF_DIR / f"fold{i}_scalers.npz")
        mB = CoefSurrogate(sc["coef_mean"], sc["coef_std"], tn)
        mB.load_state_dict(torch.load(COEF_DIR / f"fold{i}_coef_model.pt",
                                      map_location="cpu", weights_only=True))
        mB.eval()
        folds.append({
            "name": f"fold{i}",
            "model": mB,
            "param_mean": sc["param_mean"],
            "param_std":  sc["param_std"],
            "param_log_mask": sc["param_log_mask"].astype(bool),
        })
    return folds, time_arr, n_t


def preprocess(params, fold):
    lm = fold["param_log_mask"]
    pt = params.copy().astype(np.float64)
    pt[lm] = np.log10(np.clip(pt[lm], 1e-300, None))
    return ((pt - fold["param_mean"]) / fold["param_std"]).astype(np.float32)


def predict_ensemble(folds, params, n_t):
    """5-fold B(coef) 앙상블. Returns (n_folds, n_t, N_OUTPUTS) — 각 fold의 B 모델 예측."""
    preds = []
    for fold in folds:
        x = torch.tensor(preprocess(params, fold).reshape(1, -1))
        with torch.no_grad():
            pB = fold["model"](x).numpy().reshape(n_t, N_OUTPUTS)
        preds.append(np.clip(pB, 0, None))
    return np.stack(preds, axis=0)


def check_range(params):
    warnings = []
    for name, val in zip(PARAM_NAMES, params):
        lo, hi = PARAM_RANGES[name]
        if val < lo or val > hi:
            warnings.append(f"**{name}** = {val:.3e}  (allowed: {lo:.1e} - {hi:.1e})")
    return warnings


def plot_ba_curve(ba_detail, curve_bands=None, t_max_hr=None):
    """IV vs SC 혈장 농도 곡선 (BA 그래프).
    curve_bands가 주어지면 SC 곡선에 95%/99% 예측구간 밴드를 겹쳐 그린다.
    t_max_hr가 주어지면 그 값을 x축 상한으로 쓰고(표시 구간 확대/축소),
    y축도 해당 구간의 데이터에 맞춰 재조정한다. None이면 기존 자동 범위."""
    t_hr = ba_detail["time_hr"]
    sc = ba_detail["sc_curve"]
    iv = ba_detail["iv_curve"]
    if t_max_hr is not None:
        # 사용자 지정 구간 (0~5 / 0~10 / 0~100 / 0~1000 hr)
        t_max_show = min(float(t_max_hr), t_hr[-1])
    else:
        # 표시 구간: SC가 의미있는 범위 (정점의 1% 이상으로 떨어질 때까지, 최대 표시)
        peak = sc.max()
        show = np.where(sc > peak * 0.01)[0]
        t_max_show = t_hr[show[-1]] if len(show) else t_hr[-1]
        t_max_show = min(max(t_max_show, ba_detail["Tmax_hr"] * 6), t_hr[-1])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t_hr, iv, color="#2980b9", lw=2.5, label="IV (plasma)")
    # SC 예측구간 밴드 (예측 그래프와 동일: 99% 바깥 연하게, 95% 안쪽 진하게)
    if curve_bands is not None:
        tb = curve_bands["time_hr"]
        for lvl, alpha in [(99, 0.12), (95, 0.25)]:
            lo = curve_bands.get(f"sc_lo{lvl}"); hi = curve_bands.get(f"sc_hi{lvl}")
            if lo is not None and hi is not None:
                ax.fill_between(tb, np.clip(lo, 0, None), hi, color="#c0392b",
                                alpha=alpha, linewidth=0,
                                label=f"SC {lvl}% prediction interval")
    ax.plot(t_hr, sc, color="#c0392b", lw=2.5, label="SC (plasma)")
    ax.set_xlabel("Time (hr)", fontsize=12)
    ax.set_ylabel("Plasma amount (mg)", fontsize=12)
    ax.set_title("Plasma concentration: IV vs SC", fontsize=13, fontweight="bold")
    ax.set_xlim(0, t_max_show)
    # y축: 표시 구간 안의 데이터(곡선+밴드)에만 맞춤 — 구간을 좁혔을 때
    # 곡선이 바닥에 붙어 보이지 않도록 한다.
    vis = np.asarray(t_hr) <= t_max_show
    ymax = 0.0
    if vis.any():
        ymax = max(float(np.max(np.asarray(iv)[vis])),
                   float(np.max(np.asarray(sc)[vis])))
        if curve_bands is not None:
            tb = np.asarray(curve_bands["time_hr"], float)
            vb = tb <= t_max_show
            for lvl in (95, 99):
                hi = curve_bands.get(f"sc_hi{lvl}")
                if hi is not None and vb.any():
                    ymax = max(ymax, float(np.max(np.asarray(hi)[vb])))
    ax.set_ylim(0, ymax * 1.08 if ymax > 0 else None)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_combined(mean, time_arr, conf=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    for k, name in enumerate(OUTPUT_NAMES):
        ax.plot(time_arr, mean[:, k], color=COLORS[k], lw=2.5, label=name)
        if conf is not None:
            # 99%(바깥)부터 그려 95%(안쪽)가 위에 오게. 폭 = 시점조건부 conformal 반폭.
            for lvl, wkey in [(0.99, "q99_time"), (0.95, "q95_time")]:
                w = conf[wkey][:, k]
                lo = np.clip(mean[:, k] - w, 0, None)
                hi = mean[:, k] + w
                ax.fill_between(time_arr, lo, hi, color=COLORS[k],
                                alpha=_CONF_ALPHA[lvl], linewidth=0)
    ax.set_xlabel("Time (min)", fontsize=12)
    ax.set_ylabel("Concentration (%)", fontsize=12)
    ttl = "Pharmacokinetic prediction"
    if conf is not None:
        ttl += "  (bands = 95% / 99% conformal prediction interval)"
    ax.set_title(ttl, fontsize=13, fontweight="bold")
    ax.set_xlim(time_arr.min(), time_arr.max())
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_subplots(mean, time_arr, conf=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    axes = axes.flatten()
    for k, name in enumerate(OUTPUT_NAMES):
        ax = axes[k]
        ax.plot(time_arr, mean[:, k], color=COLORS[k], lw=2.5)
        if conf is not None:
            for lvl, wkey in [(0.99, "q99_time"), (0.95, "q95_time")]:
                w = conf[wkey][:, k]
                lo = np.clip(mean[:, k] - w, 0, None)
                hi = mean[:, k] + w
                ax.fill_between(time_arr, lo, hi, color=COLORS[k],
                                alpha=_CONF_ALPHA[lvl], linewidth=0)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (min)", fontsize=10)
        ax.set_ylabel("Concentration (%)", fontsize=10)
        ax.set_xlim(time_arr.min(), time_arr.max())
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
    ttl = "Per-compartment concentration-time curves"
    if conf is not None:
        ttl += "  (shaded = 95% / 99% conformal prediction interval)"
    plt.suptitle(ttl, fontsize=13, y=1.01)
    plt.tight_layout()
    return fig


st.set_page_config(page_title="SC COMSOL Surrogate Model", page_icon="💉", layout="wide",
                   initial_sidebar_state="expanded")
# number_input의 +/- 증감 버튼(스피너) 숨기기 — 직접 입력만 허용
st.markdown("""
<style>
[data-testid="stNumberInput"] button {display: none;}
/* Drug/Model 위젯 라벨: subheader(💊 Drug & Pharmacokinetic Model)와 비슷하게 크게 */
[data-testid="stSelectbox"] label p,
[data-testid="stRadio"] > label p {font-size: 1.4rem; font-weight: 600;}
/* 모델 선택 라디오 옵션: 라벨보다 살짝 작게, 옵션 간 간격 확대 */
[data-testid="stRadio"] [role="radiogroup"] label p {font-size: 1.25rem;}
[data-testid="stRadio"] [role="radiogroup"] {gap: 0.6rem;}
/* 사이드바 상단·하단 여백 축소 (1.41·1.58 selector 모두 포함) */
[data-testid="stSidebarHeader"] {padding-top: 0.3rem !important; padding-bottom: 0 !important; height: auto !important; min-height: 0 !important;}
[data-testid="stSidebarUserContent"] {padding-top: 0.3rem !important; padding-bottom: 0.6rem !important;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top: 0.3rem !important; padding-bottom: 0.6rem !important;}
[data-testid="stSidebar"] .block-container {padding-top: 0.3rem !important; padding-bottom: 0.6rem !important;}
[data-testid="stSidebar"] > div:first-child > div:first-child {padding-top: 0.3rem !important;}
</style>
""", unsafe_allow_html=True)
st.markdown("<h1 style='font-size:4.0rem;'>💉 SC COMSOL Surrogate Model</h1>", unsafe_allow_html=True)
st.markdown("10 parameters -> 4-compartment concentration-time curves (0-72 h)")
st.markdown("v2 — rebuilt on new simulation data with Lp_ve = 4.37e-12")

try:
    folds, time_arr, n_t = load_folds()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Loading failed: {e}")
    st.stop()

st.sidebar.header("📋 Parameter Input")
st.sidebar.markdown("---")

# 약물 목록 (10종, 분자량 순)
drug_options = {
    "EXE — Exenatide (4.2 kDa)":    "EXE",
    "INS — Insulin (5.8 kDa)":      "INS",
    "LYS — Lysozyme (14.3 kDa)":    "LYS",
    "OVA — Ovalbumin (45 kDa)":     "OVA",
    "ALB — Albumin (66.5 kDa)":     "ALB",
    "RIT — Rituximab (143.9 kDa)":  "RIT",
    "BOC — Bococizumab (145.1 kDa)":"BOC",
    "TRA — Trastuzumab (145.5 kDa)":"TRA",
    "ETA — Etanercept (150 kDa)":   "ETA",
    "IgG — IgG (150 kDa)":          "IgG",
    "▸ Unknown drug (enter MW)":    "__MW__",
}

# 추천 모델 모듈
try:
    from drug_model_recommend import recommend_model, recommend_reason, is_validated
    _RECO_AVAILABLE = True
except Exception:
    _RECO_AVAILABLE = False

# COMSOL 파라미터 모듈
try:
    from drug_comsol_params import (get_param_vector, is_file_measured,
                                    params_from_mw, _nearest_mw_drug)
    _COMSOL_AVAILABLE = True
except Exception:
    _COMSOL_AVAILABLE = False


def _apply_recommended_model(drug):
    """선택한 약물의 추천 모델을 라디오 기본값으로 설정."""
    if _RECO_AVAILABLE:
        st.session_state["pk_model_radio"] = recommend_model(drug)


import os
_MODEL_LABELS = {
    1: "Model 1 — Single-pathway",
    2: "Model 2 — Dual, no lymph compartment",
    3: "Model 3 — Dual-pathway with lymph compartment",
    4: "Model 4 — Redistribution",
    5: "Model 5 — 7-compartment nonlinear",
}

# 첫 실행 시 모델 라디오 초기화
if "pk_model_radio" not in st.session_state:
    st.session_state["pk_model_radio"] = 3

# ──────────────────────────────────────────────────────────
# 메인 화면 (코드상 number_input보다 먼저 실행 → 약물 변경이 파라미터에 반영됨)
#   왼쪽: 약물 선택 + 모델 선택   |   오른쪽: 모델 다이어그램
# ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("<h2 style='font-size:2rem;'>💊 Drug & Pharmacokinetic Model</h2>", unsafe_allow_html=True)

_left, _right = st.columns([1, 1], gap="large")

with _left:
    # 약물 선택 (드롭다운)
    if "drug_select" not in st.session_state:
        st.session_state["drug_select"] = "IgG — IgG (150 kDa)"
    selected_drug_label = st.selectbox(
        "Drug", options=list(drug_options.keys()), key="drug_select",
    )
    selected_drug = drug_options[selected_drug_label]

    # 미지 약물 MW 입력 모드
    mw_mode = (selected_drug == "__MW__")
    mw_kda = None
    if mw_mode:
        mw_kda = st.number_input(
            "Molecular weight (kDa)", min_value=1.0, max_value=200.0,
            value=100.0, step=1.0, key="mw_input",
            help="분자량만으로 10개 파라미터를 물리 공식으로 추정합니다 "
                 "(sigma·D_gel·투과도는 검증됨, k_decay는 근사, "
                 "kf_m·kr_m은 MW 최근접 약물에서 차용).")

    # 약물이 직전과 다르면 추천 모델 갱신
    _drug_key = f"__MW__{mw_kda}" if mw_mode else selected_drug
    if st.session_state.get("_active_drug") != _drug_key:
        _reco_target = _nearest_mw_drug(mw_kda) if mw_mode else selected_drug
        _apply_recommended_model(_reco_target)
        st.session_state["_active_drug"] = _drug_key

    # 추천 멘트 (간단, 영어)
    if _RECO_AVAILABLE:
        if mw_mode:
            _ref = _nearest_mw_drug(mw_kda)
            rec_m = recommend_model(_ref)
            st.info(f"💡 Unknown drug (MW {mw_kda:.1f} kDa) — nearest reference "
                    f"**{_ref}**, recommended **Model {rec_m}**")
        else:
            rec_m = recommend_model(selected_drug)
            st.info(f"💡 Recommended model for **{selected_drug}**: **Model {rec_m}**")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # 모델 선택 (추천 모델이 기본 선택됨)
    selected_model = st.radio(
        "Model", options=[1, 2, 3, 4, 5],
        format_func=lambda m: _MODEL_LABELS[m], key="pk_model_radio",
    )

    # 모델별 안내 (영어)
    if selected_model == 5:
        st.error("⚠️ Model 5 (7-compartment) is unavailable: it needs anterior/"
                 "posterior lymph separation data, which the current COMSOL output "
                 "does not provide. Use Model 4 for calculation.")
    elif selected_model == 4:
        st.caption("ℹ️ Model 4 includes a systemic→lymph redistribution rate (k_rl), "
                   "an assumed (unvalidated) value.")

with _right:
    # 다이어그램 영역 높이를 고정 (모델을 바꿔도 박스 크기 일정).
    _dia_box = st.container(height=550, border=False)
    with _dia_box:
        _diagram_path = BASE_DIR / f"model_diagram_{selected_model}.png"
        if _diagram_path.exists():
            st.image(str(_diagram_path), use_container_width=True)
        else:
            st.caption(f"(diagram {_diagram_path.name} not found — "
                       "place it in the same folder)")

# ── 사이드바: 파라미터 입력 ──
if _COMSOL_AVAILABLE:
    if mw_mode:
        _drug_vec = params_from_mw(mw_kda)   # MW → 10개 파라미터 자동 추정
        _key_tag = f"MW{mw_kda}"
    else:
        _drug_vec = get_param_vector(selected_drug)
        _key_tag = selected_drug
else:
    _drug_vec = list(DEFAULT_VALUES)
    _key_tag = "default"

input_params = []
for i, name in enumerate(PARAM_NAMES):
    dv = float(_drug_vec[i])          # 이 약물의 기본값
    lo, hi = PARAM_RANGES[name]
    fmt = "%.2e" if (abs(dv) < 1e-3 or abs(dv) > 1e3) else "%.4f"
    val = st.sidebar.number_input(
        label=f"{name}  ({lo:.1e} - {hi:.1e})",
        value=dv, format=fmt, step=None,
        key=f"p_{i}_{_key_tag}",   # 약물/MW별 고유 key
    )
    input_params.append(val)

st.sidebar.markdown("---")
predict_btn = st.sidebar.button("🔮 Predict", type="primary", use_container_width=True)

with st.expander("ℹ️ Model info", expanded=False):
    # 하드코딩하면 재학습 때마다 낡은 값이 남는다 → metrics.json에서 읽는다.
    _mj = COEF_DIR / "metrics.json"
    if _mj.exists():
        import json as _json
        _m = _json.loads(_mj.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", f"B-only ×{len(_m.get('fold_R2', [])) or 5} folds")
        c2.metric("Mean MAE", f"{_m['case_MAE_mean']:.2f}%")
        c3.metric("90% MAE", f"{_m['case_MAE_p90']:.2f}%")
        c4.metric("R²", f"{_m['B_coef_oof_R2']:.4f}")
    else:
        st.caption(f"({_mj.name} not found - metrics unavailable)")

# ── 예측 실행 → 결과를 session_state에 보존 ──
# Streamlit 버튼은 클릭 직후 1회만 True다. 결과 렌더를 `if predict_btn:` 안에 두면
# 아래쪽 위젯(예: 혈장곡선 구간 선택)을 조작해 rerun이 걸릴 때 결과가 사라진다.
# 따라서 예측 결과를 session_state에 저장하고, 렌더는 저장값을 기준으로 한다.
if predict_btn:
    _params_new = np.array(input_params, dtype=np.float64)
    with st.spinner("Predicting..."):
        _preds_new = predict_ensemble(folds, _params_new, n_t)   # (n_folds, n_t, 4)
        _mean_new = _preds_new.mean(axis=0)
    st.session_state["_pred"] = {
        "params": _params_new,
        "mean": _mean_new,
        "oor": check_range(_params_new),
        "drug": selected_drug,
        "label": selected_drug_label,
        "model": selected_model,
        "mw_mode": mw_mode,
        "mw_kda": mw_kda,
    }

# 현재 위젯 선택 (예측 시점과 비교해 최신 여부를 알림)
_ctx_live = (selected_drug, selected_model, mw_mode, mw_kda,
             tuple(float(v) for v in input_params))

_P = st.session_state.get("_pred")
if _P is not None:
    # 저장된 예측 시점의 입력·문맥으로 렌더 — 표시와 결과가 항상 일치하게 한다.
    params = _P["params"]
    mean = _P["mean"]
    oor = _P["oor"]
    selected_drug = _P["drug"]
    selected_drug_label = _P["label"]
    selected_model = _P["model"]
    mw_mode = _P["mw_mode"]
    mw_kda = _P["mw_kda"]
    conf = load_conformal()   # split-conformal 분위수 (없으면 None)

    _ctx_pred = (_P["drug"], _P["model"], _P["mw_mode"], _P["mw_kda"],
                 tuple(float(v) for v in _P["params"]))
    if _ctx_live != _ctx_pred:
        st.info("ℹ️ Drug / model / parameters changed since this prediction. "
                "Press **🔮 Predict** to update the results below.")

    if oor:
        st.warning(
            "⚠️ **Extrapolation warning**: the parameters below are outside the "
            "training range. Prediction reliability may be low.\n\n"
            + "\n".join(f"- {w}" for w in oor)
        )

    st.markdown("---")
    st.markdown("<h2 style='font-size:2rem;'>📋 Injection site</h2>", unsafe_allow_html=True)
    st.caption("Drug behavior at the subcutaneous injection site (from COMSOL surrogate).")

    st.markdown("**Endpoint concentrations (72 h)**")
    total_mean = mean.sum(axis=1)   # total of 4 compartments per time point
    auc_vals = np.array([_trapz(mean[:, k], time_arr) for k in range(N_OUTPUTS)])
    auc_total = auc_vals.sum() + 1e-12
    cols = st.columns(5)
    cols[0].metric(
        label="c_total",
        value=f"{total_mean[-1]:.2f}%",
        delta=f"max: {total_mean.max():.2f}%",
        delta_color="off",
    )
    for k, name in enumerate(OUTPUT_NAMES):
        if conf is not None:
            _dtxt = f"95%: ±{conf['q95_time'][-1, k]:.2f}, 99%: ±{conf['q99_time'][-1, k]:.2f}"
        else:
            _dtxt = "conformal 분위수 파일 없음"
        cols[k + 1].metric(
            label=name,
            value=f"{mean[-1, k]:.2f}%",
            delta=_dtxt,
            delta_color="off",
        )

    st.markdown("**Concentration-time profiles**")
    tab1, tab2 = st.tabs(["Combined", "Per-compartment"])
    with tab1:
        fig1 = plot_combined(mean, time_arr, conf=conf)
        st.pyplot(fig1); plt.close(fig1)
    with tab2:
        fig2 = plot_subplots(mean, time_arr, conf=conf)
        st.pyplot(fig2); plt.close(fig2)
    if conf is not None:
        st.caption("Shaded bands = 95% / 99% conformal prediction interval "
                   f"(calibration: {conf.get('source', 'n/a')})")
    else:
        st.caption("⚠️ 예측구간을 계산할 수 없습니다 — "
                   f"{CONF_PATH.name} 도 {OOF_PATH.name} 도 없습니다. "
                   "`python coef_surrogate_B_only.py` 로 학습하면 OOF가 생성됩니다.")

    # ════════════════════════════════════════════════
    # 약동학 지표 섹션 (전신 PK — SimBiology)
    # ════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("<h2 style='font-size:2rem;'>💊 Pharmacokinetics (systemic)</h2>", unsafe_allow_html=True)
    st.caption(f"Systemic PK after absorption · Drug: {selected_drug_label} · {_MODEL_LABELS[selected_model]}")
    if selected_drug in ("IgG", "INS", "ALB"):
        st.caption("✓ Systemic PK parameters from validated literature values.")
    else:
        st.caption("ℹ️ Systemic PK parameters are MW-scaled estimates (clinical PK not available).")

    if _BA_AVAILABLE:
        if selected_model == 5:
            st.warning(
                "⚠️ **Model 5 (7-compartment) is unavailable.** It requires "
                "anterior/posterior lymph separation data, which the current "
                "COMSOL output (single lymph compartment) does not provide."
            )
        else:
            try:
                # MW 모드면 전신 PK는 최근접 등록약물 값을 사용
                ba_drug = _nearest_mw_drug(mw_kda) if mw_mode else selected_drug
                c_lymph_curve = mean[:, OUTPUT_NAMES.index("c_lymph")]
                c_vessel_curve = mean[:, OUTPUT_NAMES.index("c_vessel")]
                ba_detail = compute_bioavailability(
                    c_lymph_curve, c_vessel_curve, time_arr,
                    dose=40, drug=ba_drug, model=selected_model,
                    return_detail=True)
                BA = ba_detail["BA"]
                pl = fit_biexp(time_arr / 60.0, c_lymph_curve)
                Ka = pl[3] if pl is not None else float("nan")

                if selected_model == 4:
                    st.info("ℹ️ Model 4 (Fig 3A) adds systemic→lymph redistribution "
                            "(k_rl) to the lymph-compartment model. This rate is an "
                            "assumed value (unvalidated).")

                # 약동학 지표 신뢰구간 — 농도 예측 그래프의 conformal 밴드를 그대로
                # 곡선에 적용해 전파(몬테카를로 없음, 빠름). BA·Tmax만 구간을 부여
                # (Ka·t½은 곡선 형태 지표라 밴드 평행이동에 피팅이 불안정 → 점추정만).
                ba_ci = None
                if conf is not None:
                    li = conf["out_names"].index("c_lymph")
                    vi = conf["out_names"].index("c_vessel")
                    conf_half = {
                        95: (conf["q95_time"][:, li], conf["q95_time"][:, vi]),
                        99: (conf["q99_time"][:, li], conf["q99_time"][:, vi]),
                    }
                    with st.spinner("Computing prediction intervals..."):
                        ba_ci = compute_pk_metrics_ci(
                            c_lymph_curve, c_vessel_curve, time_arr, conf_half,
                            dose=40, drug=ba_drug, model=selected_model)

                                # 약동학 지표 4개 — 모두 95% 구간 표시 (SC 혈장곡선 밴드 피팅)
                mc1, mc2, mc3, mc4 = st.columns(4)
                if ba_ci is not None:
                    _m = ba_ci["metrics"]
                    ba95 = ba_ci["ci"]["BA"][95];      ba99 = ba_ci["ci"]["BA"][99]
                    ka95 = ba_ci["ci"]["Ka"][95];      ka99 = ba_ci["ci"]["Ka"][99]
                    tm95 = ba_ci["ci"]["Tmax_hr"][95]; tm99 = ba_ci["ci"]["Tmax_hr"][99]
                    th95 = ba_ci["ci"]["t_half_hr"][95]; th99 = ba_ci["ci"]["t_half_hr"][99]
                    def _pm(c95, c99, prec):
                        h95 = (c95[1] - c95[0]) / 2.0
                        h99 = (c99[1] - c99[0]) / 2.0
                        return f"95%: ±{h95:.{prec}f}, 99%: ±{h99:.{prec}f}"
                    mc1.metric("Bioavailability (BA)", f"{_m['BA']:.1f}%",
                               delta=_pm(ba95, ba99, 1), delta_color="off")
                    mc2.metric("Ka (absorption)", f"{_m['Ka']:.3f} /hr",
                               delta=_pm(ka95, ka99, 3), delta_color="off")
                    mc3.metric("Plasma Tmax", f"{_m['Tmax_hr']:.1f} hr",
                               delta=_pm(tm95, tm99, 1), delta_color="off")
                    mc4.metric("Plasma t½", f"{_m['t_half_hr']:.1f} hr",
                               delta=_pm(th95, th99, 1), delta_color="off")
                else:
                    mc1.metric("Bioavailability (BA)", f"{BA:.1f}%")
                    mc2.metric("Ka (absorption)", f"{Ka:.3f} /hr")
                    mc3.metric("Plasma Tmax", f"{ba_detail['Tmax_hr']:.1f} hr")
                    mc4.metric("Plasma t½", f"{ba_detail['t_half_hr']:.1f} hr")

                # ── 표시 시간 구간 선택 ──
                # ODE 격자는 0~1000 hr / 20000점(=0.05 hr 간격)이므로
                # 구간을 좁혀도 해상도 손실이 없다(재계산 불필요).
                _RANGE_OPTS = {
                    "Auto (SC curve extent)": None,
                    "0 – 5 hr":    5.0,
                    "0 – 10 hr":   10.0,
                    "0 – 100 hr":  100.0,
                    "0 – 1000 hr": 1000.0,
                }
                _rsel = st.selectbox(
                    "Plasma curve time range",
                    list(_RANGE_OPTS.keys()), index=0,
                    key="ba_time_range",
                    help="Zoom the plasma curve x-axis. Useful for small molecules "
                         "whose absorption and peak occur within the first few hours. "
                         "The y-axis rescales to the selected window.")
                # BA 그래프 (IV vs SC 혈장 곡선 + 예측구간 밴드)
                _cb = ba_ci["curve_bands"] if ba_ci is not None else None
                fig_ba = plot_ba_curve(ba_detail, curve_bands=_cb,
                                       t_max_hr=_RANGE_OPTS[_rsel])
                st.pyplot(fig_ba); plt.close(fig_ba)
                st.caption("Plasma (central compartment) concentration: IV vs SC. "
                           "BA = AUC_SC / AUC_IV.  "
                           f"Displayed range: {_rsel} · "
                           "integration grid 0–1000 hr at 0.05 hr steps "
                           "(BA/Tmax/t½ above always use the full 1000 hr curve).")
            except NotImplementedError as e:
                st.warning(f"⚠️ {e}")
            except Exception as e:
                st.caption(f"(PK calculation warning: {e})")
    else:
        st.caption("Place bioavailability.py in the same folder to enable PK metrics.")

    # ── Per-time-point concentration download ──
    st.markdown("---")
    st.markdown("<h2 style='font-size:2rem;'>📥 Download concentration time course</h2>", unsafe_allow_html=True)
    st.markdown("Export the predicted concentrations at all 42 time points as Excel.")

    df_out = pd.DataFrame({"time_min": time_arr, "time_hr": time_arr / 60.0})
    for k, name in enumerate(OUTPUT_NAMES):
        df_out[name] = mean[:, k]
        if conf is not None:
            # 95%/99% conformal 예측구간 하한·상한 (시점조건부)
            df_out[f"{name}_lo95"] = np.clip(mean[:, k] - conf["q95_time"][:, k], 0, None)
            df_out[f"{name}_hi95"] = mean[:, k] + conf["q95_time"][:, k]
            df_out[f"{name}_lo99"] = np.clip(mean[:, k] - conf["q99_time"][:, k], 0, None)
            df_out[f"{name}_hi99"] = mean[:, k] + conf["q99_time"][:, k]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_out.to_excel(writer, index=False, sheet_name="Concentration")
        pd.DataFrame({"parameter": PARAM_NAMES, "value": list(params)}
                     ).to_excel(writer, index=False, sheet_name="Input_Parameters")
    buf.seek(0)

    st.download_button(
        label="⬇️ Download Excel (.xlsx)",
        data=buf,
        file_name="concentration_timecourse.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=False,
    )
    with st.expander("Preview"):
        st.dataframe(df_out.style.format({
            "time_min": "{:.0f}", "time_hr": "{:.2f}",
            **{name: "{:.3f}" for name in OUTPUT_NAMES},
            **{f"{name}_sigma": "{:.3f}" for name in OUTPUT_NAMES},
        }), use_container_width=True)

    with st.expander("🔍 Input parameters"):
        st.json({
            name: (f"{val:.3e}" if (abs(val) < 1e-3 or abs(val) > 1e3) else f"{val:.4f}")
            for name, val in zip(PARAM_NAMES, params)
        })

else:
    st.info("👈 Enter parameters in the sidebar and click **Predict**.")
    st.markdown("""
    ### Output compartments
    | Compartment | Description |
    |------|------|
    | c_lymph  | Lymphatic clearance |
    | c_vessel | Vascular clearance |
    | c_decay  | Degradation |
    | c_ecm    | ECM retention |
    ### Notes
    - Parameters outside the training range trigger an **extrapolation warning**.
    - Predictions are the mean of the 5-fold B(coef) ensemble; shaded bands are 95% / 99% split-conformal prediction intervals calibrated on this model's own honest 5-fold OOF residuals.
    """)

def _under_streamlit_server():
    """이미 streamlit 서버 안에서 실행 중인가?

    streamlit은 스크립트를 __name__ == "__main__" 으로 실행하므로,
    `streamlit run kfold_coef_app.py` 로 띄우면 아래 블록이 또 발동해
    중첩 서버가 하나 더 뜬다. 런타임 존재 여부로 그걸 막는다."""
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if __name__ == "__main__":
    import os, subprocess, sys
    if (os.environ.get("STREAMLIT_RUNNING") != "1"
            and not _under_streamlit_server()):
        env = os.environ.copy()
        env["STREAMLIT_RUNNING"] = "1"
        subprocess.run([sys.executable, "-m", "streamlit", "run", __file__], env=env)
