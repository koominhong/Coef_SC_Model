"""
calibrate_kdecay.py — 목표 BA를 재현하는 k_decay 역산
====================================================
각 약물의 목표 생체이용률(BA)에 맞도록 k_decay를 역산한다.

원리:
  BA는 흡수(혈관+림프)와 손실(주사부위 분해 k_decay)의 경쟁으로 결정된다.
  k_decay가 클수록 주사부위에서 더 많이 분해되어 BA가 낮아진다.
  → 나머지 9개 파라미터를 약물값으로 고정하고, k_decay만 스캔하며
    대리모델로 농도곡선을 예측 → BA 계산 → 목표 BA를 주는 k_decay를 찾는다.

대리모델:
  coef_surrogate_B_only.py 의 5-fold 앙상블(outputs_B_only/)을 쓴다.
  fold별 곡선을 예측해 평균한 뒤 BA를 계산한다.
  ※ 이전 버전은 삭제된 kfold_mlp_app 모듈에 의존했다.

목표 BA:
  기본값은 drug_comsol_params.CALIBRATION_BA — 현재 DRUG_COMSOL의 k_decay를
  만들어낸 실제 기준값이다. --targets estimate 로 문헌/추정 세트(아래
  TARGET_BA_ESTIMATE)를 대신 쓸 수 있다.

사용:
  python calibrate_kdecay.py
  python calibrate_kdecay.py --targets estimate --grid 30

  결과: 각 약물의 역산된 k_decay를 출력하고
        drug_comsol_params_calibrated.py 로 저장(검토 후 반영).

주의:
  - BA 계산 모델은 약물별 추천 모델(drug_model_recommend)을 쓴다.
  - 추천 모델이 5(TRA)인 약물은 모델 4로 대체한다. 모델 5는 흡수를 곡선이
    아니라 속도상수로 구동해서 k_decay를 바꿔도 BA가 변하지 않는다.
  - 목표 BA가 달성 가능 범위를 벗어나면(예: 100%) 격자 내 최근접값을 쓰고
    출력에 * 를 붙인다.
  - 목표가 BA 상한(≈100%)에 붙어 있으면 BA가 k_decay에 거의 반응하지 않아
    해가 결정되지 않는다. 해 근방 민감도(dBA/decade)를 함께 출력하고
    SENS_MIN 미만이면 ! 를 붙인다 — 그 값은 쓰면 안 된다.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "outputs_B_only"

PARAM_NAMES = ["Lp_ve", "K", "p_le", "sigma_ve", "sigma_le",
               "p_ve", "D_gel", "k_decay", "kf_m", "kr_m"]

# ── 문헌/추정 BA (%) — 참고용 대안 세트 ─────────────────────
# 직접 데이터 있음(validated): EXE, INS, RIT, TRA, ETA, IgG
# 추정(estimate):             LYS, OVA, ALB, BOC
TARGET_BA_ESTIMATE = {
    "EXE": 70.0,   # 동물 65~75%
    "INS": 55.0,   # 임상 48~89%, 보통 50~70%
    "LYS": 70.0,   # 추정 (소분자 단백질)
    "OVA": 65.0,   # 추정 (중간 단백질)
    "ALB": 60.0,   # 추정 (큰 단백질)
    "RIT": 70.0,   # 랫드 ~70%
    "BOC": 70.0,   # IgG 일반 60~80%
    "TRA": 85.0,   # 77~99%
    "ETA": 58.0,   # 성인 ~58%
    "IgG": 70.0,   # Richter 2014, 60~80%
}

# k_decay 스캔 범위 (로그 스페이스)
KDECAY_MIN, KDECAY_MAX, KDECAY_N = 1e-9, 1e-4, 20

# 해 근방 민감도 하한 (%p per decade). 이보다 둔감하면 역산해를 신뢰할 수 없다.
SENS_MIN = 1.0

DOSE_MG = 40.0


# ══════════════════════════════════════════════════════════════════
#  대리모델 로드 (coef_surrogate_B_only 5-fold 앙상블)
# ══════════════════════════════════════════════════════════════════
def _apply_train_config(sur):
    """metrics.json의 학습 설정을 모듈 상수에 반영.

    HIDDEN은 망 구조라 state_dict와 어긋나면 로드 자체가 실패하고,
    LOG_AMAX_COMP는 계수→곡선 재구성 식을 바꾸므로 반드시 학습 때와 같아야 한다.
    """
    mpath = MODEL_DIR / "metrics.json"
    if not mpath.exists():
        return
    cfg = json.loads(mpath.read_text(encoding="utf-8"))
    if cfg.get("hidden"):
        sur.HIDDEN = [int(h) for h in cfg["hidden"]]
    if cfg.get("logmask"):
        sur.LOG_AMAX_COMP = [c == "1" for c in cfg["logmask"]]


def load_folds():
    """outputs_B_only/의 fold 모델·스케일러를 읽어 앙상블 구성.

    반환: (folds, time_arr, OUTPUT_NAMES)
      folds: [(model, param_mean, param_std, param_log_mask), ...]
      time_arr: 시간축 (분)
    """
    import torch
    sys.path.insert(0, str(BASE))
    import coef_surrogate_B_only as sur

    _apply_train_config(sur)

    folds, time_arr = [], None
    for fi in range(1, sur.N_FOLDS + 1):
        ckpt = MODEL_DIR / f"fold{fi}_coef_model.pt"
        scal = MODEL_DIR / f"fold{fi}_scalers.npz"
        if not (ckpt.exists() and scal.exists()):
            continue
        z = np.load(scal)
        time_arr = z["time_arr"].astype(float)
        tn = time_arr / float(z["tscale"])
        model = sur.CoefSurrogate(z["coef_mean"], z["coef_std"], tn)
        try:
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        except RuntimeError as e:
            raise RuntimeError(
                f"{ckpt.name} 구조 불일치 — 학습 설정과 코드 상수가 다릅니다.\n"
                f"  metrics.json의 hidden/logmask를 확인하거나 재학습하세요.\n  {e}") from e
        model.eval()
        folds.append((model, z["param_mean"], z["param_std"], z["param_log_mask"]))

    if not folds:
        raise FileNotFoundError(
            f"{MODEL_DIR}/ 에 fold 모델이 없습니다. "
            "먼저 `python coef_surrogate_B_only.py` 로 학습하세요.")
    return folds, time_arr, sur.OUTPUT_NAMES


def predict_mean(folds, params):
    """파라미터 10개 → fold 평균 곡선 (n_t, 4)."""
    import torch
    outs = []
    for model, pmean, pstd, plog in folds:
        x = np.asarray(params, dtype=np.float64).reshape(1, -1).copy()
        x[:, plog] = np.log10(np.clip(x[:, plog], 1e-300, None))
        x = ((x - pmean) / pstd).astype(np.float32)
        with torch.no_grad():
            outs.append(model(torch.from_numpy(x)).numpy()[0])
    return np.clip(np.mean(outs, axis=0), 0, None)


# ══════════════════════════════════════════════════════════════════
#  BA 계산 및 k_decay 역산
# ══════════════════════════════════════════════════════════════════
def _ba_for_kdecay(kdecay, base_vec, drug, model, folds, time_arr, output_names):
    """주어진 k_decay에서 BA(%) 계산."""
    from bioavailability import compute_bioavailability

    vec = list(base_vec)
    vec[PARAM_NAMES.index("k_decay")] = kdecay
    mean = predict_mean(folds, vec)
    c_lymph = mean[:, output_names.index("c_lymph")]
    c_vessel = mean[:, output_names.index("c_vessel")]

    use_model = 4 if model == 5 else model   # 모델5는 곡선 구동 불가 → 4 대체
    return compute_bioavailability(c_lymph, c_vessel, time_arr,
                                   dose=DOSE_MG, drug=drug, model=use_model)


def _solve_kdecay(ba_of, target, grid):
    """BA(k)=target 을 만족하는 k를 찾는다.

    로그격자를 스캔해 목표를 가로지르는 구간을 찾고 brentq로 정밀화한다.
    가로지르는 구간이 없으면(목표가 달성 범위 밖) 최근접 격자점을 쓴다.
    반환: (k, ba, bracketed)
    """
    pts = []
    for k in grid:
        try:
            pts.append((k, ba_of(k)))
        except Exception:
            continue
    if not pts:
        return None, None, False

    for (k1, b1), (k2, b2) in zip(pts, pts[1:]):
        if (b1 - target) * (b2 - target) <= 0:
            try:
                from scipy.optimize import brentq
                lk = brentq(lambda x: ba_of(10.0 ** x) - target,
                            np.log10(k1), np.log10(k2), xtol=1e-4)
                k = 10.0 ** lk
                return k, ba_of(k), True
            except Exception:
                break

    k, ba = min(pts, key=lambda kv: abs(kv[1] - target))
    return k, ba, False


def _sensitivity(ba_of, k):
    """해 근방에서 k_decay 1 decade 변화에 대한 BA 변화량 (%p/decade).

    이 값이 0에 가까우면 BA가 k_decay에 둔감해서 역산해가 결정되지 않는다
    (예: 목표가 BA 상한 100%에 붙어 있는 경우).
    """
    try:
        lo = ba_of(k * 10.0 ** -0.5)
        hi = ba_of(k * 10.0 ** 0.5)
        return abs(lo - hi)
    except Exception:
        return float("nan")


def calibrate(targets="calibration", grid_n=KDECAY_N):
    from drug_comsol_params import get_param_vector, DRUG_COMSOL, CALIBRATION_BA
    from drug_model_recommend import recommend_model

    target_ba = dict(CALIBRATION_BA) if targets == "calibration" else dict(TARGET_BA_ESTIMATE)

    folds, time_arr, output_names = load_folds()
    print(f"대리모델 {len(folds)} fold 로드 | 시간축 {len(time_arr)}점 "
          f"({time_arr.max() / 60:.0f}h) | 목표세트={targets}\n")

    kdecay_grid = np.logspace(np.log10(KDECAY_MIN), np.log10(KDECAY_MAX), grid_n)

    print(f"{'Drug':5s} {'target BA':>9s} {'found BA':>9s} "
          f"{'k_decay':>11s} {'current':>11s} {'dBA/dec':>8s}  model")
    print("-" * 72)

    results, flagged = {}, []
    for drug in DRUG_COMSOL:
        if drug not in target_ba:
            continue
        base_vec = get_param_vector(drug)
        model = recommend_model(drug)
        target = target_ba[drug]

        def ba_of(kk):
            return _ba_for_kdecay(kk, base_vec, drug, model, folds,
                                  time_arr, output_names)

        k, ba, bracketed = _solve_kdecay(ba_of, target, kdecay_grid)
        if k is None:
            print(f"{drug:5s} {target:>8.1f}%  {'실패':>9s}")
            continue

        sens = _sensitivity(ba_of, k)
        results[drug] = k
        cur = DRUG_COMSOL[drug]["k_decay"]
        mark = ""
        if not bracketed:
            mark += " *"
        if sens < SENS_MIN:
            mark += " !"; flagged.append(drug)
        print(f"{drug:5s} {target:>8.1f}% {ba:>8.1f}% {k:>11.3e} {cur:>11.3e}"
              f" {sens:>8.2f}  M{model}{mark}")

    _write_calibrated(results, target_ba, targets, flagged)
    print("\n* = 목표 BA가 k_decay 스캔 범위에서 달성 불가 → 최근접값")
    print(f"! = BA가 k_decay에 둔감(1 decade당 {SENS_MIN}%p 미만) → 해가 결정되지 않음."
          " 값을 쓰지 말고 목표 BA나 k_decay_physics를 재검토하세요.")
    print("→ drug_comsol_params_calibrated.py 생성됨. "
          "검토 후 drug_comsol_params.py의 k_decay를 교체하세요.")
    return results


def _write_calibrated(results, target_ba, targets, flagged=()):
    """역산된 k_decay를 별도 파일로 저장."""
    lines = [
        "# 역산된 약물별 k_decay (목표 BA 재현)",
        f"# 목표세트: {targets}",
        "# 생성: python calibrate_kdecay.py",
        "# drug_comsol_params.py의 각 약물 dict에서 k_decay를 이 값으로 교체하세요.",
        "CALIBRATED_KDECAY = {",
    ]
    for drug, k in results.items():
        if k is None:
            continue
        note = "  ⚠ BA가 k_decay에 둔감 — 해 미결정" if drug in flagged else ""
        lines.append(f'    "{drug}": {k:.3e},   # target BA {target_ba[drug]}%{note}')
    lines.append("}")
    if flagged:
        lines += ["", "# 아래 약물은 BA가 k_decay에 둔감해 역산값을 신뢰할 수 없다.",
                  f"UNIDENTIFIABLE = {sorted(flagged)!r}"]
    (BASE / "drug_comsol_params_calibrated.py").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", choices=("calibration", "estimate"), default="calibration",
                    help="목표 BA 세트 (calibration=drug_comsol_params.CALIBRATION_BA)")
    ap.add_argument("--grid", type=int, default=KDECAY_N, help="k_decay 로그격자 점수")
    args = ap.parse_args()
    calibrate(targets=args.targets, grid_n=args.grid)
