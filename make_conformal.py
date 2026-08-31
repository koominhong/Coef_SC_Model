"""
make_conformal.py — B-only 앙상블의 split-conformal 예측구간 분위수 생성 + coverage 검증

앱(kfold_coef_app.py)은 conformal_quantiles.npz가 없으면 같은 계산을 자동으로
수행하므로 이 스크립트는 필수가 아니다. 다만 앱은 조용히 계산만 하고,
이 스크립트는 실측 coverage와 구간 폭을 출력하므로 재학습 후 검증용으로 쓴다.

입력: outputs_B_only/oof_predictions.npz  (honest 5-fold OOF 예측 + 정답)

왜 HF Space의 npz를 그대로 쓰면 안 되는가:
  그 파일은 A+B 앙상블 잔차로 보정된 값이다(MAE 0.328%). B-only는 잔차가
  더 크므로(MAE 0.447%) 구간이 실제보다 좁아져 coverage 보장이 깨진다.

방법:
  절대잔차 |C - oofB| 의 유한표본 보정 분위수. k = ceil((n+1)(1-alpha))
  - q95_time / q99_time   : (n_t, 4) 시점·구획별 반폭 — 앱이 밴드에 쓰는 값
  - q95_global / q99_global : (4,)  구획별 반폭 (시간 무시, 참고용)

한계:
  5-fold OOF 잔차는 각 모델이 80% 데이터로 학습된 결과라 신규 표본과 엄밀히
  교환가능하지 않다. coverage는 근사이며 아래 반복분할로 실측치를 출력한다.
  또한 시점 조건부일 뿐 파라미터 조건부가 아니라, 해당 약물에서 값이 거의 0인
  구획(예: 후반부 c_ecm)에서는 구간이 과도하게 넓어진다.

사용: python make_conformal.py
"""
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
OOF = BASE / "outputs_B_only" / "oof_predictions.npz"
OUT = BASE / "conformal_quantiles.npz"

LEVELS = {0.95: "q95", 0.99: "q99"}
N_VALID_SPLITS = 100
CAL_FRAC = 0.76          # 380/500


def conformal_q(absres, level):
    n = absres.shape[0]
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return absres.max(axis=0)
    return np.sort(absres, axis=0)[k - 1]


def main():
    if not OOF.exists():
        raise SystemExit(f"{OOF} 없음 — 먼저 python coef_surrogate_B_only.py 로 학습하세요.")

    d = np.load(OOF, allow_pickle=True)
    absres = np.abs(d["C"].astype(np.float64) - d["oofB"].astype(np.float64))
    n, n_t, n_out = absres.shape
    names = [str(x) for x in d["coef_names"]]
    print(f"OOF {n} cases · {n_t} time points · {n_out} compartments: {names}")

    out = {"out_names": np.array(names), "time_arr": d["t"]}
    for lv, tag in LEVELS.items():
        out[f"{tag}_time"] = conformal_q(absres, lv)
        out[f"{tag}_global"] = conformal_q(absres.reshape(-1, n_out), lv)

    rng = np.random.default_rng(0)
    n_cal = int(round(n * CAL_FRAC))
    print(f"\ncoverage 검증: {N_VALID_SPLITS}회 분할 (cal={n_cal}, test={n - n_cal})")
    for lv, tag in LEVELS.items():
        cov_t, cov_g = [], []
        for _ in range(N_VALID_SPLITS):
            idx = rng.permutation(n)
            cal, te = absres[idx[:n_cal]], absres[idx[n_cal:]]
            cov_t.append((te <= conformal_q(cal, lv)).mean())
            cov_g.append((te <= conformal_q(cal.reshape(-1, n_out), lv)).mean())
        print(f"  명목 {lv:.0%}  →  시점조건부 {np.mean(cov_t):.1%} "
              f"({np.min(cov_t):.1%}~{np.max(cov_t):.1%})   전역 {np.mean(cov_g):.1%}")

    print("\n구획별 반폭 (전역, %농도 단위)")
    for k, nm in enumerate(names):
        print(f"  {nm:9s} 95%: ±{out['q95_global'][k]:.3f}   99%: ±{out['q99_global'][k]:.3f}")

    np.savez(OUT, **out)
    print(f"\n→ {OUT.name} 저장 완료 ({OUT.stat().st_size} B)")


if __name__ == "__main__":
    main()
