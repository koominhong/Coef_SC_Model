"""
drug_pk_params.py — 약물별 전신 PK 파라미터 (v3, 하위호환 + 모델 조건부)
====================================================================
BA 계산에 쓰는 전신 PK 파라미터(k10, k12, k21, k_input)를 약물별로 정의한다.

★ v3 설계 (기존 앱 인터페이스 100% 보존)
  - DRUG_PARAMS, _MW_SCALED_DRUGS, get_drug_params(drug) 원본 그대로 유지
    → 기존 앱은 수정 없이 그대로 동작한다.
  - 값만 이번 세션에서 확보한 사람 기준 문헌/규제 상수로 갱신.
  - 추가로 모델 조건부가 필요하면 get_drug_params(drug, model=N) 사용.

추천 모델 (drug_model_recommend.py):
  모델1: EXE, INS, ETA  |  모델3: LYS, OVA, BOC, ALB
  모델4: IgG, RIT       |  모델5: TRA (비활성 → 4 대안)

단위: /hr.  (문헌 L/day → /24, L/hr 그대로)

상수 출처 (사람 기준 우선):
  IgG : SimBiology BA_model_v2.sbproj 실측 (BA 96.8% 검증)
  INS : Potocka 2011 PMID:20940337 / openFDA ADMELOG
        CL=43.4, V1=5.0, Q=23.9 L/hr, V2=30.7 L → k10=8.68, k12=4.78, k21=0.778
  EXE : Cirincione 2017 PMC5306477 / openFDA Byetta (1구획)
        CL=5.06 L/h, Vc≈12.4 L → k10=0.408 ; 사람 SC BA≈100%(동물 65-75%)
  ETA : openFDA Enbrel (t½=102h) / Nestorov 2006 (1구획)
        k10=ln2/102h=0.0068 ; 사람 SC BA=58%
  TRA : Herceptin(순수 항체) PMID:15868146 (CL=0.225 L/day, Vc=2.95 L, t½=28.5d)
        k10=0.00318 ; 사람 SC BA=77% ; ⚠openFDA는 KADCYLA(ADC)라 다름
  RIT : Rozman 2017 PMC5510082 / openFDA Rituxan Hycela (2구획)
        CL=0.223, Q=1.04 L/day, Vc=4.15, V2=8.31 L → k10=0.0022, k12=0.0104, k21=0.0052
        사람 SC 절대 BA F_SC=0.646(FL)/0.633(CLL) ≈ 63-65% ; t½=32-34d
  BOC : PMID:37994400 (Wang 2023 PopPK, doi:10.1002/psp4.13050) 실존확인.
        단 k10≈0.0099(CL/F 0.83 L/day 역산)·BA≈46.5%는 잠정값(원문 fitted 미대조).
  ALB : t½≈17일 (FcRn 재활용). k10=0.0017 ; SC 치료제 아님(BA 개념 없음)
  LYS : 신장 sieving 0.8×GFR → k10≈1.152 ; PMID:6504691 ; BA 없음
  OVA : PK 측정 연구 없음(모델 항원) → MW 기본 스케일링
"""

import numpy as np

K_INPUT_DEFAULT = 0.1920   # 림프→중앙 전달 속도상수 (약물별 문헌 미보고 → 공통 기본값)


# ── 알려진 약물 파라미터 (직접 확보 상수) ──
DRUG_PARAMS = {
    "IgG": {
        "k10": 0.0043, "k12": 0.0992, "k21": 0.3448,
        "k_input": K_INPUT_DEFAULT, "mw": 150, "BA": 0.968,
        "note": "IgG antibody — SimBiology BA_model_v2 validated (BA 96.8%)",
    },
    "INS": {
        # Potocka 2011 (PMID:20940337): CL=43.4 L/hr, V1=5.0, Q=23.9 L/hr, V2=30.7 L
        "k10": 43.4 / 5.0, "k12": 23.9 / 5.0, "k21": 23.9 / 30.7,
        "k_input": K_INPUT_DEFAULT, "mw": 5.8, "BA": (0.55, 0.77),
        "note": "Human insulin — Potocka 2011 PMID:20940337 / openFDA ADMELOG",
    },
    "EXE": {
        # Cirincione 2017 (PMC5306477): CL=5.06 L/h, Vc≈12.4 L (1구획)
        "k10": 5.06 / 12.4, "k12": 0.0, "k21": 0.0,
        "k_input": K_INPUT_DEFAULT, "mw": 4.20, "BA": 1.00,
        "note": "Exenatide — Cirincione 2017 PMC5306477 (사람 SC BA≈100%; 동물 65-75%)",
    },
    "ETA": {
        # openFDA Enbrel: t½=102h → k10=ln2/102 ; Nestorov 2006 BA=58% (1구획)
        "k10": float(np.log(2) / 102.0), "k12": 0.0, "k21": 0.0,
        "k_input": K_INPUT_DEFAULT, "mw": 149.99, "BA": 0.58,
        "note": "Etanercept — openFDA Enbrel t½102h / Nestorov 2006 (BA 58%)",
    },
    "TRA": {
        # 순수 트라스투주맙(Herceptin) PMID:15868146: CL=0.225 L/day, Vc=2.95 L
        # k12/k21 미확보 → MW 디폴트로 채움 (아래 _fill_missing)
        "k10": 0.225 / 2.95 / 24.0, "k12": None, "k21": None,
        "k_input": K_INPUT_DEFAULT, "mw": 145.50, "BA": 0.77,
        "note": "Trastuzumab(Herceptin 순수항체) PMID:15868146 (BA 77%); "
                "⚠openFDA=KADCYLA(ADC) 다름; k12/k21은 MW 디폴트",
    },
    "RIT": {
        # Rozman 2017 (PMC5510082): CL=0.223, Q=1.04 L/day, Vc=4.15, V2=8.31 L
        "k10": 0.223 / 4.15 / 24.0, "k12": 1.04 / 4.15 / 24.0, "k21": 1.04 / 8.31 / 24.0,
        "k_input": K_INPUT_DEFAULT, "mw": 143.90, "BA": 0.64,
        "note": "Rituximab — Rozman 2017 PMC5510082 / openFDA Rituxan Hycela "
                "(F_SC 0.646FL/0.633CLL, 사람)",
    },
    "BOC": {
        # Bococizumab. 논문 PMID:37994400 (Wang 2023 PopPK, doi:10.1002/psp4.13050)은
        # PubMed 실조회로 실존 확인됨. 단, 아래 k10·BA는 원문 fitted 값을 1:1로
        # 추출한 것이 아니라 파생/예비값이다:
        #   CL/F≈0.83 L/day = dose/AUCinf 역산(가정), BA≈46.5%는 예비 PopPK 보고 수치.
        #   → 원문 fitted CL·V 대조 전까지 '잠정'으로 취급.
        "k10": 0.83 / 3.5 / 24.0, "k12": 0.0, "k21": 0.0,
        "k_input": K_INPUT_DEFAULT, "mw": 145.10, "BA": 0.465,
        "note": "Bococizumab — PMID:37994400 실존확인; k10(CL/F0.83역산)·BA46.5%는 잠정(원문 fitted 미대조)",
    },
    "ALB": {
        # 알부민: FcRn 재활용, 반감기 ~17일
        "k10": float(np.log(2) / (17 * 24)), "k12": 0.02 / 3.5, "k21": 0.02 / 3.0,
        "k_input": K_INPUT_DEFAULT, "mw": 66.5, "BA": None,
        "note": "Human serum albumin — FcRn recycling t½≈17일 (SC 치료제 아님)",
    },
    "LYS": {
        # 신장 sieving 0.8×GFR: CL≈5.76 L/h, Vd≈5 L (1구획)
        "k10": 5.76 / 5.0, "k12": 0.0, "k21": 0.0,
        "k_input": K_INPUT_DEFAULT, "mw": 14.30, "BA": None,
        "note": "Lysozyme — 신장 sieving CL5.76L/h,Vd5L PMID:6504691 (BA 없음)",
    },
}

# ── MW 기반 추정 약물 (전신 PK 임상값 미확보, MW 로그보간) ──
# OVA만 남음(나머지는 위에서 문헌값 확보). 임상 PK 확보 시 교체 권장.
_MW_SCALED_DRUGS = {
    "OVA": (45.00, "Ovalbumin — MW-scaled estimate (PK 측정 연구 없음)"),
}

# ── 추천 모델 매핑 (모델 조건부 기능용) ──
try:
    from drug_model_recommend import DRUG_MODEL as RECOMMENDED_MODEL
except Exception:
    RECOMMENDED_MODEL = {
        "EXE": 1, "INS": 1, "ETA": 1, "IgG": 4, "RIT": 4,
        "TRA": 5, "LYS": 3, "OVA": 3, "BOC": 3, "ALB": 3,
    }


def _scale_by_mw(mw: float) -> dict:
    """분자량(kDa) 기반 전신 PK 추정 (IgG 150 / INS 5.8 로그보간)."""
    mw_igG, mw_ins = 150.0, 5.8
    t = np.clip((np.log(mw) - np.log(mw_ins)) /
                (np.log(mw_igG) - np.log(mw_ins)), 0, 1)
    k10 = np.exp(t * np.log(0.0043) + (1 - t) * np.log(8.68))
    k12 = np.exp(t * np.log(0.0992) + (1 - t) * np.log(4.78))
    k21 = np.exp(t * np.log(0.3448) + (1 - t) * np.log(0.778))
    return {
        "k10": float(k10), "k12": float(k12), "k21": float(k21),
        "k_input": K_INPUT_DEFAULT, "mw": mw, "BA": None,
        "note": f"MW-scaled estimate from IgG/INS endpoints (MW={mw} kDa)",
    }


def get_drug_params(drug: str = "IgG", model=None) -> dict:
    """
    약물 이름으로 파라미터 반환 (원본과 동일한 호출법 유지).

    - model 생략(기본): 원본과 똑같이 DRUG_PARAMS[drug] 반환 → 기존 앱 그대로 동작.
    - model 지정: 그 모델이 추천 모델이면 확보 상수, 아니면 MW 기본값으로 폴백.

    drug: "IgG", "INS", ... 또는 MW 숫자 직접 전달.
    반환 dict: k10, k12, k21, k_input, mw, BA, note  (+model 지정 시 model, applied)
    """
    # 1) 기본 조회 (원본 동작)
    if drug in DRUG_PARAMS:
        base = dict(DRUG_PARAMS[drug])
    else:
        try:
            return _scale_by_mw(float(drug))
        except (TypeError, ValueError):
            du = drug.upper()
            for k in DRUG_PARAMS:
                if k in du or du in k:
                    base = dict(DRUG_PARAMS[k]); drug = k; break
            else:
                raise KeyError(
                    f"약물 '{drug}'을 찾을 수 없습니다. "
                    f"지원: {list(DRUG_PARAMS.keys())} 또는 MW 숫자 입력")

    # 2) model 미지정이면 원본과 동일한 dict 반환 (하위호환)
    if model is None:
        return base

    # 3) model 지정 시 조건부: 추천 모델일 때만 확보 상수 유지, 아니면 MW 폴백
    rec = RECOMMENDED_MODEL.get(drug, 3)
    out = dict(base); out["model"] = model
    if model == rec:
        out["applied"] = f"verified (모델 {model} = 추천)"
    else:
        fb = _scale_by_mw(base.get("mw", 150.0))
        for k in ("k10", "k12", "k21"):
            out[k] = fb[k]
        out["applied"] = f"default (모델 {model} ≠ 추천 {rec})"
        out["note"] = f"MW={base.get('mw')} kDa 로그보간 기본값"
    return out


# ── MW 기반 추정 약물을 DRUG_PARAMS에 등록 (모듈 로드 시) ──
for _abbr, (_mw, _note) in _MW_SCALED_DRUGS.items():
    _p = _scale_by_mw(_mw)
    _p["note"] = _note
    DRUG_PARAMS[_abbr] = _p

# ── 미확보 k(k12/k21=None)를 MW 디폴트로 채움 (TRA 등) ──
for _abbr, _p in DRUG_PARAMS.items():
    if _p.get("k12") is None or _p.get("k21") is None:
        _fb = _scale_by_mw(_p.get("mw", 150.0))
        if _p.get("k12") is None: _p["k12"] = _fb["k12"]
        if _p.get("k21") is None: _p["k21"] = _fb["k21"]


# ── 자체 검증 ──
if __name__ == "__main__":
    print("=== 10종 약물 PK 파라미터 (원본 호출법: get_drug_params(name)) ===\n")
    order = ["EXE", "INS", "LYS", "OVA", "ALB", "RIT", "BOC", "TRA", "ETA", "IgG"]
    for name in order:
        p = get_drug_params(name)
        hl = np.log(2) / p["k10"]
        unit = f"{hl:.1f}hr" if hl < 48 else f"{hl/24:.1f}일"
        ba = p.get("BA")
        ba_s = (f"{ba*100:.0f}%" if isinstance(ba, (int, float))
                else (f"{ba[0]*100:.0f}-{ba[1]*100:.0f}%" if isinstance(ba, tuple) else "—"))
        print(f"[{name:4s}] MW={p['mw']:>6.1f}  k10={p['k10']:.4f} "
              f"k12={p['k12']:.4f} k21={p['k21']:.4f}  (t½ {unit}, BA {ba_s})")
