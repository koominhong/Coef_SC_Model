"""
drug_pk_params.py — 약물별 전신 PK 파라미터 (v3, 하위호환 + 모델 조건부)
====================================================================
BA 계산에 쓰는 전신 PK 파라미터(k10, k12, k21, k_input)를 약물별로 정의한다.

★ v3 설계 (기존 앱 인터페이스 100% 보존)
  - DRUG_PARAMS, _MW_SCALED_DRUGS, get_drug_params(drug) 원본 그대로 유지
    → 기존 앱은 수정 없이 그대로 동작한다.
  - 값만 이번 세션에서 확보한 사람 기준 문헌/규제 상수로 갱신.
  - 260806 검토(최수인) 수정 반영: IgG·EXE·ETA(출처)·TRA·RIT·BOC.
    OVA·ALB는 검토 지적(근거 불명 / t½ 불일치) 미해결 — 값 유지.
  - 추가로 모델 조건부가 필요하면 get_drug_params(drug, model=N) 사용.

추천 모델 (drug_model_recommend.py):
  모델1: EXE, INS, ETA  |  모델3: LYS, OVA, BOC, ALB
  모델4: IgG, RIT       |  모델5: TRA (비활성 → 4 대안)

단위: /hr.  (문헌 L/day → /24, L/hr 그대로)

상수 출처 (사람 기준 우선):
  IgG : SimBiology BA_model_v2.sbproj (k10, BA 96.8%) ; k12·k21 = 항체 실측 4건 중앙값 0.0066/0.0055
  INS : Potocka 2011 PMID:20940337 / openFDA ADMELOG
        CL=43.4, V1=5.0, Q=23.9 L/hr, V2=30.7 L → k10=8.68, k12=4.78, k21=0.778
  EXE : Cirincione 2017 PMC5306477 / openFDA Byetta (1구획)
        원문 2구획(CL 5.06 L/h, Vc 7.03, Vp 7.04 L, CLd 3.72 L/h), t½ 2.4h
        → 모델 1 사용 k10=ln2/2.4=0.2888 ; 사람 SC BA≈100%(동물 65-75%)
  ETA : Nestorov 2004 PMID:16222785 (t½=102h, 1구획)
        k10=ln2/102h=0.0068 ; 사람 SC BA=58%
  TRA : Bruno 2005 PMID:15868146 (CL=0.225 L/day, Vc=2.95 L, K12=0.164, K21=0.101 /day, t½=28.5d)
        k10=0.00318, k12=0.00683, k21=0.00421 ; 사람 SC BA=77% ; ⚠openFDA는 KADCYLA(ADC)라 다름
  RIT : Rozman 2017 PMC5510082 / openFDA Rituxan Hycela (2구획)
        최종모델 CL=0.252, Q=1.02 L/day, Vc=4.62, V2=8.61 L → k10=0.00227, k12=0.00920, k21=0.00494
        (CL2 표적매개 0.278 L/day 미반영) ; F_SC=0.646(FL) ; 계산 말기 t½ 40.4d
  BOC : Wang 2023 PopPK PMID:37994400 2구획: CL=0.227, Q=0.335 L/day, Vc=2.38, Vp=1.95 L
        → k10=0.00397, k12=0.00587, k21=0.00716 ; BA 41.1%
  ALB : t½≈17일 (FcRn 재활용). k10=0.0017 ; SC 치료제 아님(BA 개념 없음)
  LYS : 신장 sieving 0.8×GFR → k10≈1.152 ; PMID:6504691 ; BA 없음
  OVA : PK 측정 연구 없음(모델 항원) → MW 기본 스케일링
"""

import numpy as np

K_INPUT_DEFAULT = 0.1920   # 림프→중앙 전달 속도상수 (약물별 문헌 미보고 → 공통 기본값)


# ── 알려진 약물 파라미터 (직접 확보 상수) ──
DRUG_PARAMS = {
    "IgG": {
        # [260806 검토 수정] k12·k21 종전 0.0992/0.3448 = 항체 실측값의 15~53배
        #   → 0.0066/0.0055 (항체 실측 4건 중앙값). k10은 SimBiology 내부참조 유지.
        "k10": 0.0043, "k12": 0.0066, "k21": 0.0055,
        "k_input": K_INPUT_DEFAULT, "mw": 150, "BA": 0.968,
        "note": "IgG antibody — SimBiology BA_model_v2 (k10); k12/k21 항체 실측 4건 중앙값(260806 검토)",
    },
    "INS": {
        # Potocka 2011 (PMID:20940337): CL=43.4 L/hr, V1=5.0, Q=23.9 L/hr, V2=30.7 L
        "k10": 43.4 / 5.0, "k12": 23.9 / 5.0, "k21": 23.9 / 30.7,
        "k_input": K_INPUT_DEFAULT, "mw": 5.8, "BA": (0.55, 0.77),
        "note": "Human insulin — Potocka 2011 PMID:20940337 / openFDA ADMELOG",
    },
    "EXE": {
        # Cirincione 2017 (PMC5306477): 원문 2구획 CL=5.06 L/h, Vc=7.03 L, Vp=7.04 L, CLd=3.72 L/h
        #   (2구획 k10=0.720, k12=0.529, k21=0.528; t½ 2.4h)
        # [260806 검토 수정] 종전 Vc 12.4 L = 논문 미기재. 모델 1(1구획) 유지 → k10 = ln2/2.4h = 0.2888
        "k10": float(np.log(2) / 2.4), "k12": 0.0, "k21": 0.0,
        "k_input": K_INPUT_DEFAULT, "mw": 4.20, "BA": 1.00,
        "note": "Exenatide — Cirincione 2017 PMC5306477 (사람 SC BA≈100%; 동물 65-75%)",
    },
    "ETA": {
        # Nestorov 2004 (PMID:16222785): t½=102h → k10=ln2/102 ; BA=58% (1구획)
        # [260806 검토 수정] 종전 인용 Nestorov 2006은 popPK 미수록 → 2004년 논문으로 정정. 수치 동일.
        "k10": float(np.log(2) / 102.0), "k12": 0.0, "k21": 0.0,
        "k_input": K_INPUT_DEFAULT, "mw": 149.99, "BA": 0.58,
        "note": "Etanercept — Nestorov 2004 PMID:16222785 t½102h (BA 58%)",
    },
    "TRA": {
        # 순수 트라스투주맙(Herceptin) Bruno 2005 PMID:15868146: CL=0.225 L/day, Vc=2.95 L,
        #   K12=0.164/day, K21=0.101/day (Table 3)
        # [260806 검토 수정] k12·k21 종전 MW 디폴트(0.103/0.347, 논문값의 15·83배) → 논문값
        "k10": 0.225 / 2.95 / 24.0, "k12": 0.164 / 24.0, "k21": 0.101 / 24.0,
        "k_input": K_INPUT_DEFAULT, "mw": 145.50, "BA": 0.77,
        "note": "Trastuzumab(Herceptin 순수항체) Bruno 2005 PMID:15868146 (BA 77%); "
                "⚠openFDA=KADCYLA(ADC) 다름; SC 자료 Quartino 2016 PMID:26645407",
    },
    "RIT": {
        # Rozman 2017 (PMC5510082) 최종모델: CL=0.252, Q=1.02 L/day, Vc=4.62, V2=8.61 L
        # [260806 검토 수정] 종전 0.223/1.04/4.15/8.31 = base model(중간 결과) → 최종모델로 교체.
        #   표적매개 청소율 CL2=0.278 L/day는 미반영.
        "k10": 0.252 / 4.62 / 24.0, "k12": 1.02 / 4.62 / 24.0, "k21": 1.02 / 8.61 / 24.0,
        "k_input": K_INPUT_DEFAULT, "mw": 143.90, "BA": 0.64,
        "note": "Rituximab — Rozman 2017 PMC5510082 / openFDA Rituxan Hycela "
                "(F_SC 0.646 FL, 사람; 최종모델, CL2 미반영)",
    },
    "BOC": {
        # Bococizumab — Wang 2023 PopPK PMID:37994400 (doi:10.1002/psp4.13050), 2구획:
        #   CL=0.227 L/day, Vc=2.38 L, Q=0.335 L/day, Vp=1.95 L ; BA 41.1%
        # [260806 검토 수정] 종전 CL/F 0.83 L/day·BA 46.5% = 추측값 → 논문 표 값으로 전면 교체
        "k10": 0.227 / 2.38 / 24.0, "k12": 0.335 / 2.38 / 24.0, "k21": 0.335 / 1.95 / 24.0,
        "k_input": K_INPUT_DEFAULT, "mw": 145.10, "BA": 0.411,
        "note": "Bococizumab — Wang 2023 PMID:37994400 2구획 popPK (BA 41.1%)",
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
