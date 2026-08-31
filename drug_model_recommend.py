"""
drug_model_recommend.py — 약물별 추천 약동학 모델
====================================================
Kagan 2014 논문 근거로 각 약물에 적합한 모델을 추천한다.
추천은 기본값일 뿐이며 사용자가 변경 가능하다.

근거:
  EXE → 모델1 (Michaelis-Menten, Chen 2013)
  INS → 모델1 (단순 흡수, Potocka 2011)
  ETA → 모델1 (first-order, Table 3, F=58%)
  IgG → 모델4 (redistribution, 큰 분자 대표)
  RIT → 모델4 (FcRn/항체 redistribution)
  TRA → 모델5 (7구획, Dahlberg 2014) ※비활성 → 모델4 대안
  LYS, OVA, BOC, ALB → 모델3 (논문 직접 근거 없음, 기본)
"""

DRUG_MODEL = {
    "EXE": 1, "INS": 1, "ETA": 1,
    "IgG": 4, "RIT": 4,
    "TRA": 5,
    "LYS": 3, "OVA": 3, "BOC": 3, "ALB": 3,
}

# 추천 근거 설명
DRUG_MODEL_REASON = {
    "EXE": "논문: Michaelis-Menten 흡수 (Chen 2013)",
    "INS": "논문: 단순 1차 흡수 (Potocka 2011)",
    "ETA": "논문: first-order, F≈58% (Table 3)",
    "IgG": "논문: 큰 분자 redistribution 중요",
    "RIT": "논문: 항체 FcRn 매개 (redistribution 근사)",
    "TRA": "논문: 7구획 모델 (Dahlberg 2014). 데이터 부족으로 비활성 → 모델 4 권장",
    "LYS": "논문 직접 근거 없음 → 기본 모델",
    "OVA": "논문 직접 근거 없음 → 기본 모델",
    "BOC": "논문 직접 근거 없음 → 기본 모델",
    "ALB": "논문에서 흡수촉진제로 언급 → 기본 모델",
}

# 논문 근거가 명확한 약물 (추천 신뢰도 높음)
VALIDATED_DRUGS = {"EXE", "INS", "ETA", "IgG", "RIT", "TRA"}


def recommend_model(drug):
    """약물 → 추천 모델 번호. 모르는 약물은 기본 3."""
    return DRUG_MODEL.get(drug, 3)


def recommend_reason(drug):
    """추천 근거 문자열."""
    return DRUG_MODEL_REASON.get(drug, "기본 모델")


def is_validated(drug):
    """논문 근거가 명확한지."""
    return drug in VALIDATED_DRUGS


if __name__ == "__main__":
    print("=== 약물별 추천 모델 ===")
    for d, m in DRUG_MODEL.items():
        tag = "✓" if d in VALIDATED_DRUGS else "기본"
        print(f"  {d}: 모델{m} [{tag}] — {DRUG_MODEL_REASON[d]}")
