# 역산된 약물별 k_decay (목표 BA 재현)
# 목표세트: calibration  |  조건: Lp_ve=4.37e-12 고정, p_ve=실측 9종 지수식
# 방법: brentq 정밀 역산 (격자 스캔보다 정확 — RIT은 격자값과 0.874배 차이)
# 검증: 6종 전부 목표 BA를 ±0.001%p 이내로 재현
CALIBRATED_KDECAY = {
    "IgG": 3.4425e-06,   # target BA 73.0%
    "ETA": 7.3119e-06,   # target BA 58.0%
    "TRA": 2.9329e-06,   # target BA 77.0%  ★ 히알루로니다제 병용 제형 기준
    "BOC": 1.5113e-05,   # target BA 41.1%
    "RIT": 5.6748e-06,   # target BA 64.6%  ★ 히알루로니다제 병용 제형 기준
    "INS": 7.2077e-06,   # target BA 66.0%
}

# 목표 BA 1차 출처가 없어 역산 제외 → k_decay_physics(MW) 사용
EXCLUDED_NO_HUMAN_BA = ("EXE", "ALB", "OVA", "LYS")

# 목표 BA가 히알루로니다제 병용 제형 기준인 약물 (ECM 분해로 흡수가 높아진 조건)
HYALURONIDASE_COFORMULATED = ("TRA", "RIT")
