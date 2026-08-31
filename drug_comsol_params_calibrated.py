# 역산된 약물별 k_decay (목표 BA 재현)
# 목표세트: calibration
# 생성: python calibrate_kdecay.py
# drug_comsol_params.py의 각 약물 dict에서 k_decay를 이 값으로 교체하세요.
CALIBRATED_KDECAY = {
    "INS": 1.460e-05,   # target BA 66%
    "IgG": 6.389e-06,   # target BA 70%
    "EXE": 1.272e-09,   # target BA 100%  ⚠ BA가 k_decay에 둔감 — 해 미결정
    "RIT": 9.978e-06,   # target BA 64%
    "BOC": 1.821e-05,   # target BA 46.5%
    "TRA": 4.180e-06,   # target BA 77%
    "ETA": 1.112e-05,   # target BA 58%
}

# 아래 약물은 BA가 k_decay에 둔감해 역산값을 신뢰할 수 없다.
UNIDENTIFIABLE = ['EXE']
