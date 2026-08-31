# Coef_SC_Model

피하주사(subcutaneous, SC) 약물동태 예측용 **COMSOL 대리모델(surrogate model)** 과
Streamlit 앱.

COMSOL 유한요소 시뮬레이션 500 케이스를 학습한 신경망이 물성 파라미터 10개를 받아
주사부위 4구획 농도-시간 곡선(0–72 h)을 예측하고, 이어서 전신 약동학 지표
(생체이용률 BA, 흡수속도 Ka, Tmax, 반감기)를 계산한다.
모든 예측에는 **split-conformal 예측구간(95% / 99%)** 이 함께 표시된다.

---

## 빠른 시작

```bash
git clone https://github.com/<사용자명>/Coef_SC_Model.git
cd Coef_SC_Model
pip install -r requirements.txt

python kfold_coef_app.py          # 또는
streamlit run kfold_coef_app.py
```

학습된 가중치(`outputs_B_only/`)가 저장소에 포함되어 있어 clone 직후 바로 실행된다.

---

## 모델

### 입력 — 물성 파라미터 10개

`Lp_ve`, `K`, `p_le`, `sigma_ve`, `sigma_le`, `p_ve`, `D_gel`, `k_decay`, `kf_m`, `kr_m`

### 출력 — 주사부위 4구획, 42개 시점 (0–72 h)

| 구획 | 의미 |
|---|---|
| `c_lymph`  | 림프 경로 흡수 |
| `c_vessel` | 혈관 경로 흡수 |
| `c_decay`  | 주사부위 분해 |
| `c_ecm`    | ECM 잔류 |

### 구조 — 계수 대리모델 (coefficient surrogate)

곡선을 직접 회귀하지 않는다. MLP(`[128, 256, 256, 128]`, SiLU)가 구획당 4개씩
**총 16개 계수**를 예측하고, 그 계수로 이중지수 곡선을 해석적으로 재구성한다.

```
흡수 구획:  c(t) = Amax · [ w·(1 − e^(−k₁t)) + (1−w)·(1 − e^(−k₂t)) ]
감소 구획:  c(t) = Amax · [ w·e^(−k₁t) + (1−w)·e^(−k₂t) ]
```

곡선이 물리적으로 단조·유계인 형태를 벗어날 수 없다는 것이 장점이다.
5-fold 교차검증으로 학습하고 fold 평균을 예측으로 쓴다.

### 성능 (honest 5-fold OOF, 500 케이스)

| 지표 | 값 |
|---|---|
| OOF R² | 0.9994 |
| 케이스 평균 MAE | 0.45 %농도 |
| 90 분위 MAE | 0.77 %농도 |

구획별 MAE: `c_lymph` 0.68 · `c_vessel` 0.33 · `c_decay` 0.23 · `c_ecm` 0.55

---

## 예측구간

앙상블 표준편차를 쓰지 않는다. 그 방식은 명목 95% 구간의 실측 coverage가
55%까지 떨어져 심하게 과신했다.

대신 **honest 5-fold OOF 잔차 500 케이스**로 보정한 split-conformal 분위수를 쓴다.
시점·구획별 절대잔차의 유한표본 보정 분위수 `k = ⌈(n+1)(1−α)⌉` 이다.

반복 분할 검증 (calibration 380 / test 120, 100회):

| 명목 | 실측 coverage |
|---|---|
| 95% | **95.0%** (91.8 – 96.8) |
| 99% | **99.2%** (97.7 – 99.9) |

`conformal_quantiles.npz`가 없으면 앱이 `outputs_B_only/oof_predictions.npz`에서
자동으로 다시 계산한다. `make_conformal.py`를 직접 실행하면 위 coverage 검증
결과와 구간 폭을 함께 출력한다.

### 알려진 한계

- 5-fold OOF 잔차는 각 모델이 80% 데이터로 학습된 결과라 신규 표본과 엄밀히
  교환가능하지 않다. coverage는 근사이며, 위 실측치가 그 근사의 품질이다.
- 분위수가 **시점 조건부일 뿐 파라미터 조건부가 아니다.** 특정 약물에서 값이
  거의 0인 구획(예: 후반부 `c_ecm`)은 다른 파라미터 조합의 큰 잔차가 폭에
  섞여 들어와 구간이 과도하게 넓어진다.

---

## 약동학 (전신)

주사부위 흡수 곡선(`c_lymph`, `c_vessel`)을 SimBiology 기반 구획모델에 넣어
IV 대비 SC 혈장 곡선을 만들고 `BA = AUC_SC / AUC_IV` 를 계산한다.

모델 1–5 중 약물별 추천 모델을 기본 선택한다(`drug_model_recommend.py`).
**모델 5(7구획)는 사용 불가** — 전·후방 림프절 분리 데이터가 필요한데 현재
COMSOL 출력은 림프 구획이 하나뿐이다. 모델 4로 대체한다.

수록 약물 10종 (분자량순): EXE(4.2 kDa) · INS(5.8) · LYS(14.3) · OVA(45) ·
ALB(66.5) · RIT(143.9) · BOC(145.1) · TRA(145.5) · ETA(150) · IgG(150).
미등록 약물은 분자량만 입력하면 물리 공식으로 10개 파라미터를 추정한다
(sigma·D_gel·투과도는 검증됨, `k_decay`는 근사, `kf_m`·`kr_m`은 최근접 분자량
약물에서 차용).

---

## 파일 구성

| 파일 | 역할 |
|---|---|
| `kfold_coef_app.py` | Streamlit 앱 (진입점) |
| `coef_surrogate_B_only.py` | 대리모델 학습 스크립트 |
| `make_conformal.py` | conformal 분위수 생성 + coverage 검증 |
| `bioavailability.py` | 전신 PK·BA 계산 (모델 1–5) |
| `calibrate_kdecay.py` | 목표 BA를 재현하는 `k_decay` 역산 |
| `drug_comsol_params.py` | 약물별 COMSOL 파라미터, 분자량 기반 추정 |
| `drug_pk_params.py` | 약물별 전신 PK 파라미터 |
| `drug_model_recommend.py` | 약물별 PK 모델 추천 |
| `outputs_B_only/` | 학습된 5-fold 가중치, 스케일러, OOF 예측, metrics |
| `conformal_quantiles.npz` | split-conformal 분위수 (없으면 자동 생성) |
| `500case_long.xlsx` | COMSOL 시뮬레이션 원본 데이터 500 케이스 |
| `model_diagram_*.png` | PK 모델 1–5 구조도 |

## 재현

```bash
python coef_surrogate_B_only.py   # 500케이스 → 5-fold 학습 → outputs_B_only/
python make_conformal.py          # OOF 잔차 → conformal_quantiles.npz + coverage 검증
python calibrate_kdecay.py        # 목표 BA 역산 (--targets estimate 로 문헌값 세트)
```

재학습 후에는 `conformal_quantiles.npz`를 지워야 새 잔차로 다시 보정된다.
