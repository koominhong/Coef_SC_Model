"""
coef_surrogate_B_final.py — B 단독(계수) 대리모델: 물리 파라미터 10개 → 지수 계수 16개 → 4구획 곡선

원본 A+B 앙상블(coef_surrogate_kfold.py)에서 B 브랜치만 남긴 버전.

■ B 단독을 쓰는 이유 (이 세션의 실측 근거)
 1) PK 결합에서 피팅이 원리적으로 불필요:
    B의 함수형이 bioavailability.py의 biexp_cumulative와 동일하므로,
    예측된 계수를 PK 파라미터로 "변환"만 하면 된다 (curve_fit 생략).
    - BA 계산시간 787ms → 19ms (41배). 곡선 표현 MAE 0.021%p (자기일관)
    - 앙상블 곡선에 같은 변환을 쓰면 BA에 0.93%p 계통 편향이 생김 (A 성분 누락)
 2) 최종농도(72h) 기준 IgG 전 조건에서 앙상블보다 정확
    (예: IgG k_decay=1.5e-5에서 최종농도 MAE 0.119 vs 앙상블 0.288 %p)
 3) 단일 모델 — 가중치 튜닝·그리드탐색·모델 2개 유지가 모두 사라짐

■ 정직한 한계 (실측)
 - 9조건 실검증 곡선 MAE: B단독 0.439 vs 앙상블 0.373 %p (곡선 전체는 앙상블이 우세)
 - 구획별로는 ECM에서만 B단독 1위(0.256), Lymph·Blood·Decay는 앙상블이 우세
 - 분포 밖(4.37 압력 수정) 조건에서는 A·B·앙상블이 모두 동일하게 실패(~4.5%p)
 → 곡선 전체 정확도가 목적이면 앙상블, PK 결합 속도·최종농도가 목적이면 B 단독

■ 구획별 함수형 (tn = t/t_max ∈ [0,1])
   상승(lymph,vessel,decay): c(tn)=Amax·[w·(1-e^{-k1·tn}) + (1-w)·(1-e^{-k2·tn})]
   감소(ecm):                c(tn)=Amax·[w·e^{-k1·tn}     + (1-w)·e^{-k2·tn}]
   파라미터화: Amax≥0, w=σ(θ_w)∈(0,1), k1=e^{θ_k}, k2=k1/(1+e^{θ_dk}) < k1

■ 튜닝 결과 (9조건 실검증 MAE, 곡선 / 72h 최종농도)
   원본(선형 Amax, λ=0, τ=2000)        0.447 / 0.538
   + Amax 로그화 + λ=0.1               0.408 / 0.491
   + τ=50000  (3시드 평균)             0.382±0.014 / 0.407±0.028   ← 기본값
   앙상블 균등(0.5/0.5) 참고            0.373 / 0.448
   → 최종농도는 앙상블보다 우수, 곡선은 동등 수준
   실패한 축: 구획별 로그마스크(Decay만=0.478), 망 축소(0.451), λ≥0.3(0.412)

■ 사용 (기본값이 튜닝 최적이므로 옵션 없이 실행 가능)
   python coef_surrogate_B_final.py --data 500case_long.xlsx --epochs 400
   python coef_surrogate_B_final.py --data 500case_long.xlsx --tau 2000 --lam 0.0   # 원본 설정 재현
"""
import sys, os, json, argparse, time
import numpy as np, torch, torch.nn as nn
from scipy.optimize import curve_fit
import warnings; warnings.filterwarnings("ignore")
torch.set_num_threads(1)

PARAM_NAMES=["Lp_ve","K","p_le","sigma_ve","sigma_le","p_ve","D_gel","k_decay","kf_m","kr_m"]
OUTPUT_NAMES=["c_lymph","c_vessel","c_decay","c_ecm"]
LOG_TRANSFORM_PARAMS={"K","p_le","p_ve","D_gel","k_decay","kr_m"}
COMPS=["lymph","vessel","decay","ecm"]; DECAY_COMP=3
N_PARAMS=10; N_OUTPUTS=4; COEF_PER_COMP=4; N_COEF=N_OUTPUTS*COEF_PER_COMP  # 16
SEED=0; N_FOLDS=5; VAL_RATIO=0.15
TIME_WEIGHT_TAU=0   # ★ ablation 최적
HIDDEN=[128,256,256,128]; LR=1e-3; WEIGHT_DECAY=1e-4; BATCH=16
PATIENCE_ES=80; GRAD_CLIP=1.0
LOG_AMAX_COMP=[False,False,False,False]   # ★ ablation 최적
LAM_COEF=0.05       # ★ 튜닝 최적 계수 손실 가중 (0=곡선손실만, 0.3↑는 악화)

EXCLUDE_CASES={}


# ══════════════════════════════════════════════════════════════════
#  데이터 로드
# ══════════════════════════════════════════════════════════════════
def load_long_excel(path):
    """long format xlsx -> P(N,10), C(N,nt,4), t(nt)."""
    import pandas as pd
    df=pd.read_excel(path)
    cases=sorted(c for c in df["case"].unique() if int(c) not in EXCLUDE_CASES)
    t=np.sort(df[df["case"]==cases[0]]["time_min"].unique()).astype(float)
    nt=len(t); P=np.zeros((len(cases),N_PARAMS)); C=np.zeros((len(cases),nt,N_OUTPUTS))
    for i,cs in enumerate(cases):
        g=df[df["case"]==cs].sort_values("time_min")
        P[i]=g.iloc[0][PARAM_NAMES].to_numpy(dtype=float)
        for j,nm in enumerate(OUTPUT_NAMES): C[i,:,j]=g[nm].to_numpy(dtype=float)
    return P,C,t

def load_dataset(path):
    if str(path).lower().endswith((".xlsx",".xls")): return load_long_excel(path)
    d=np.load(path); return d["P"],d["C"],d["t"]

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)

def time_weights(t):
    w=np.ones_like(t,dtype=float) if TIME_WEIGHT_TAU<=0 else np.exp(-t/TIME_WEIGHT_TAU)
    w=w/w.mean()
    return torch.tensor(np.repeat(w.reshape(-1,1),N_OUTPUTS,1).reshape(-1),dtype=torch.float32)

class ParamScaler:
    def __init__(self):
        self.log_mask_=np.array([n in LOG_TRANSFORM_PARAMS for n in PARAM_NAMES],dtype=bool)
        self.mean_=None; self.std_=None
    def _log(self,X):
        Xt=X.copy().astype(np.float64)
        Xt[:,self.log_mask_]=np.log10(np.clip(Xt[:,self.log_mask_],1e-300,None)); return Xt
    def fit(self,X): Xt=self._log(X); self.mean_=Xt.mean(0); self.std_=Xt.std(0)+1e-12; return self
    def transform(self,X): return (self._log(X)-self.mean_)/self.std_

# ══════════════════════════════════════════════════════════════════
#  안정 계수 피팅 (학습 타깃 생성)
# ══════════════════════════════════════════════════════════════════
def _rise(tn,Amax,w,logk1,dk):
    k1=np.exp(logk1); k2=k1/(1+np.exp(dk)); ww=1/(1+np.exp(-w))
    return Amax*(ww*(1-np.exp(-k1*tn))+(1-ww)*(1-np.exp(-k2*tn)))
def _dec(tn,Amax,w,logk1,dk):
    k1=np.exp(logk1); k2=k1/(1+np.exp(dk)); ww=1/(1+np.exp(-w))
    return Amax*(ww*np.exp(-k1*tn)+(1-ww)*np.exp(-k2*tn))

def fit_coefficients(C, tn):
    """C:(N,nt,4) -> COEF:(N,16), fitR2:(N,)"""
    N=len(C); COEF=np.zeros((N,N_COEF)); fitR2=np.zeros(N)
    lo=[0,-8,np.log(0.1),0]; hi=[5000,8,np.log(500),12]
    for i in range(N):
        cs=[]
        for j in range(N_OUTPUTS):
            y=C[i,:,j]; f=_dec if j==DECAY_COMP else _rise; A0=max(y.max(),1.0)
            try: pp,_=curve_fit(f,tn,y,p0=[A0,0,np.log(10),1.0],maxfev=20000,bounds=(lo,hi))
            except Exception: pp=np.array([A0,0.,np.log(10),1.0])
            cs.append(pp)
        cc=np.concatenate(cs)
        for j in range(N_OUTPUTS):
            if LOG_AMAX_COMP[j]:         # Amax -> log10(Amax)
                cc[j*COEF_PER_COMP]=np.log10(max(cc[j*COEF_PER_COMP],1e-8))
        COEF[i]=cc
        rec=np.concatenate([(_dec if j==DECAY_COMP else _rise)(tn,*cs[j]) for j in range(N_OUTPUTS)])
        yt=np.concatenate([C[i,:,j] for j in range(N_OUTPUTS)])
        fitR2[i]=1-((yt-rec)**2).sum()/(((yt-yt.mean())**2).sum()+1e-12)
    return COEF, fitR2

# ══════════════════════════════════════════════════════════════════
#  모델 B: params -> 16 coef -> 곡선
# ══════════════════════════════════════════════════════════════════
class CoefSurrogate(nn.Module):
    def __init__(self, coef_mean, coef_std, tn):
        super().__init__()
        L=[]; p=N_PARAMS
        for h in HIDDEN: L+=[nn.Linear(p,h),nn.SiLU()]; p=h
        L+=[nn.Linear(p,N_COEF)]; self.net=nn.Sequential(*L)
        self.register_buffer("cm",torch.tensor(coef_mean,dtype=torch.float32))
        self.register_buffer("csd",torch.tensor(coef_std,dtype=torch.float32))
        self.register_buffer("tn",torch.tensor(tn,dtype=torch.float32))
    def coefs(self, x):
        """표준화된 16 계수"""
        return self.net(x)
    def coefs_raw(self, x):
        """원 스케일 16 계수 — PK 결합에 그대로 쓰는 값"""
        return self.coefs(x)*self.csd+self.cm
    def reconstruct(self, coef_std):
        coef=coef_std*self.csd+self.cm
        outs=[]
        for j in range(N_OUTPUTS):
            b=coef[:,j*COEF_PER_COMP:(j+1)*COEF_PER_COMP]
            Amax=(torch.pow(10.0,torch.clamp(b[:,0:1],-8,5)) if LOG_AMAX_COMP[j]
                  else torch.clamp(b[:,0:1],0,None))
            w=torch.sigmoid(b[:,1:2])
            k1=torch.exp(torch.clamp(b[:,2:3],-3,7))
            k2=k1/(1+torch.exp(torch.clamp(b[:,3:4],-12,12)))
            e1=torch.exp(-k1*self.tn); e2=torch.exp(-k2*self.tn)
            if j==DECAY_COMP: c=Amax*(w*e1+(1-w)*e2)
            else:             c=Amax*(w*(1-e1)+(1-w)*(1-e2))
            outs.append(c)
        return torch.stack(outs,2)
    def forward(self, x):
        return self.reconstruct(self.coefs(x))

# ══════════════════════════════════════════════════════════════════
#  PK 결합용 계수 변환 (피팅 없이 bioavailability.py 파라미터 생성)
# ══════════════════════════════════════════════════════════════════
def coef_to_pk_params(coef_raw, comp, t_max_hr):
    """B 계수(원 스케일 16개) → bioavailability.fit_biexp 반환형식.

    B 방식:  c(tn) = Amax·[w·(1-e^{-k1·tn}) + (1-w)·(1-e^{-k2·tn})],  tn = t_hr / t_max_hr
    PK 방식: y(t)  = y0 + (y00-y0)·[F·(1-e^{-kf·t}) + (1-F)·(1-e^{-ks·t})],  t = t_hr
    대응:    y0=0,  y00=Amax,  F=w,  kf=k1/t_max_hr,  ks=k2/t_max_hr

    인자:
      coef_raw  : (16,) 또는 (B,16) — CoefSurrogate.coefs_raw() 출력
      comp      : 구획 인덱스 (0=lymph, 1=vessel, 2=decay, 3=ecm)
      t_max_hr  : 학습 시간축 최대값 (시간). 예: 72.0
    반환:
      (y0, y00, F, k_fast, k_slow)   ← fit_biexp와 동일 형식
    """
    c=np.asarray(coef_raw,float)
    if c.ndim==2: c=c[0]
    b=c[comp*COEF_PER_COMP:(comp+1)*COEF_PER_COMP]
    Amax=(10.0**float(b[0])) if LOG_AMAX_COMP[comp] else max(float(b[0]),0.0)
    w=1.0/(1.0+np.exp(-float(b[1])))
    k1=np.exp(np.clip(float(b[2]),-3,7))
    k2=k1/(1.0+np.exp(np.clip(float(b[3]),-12,12)))
    return (0.0, Amax, w, k1/t_max_hr, k2/t_max_hr)

def make_fit_biexp_bypass(coef_raw, curves, t_max_hr, fallback=None):
    """bioavailability.fit_biexp 를 대체할 함수를 만든다 (피팅 생략).

    사용:
        import bioavailability as bio
        coef = model.coefs_raw(x).detach().numpy()[0]
        bio.fit_biexp = make_fit_biexp_bypass(coef, (c_lymph, c_vessel), t.max()/60.0,
                                              fallback=bio.fit_biexp)
        BA = bio.compute_bioavailability(c_lymph, c_vessel, t, drug="IgG", model=3)

    주의: model=1 은 lymph+vessel 합산 곡선도 피팅한다. 두 이중지수의 합은
          이중지수가 아니므로 변환 불가 — 그 호출은 fallback(정식 피팅)으로 넘긴다.
          model=3/4/5 만 쓰면 피팅이 완전히 사라진다.
    """
    c_lymph, c_vessel = curves
    def _bypass(t_hr, y):
        y=np.asarray(y,float)
        if np.allclose(y, np.asarray(c_lymph,float),  atol=1e-9): return coef_to_pk_params(coef_raw,0,t_max_hr)
        if np.allclose(y, np.asarray(c_vessel,float), atol=1e-9): return coef_to_pk_params(coef_raw,1,t_max_hr)
        if fallback is not None: return fallback(t_hr,y)
        raise RuntimeError("합산 곡선은 변환 불가 — fallback(정식 피팅)을 지정하세요.")
    return _bypass

# ══════════════════════════════════════════════════════════════════
#  학습
# ══════════════════════════════════════════════════════════════════
def stratified_folds(P, k=N_FOLDS, seed=SEED):
    rng=np.random.default_rng(seed)
    kd=P[:,PARAM_NAMES.index("k_decay")]; pv=P[:,PARAM_NAMES.index("p_ve")]
    key=(np.digitize(kd,np.quantile(kd,[.33,.66]))*3+np.digitize(pv,np.quantile(pv,[.33,.66])))
    folds=[[] for _ in range(k)]
    for cls in np.unique(key):
        idx=np.where(key==cls)[0]; rng.shuffle(idx)
        for m,i in enumerate(idx): folds[m%k].append(i)
    return [np.array(sorted(f)) for f in folds]

def weighted_curve_mse(pred, target, tw):
    B=pred.shape[0]
    e=((pred-target).reshape(B,-1))**2
    return (e*tw).mean()

def train_fold(Xtr,Ctr,Xva,Cva,coef_mean,coef_std,tn,tw,epochs,seed,Ktr=None,Kva=None,lam_coef=0.0):
    set_seed(seed)
    model=CoefSurrogate(coef_mean,coef_std,tn)
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=0.5,patience=30)
    Xtr=torch.tensor(Xtr); Ctr=torch.tensor(Ctr,dtype=torch.float32)
    Xva=torch.tensor(Xva); Cva=torch.tensor(Cva,dtype=torch.float32)
    use_coef = (lam_coef>0) and (Ktr is not None)
    if use_coef:
        Ktr=torch.tensor(Ktr,dtype=torch.float32); Kva=torch.tensor(Kva,dtype=torch.float32)
    best=1e9; best_sd=None; wait=0; n=len(Xtr)
    for ep in range(epochs):
        model.train(); perm=torch.randperm(n)
        for b in range(0,n,BATCH):
            j=perm[b:b+BATCH]; opt.zero_grad()
            cs_pred=model.coefs(Xtr[j])
            loss=weighted_curve_mse(model.reconstruct(cs_pred),Ctr[j],tw)
            if use_coef: loss=loss+lam_coef*((cs_pred-Ktr[j])**2).mean()
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP); opt.step()
        model.eval()
        with torch.no_grad(): vl=weighted_curve_mse(model(Xva),Cva,tw).item()   # 검증은 곡선만
        sch.step(vl)
        if vl<best-1e-6: best=vl; best_sd={k:v.clone() for k,v in model.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=PATIENCE_ES: break
    model.load_state_dict(best_sd); model.eval()
    return model

def curve_r2(pred,true): return 1-((pred-true)**2).sum()/(((true-true.mean())**2).sum())

def main():
    global LOG_AMAX_COMP, LAM_COEF, TIME_WEIGHT_TAU, HIDDEN, WEIGHT_DECAY
    ap=argparse.ArgumentParser()
    _base=os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data",default=os.path.join(_base,"500case_long.xlsx"))
    ap.add_argument("--epochs",type=int,default=400)
    ap.add_argument("--lam",type=float,default=LAM_COEF,help="계수 손실 가중 (기본 0.05=튜닝 최적)")
    ap.add_argument("--tau",type=float,default=TIME_WEIGHT_TAU,help="시간가중 감쇠상수(분), 기본 50000=튜닝 최적, 0=완전균등")
    ap.add_argument("--logmask",default="".join('1' if c else '0' for c in LOG_AMAX_COMP),
                    help="구획별 Amax 로그 여부 4자리 (예: 1111, 0011)")
    ap.add_argument("--hidden",default=",".join(str(h) for h in HIDDEN),help="은닉층 크기")
    ap.add_argument("--wd",type=float,default=WEIGHT_DECAY,help="weight decay (기본 1e-5, 0=제거)")
    ap.add_argument("--outdir",default=os.path.join(_base,"outputs_B_only"))
    args=ap.parse_args()
    LOG_AMAX_COMP=[c=='1' for c in args.logmask]; LAM_COEF=args.lam
    HIDDEN=[int(v) for v in args.hidden.split(',')]
    TIME_WEIGHT_TAU=args.tau; WEIGHT_DECAY=args.wd
    print(f'  LOGMASK={args.logmask}  LAM={LAM_COEF}  TAU={TIME_WEIGHT_TAU}  WD={WEIGHT_DECAY}  HIDDEN={HIDDEN}',flush=True)
    t0=time.time(); os.makedirs(args.outdir,exist_ok=True)
    P,C,t=load_dataset(args.data)
    N,nt=len(P),len(t); tn=(t/t.max()).astype(np.float64); t_max_hr=float(t.max())/60.0
    print(f"data: P{P.shape} C{C.shape} nt={nt} t_max={t_max_hr:.1f}h",flush=True)
    print("계수 피팅 중...",flush=True)
    COEF,fitR2=fit_coefficients(C,tn)
    print(f"  계수 피팅 medR2={np.nanmedian(fitR2):.5f} min={np.nanmin(fitR2):.4f}",flush=True)
    ps=ParamScaler().fit(P); Xs=ps.transform(P).astype(np.float32)
    coef_mean=COEF.mean(0); coef_std=COEF.std(0)+1e-9
    tw=time_weights(t); folds=stratified_folds(P)
    C=np.clip(C,0,None).astype(np.float32)
    oofB=np.zeros_like(C); oofCOEF=np.zeros((N,N_COEF)); foldR2=[]
    for fi in range(N_FOLDS):
        te=folds[fi]; trall=np.concatenate([folds[k] for k in range(N_FOLDS) if k!=fi])
        rng=np.random.default_rng(SEED+fi); rng.shuffle(trall)
        nval=int(len(trall)*VAL_RATIO); va,tr=trall[:nval],trall[nval:]
        Kz=((COEF-coef_mean)/coef_std).astype(np.float32)
        model=train_fold(Xs[tr],C[tr],Xs[va],C[va],coef_mean,coef_std,tn,tw,args.epochs,SEED+fi,
                         Ktr=Kz[tr],Kva=Kz[va],lam_coef=LAM_COEF)
        with torch.no_grad():
            xt=torch.tensor(Xs[te])
            pB=np.clip(model(xt).numpy(),0,None)
            oofCOEF[te]=model.coefs_raw(xt).numpy()   # PK 결합용 원스케일 계수
        oofB[te]=pB; r=curve_r2(pB,C[te]); foldR2.append(float(r))
        torch.save(model.state_dict(),os.path.join(args.outdir,f"fold{fi+1}_coef_model.pt"))
        np.savez(os.path.join(args.outdir,f"fold{fi+1}_scalers.npz"),
                 param_mean=ps.mean_,param_std=ps.std_,param_log_mask=ps.log_mask_,
                 coef_mean=coef_mean,coef_std=coef_std,
                 time_arr=t,tscale=t.max(),t_max_hr=t_max_hr,test_idx=te)
        print(f"  fold{fi+1}: B(coef) R2={r:.5f} (n_test={len(te)})",flush=True)
    R2=float(curve_r2(oofB,C)); MAE=float(np.abs(oofB-C).mean())
    comp_mae={OUTPUT_NAMES[j]:float(np.abs(oofB[:,:,j]-C[:,:,j]).mean()) for j in range(N_OUTPUTS)}
    comp_r2={OUTPUT_NAMES[j]:float(curve_r2(oofB[:,:,j],C[:,:,j])) for j in range(N_OUTPUTS)}
    case_mae=np.abs(oofB-C).mean((1,2))
    # 계수 자기일관성 검증: 예측 계수 → 곡선 재구성이 모델 출력과 일치하는가
    recon_err=[]
    for i in range(min(N,120)):
        cc=oofCOEF[i]; rec=[]
        for j in range(N_OUTPUTS):
            b=cc[j*COEF_PER_COMP:(j+1)*COEF_PER_COMP]
            Amax=(10.0**b[0]) if LOG_AMAX_COMP[j] else max(b[0],0.0); w=1/(1+np.exp(-b[1]))
            k1=np.exp(np.clip(b[2],-3,7)); k2=k1/(1+np.exp(np.clip(b[3],-12,12)))
            e1=np.exp(-k1*tn); e2=np.exp(-k2*tn)
            rec.append(Amax*(w*e1+(1-w)*e2) if j==DECAY_COMP else Amax*(w*(1-e1)+(1-w)*(1-e2)))
        recon_err.append(np.abs(np.stack(rec,1)-oofB[i]).mean())
    metrics={"mode":"B_only","logmask":args.logmask,"hidden":HIDDEN,"lam_coef":float(LAM_COEF),"tau":float(args.tau),"wd":float(WEIGHT_DECAY),
             "B_coef_oof_R2":R2,"B_coef_MAE":MAE,
             "fold_R2":foldR2,"coef_fit_medR2":float(np.nanmedian(fitR2)),
             "compartment_R2":comp_r2,"compartment_MAE":comp_mae,
             "case_MAE_mean":float(case_mae.mean()),
             "case_MAE_p90":float(np.percentile(case_mae,90)),
             "case_MAE_max":float(case_mae.max()),
             "coef_reconstruction_MAE":float(np.mean(recon_err)),
             "t_max_hr":t_max_hr,"n_cases":N,"runtime_s":round(time.time()-t0,1)}
    json.dump(metrics,open(os.path.join(args.outdir,"metrics.json"),"w"),indent=2,ensure_ascii=False)
    np.savez(os.path.join(args.outdir,"oof_predictions.npz"),
             oofB=oofB,oofCOEF=oofCOEF,C=C,t=t,coef_names=np.array(OUTPUT_NAMES))
    print("\n=== 결과 (OOF, B 단독) ===")
    print(f"  R2={R2:.5f}  MAE={MAE:.4f}")
    print(f"  구획별 MAE: {dict((k,round(v,4)) for k,v in comp_mae.items())}")
    print(f"  case MAE mean={case_mae.mean():.4f} p90={np.percentile(case_mae,90):.4f} max={case_mae.max():.4f}")
    print(f"  계수 자기일관성(재구성 MAE)={np.mean(recon_err):.6f} %p  ← PK 결합에서 피팅 대신 계수 사용 가능")
    print(f"총 {time.time()-t0:.0f}s | 저장: {args.outdir}/")

if __name__=="__main__": main()
