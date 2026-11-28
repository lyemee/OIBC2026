"""2단계: 발전소별 예측 모델 개선 (구성은 참조 배정으로 고정).

기준선에서 한 번에 하나씩만 바꿔 가며 W 가 얼마나 줄어드는지 잰다 (Ablation).
    A. 기준선            : 라운드별 모델 2개, L2 손실, 가중치 없음 → 두 예측 평균
    B. + 두 예보 한 모델  : 10시·17시 예보를 '한 모델'이 같이 본다 (+ 두 예보 차이)
    C. + L1 손실         : 벌금은 |오차| 이므로 '제곱'이 아니라 '절댓값' 오차로 학습
    D. + 벌금 가중치      : 행마다 가중치 = 설비용량 × SMP × k  (벌금 공식과 동일)
    E. + 발전소 ID       : 발전소마다 다른 버릇(패널 방향·노후)을 따로 배우게 함

    python step2_forecast_improve.py
결과:
    outputs/step2_ablation.csv                단계별 점수
    outputs/step2_val_pred_sites.parquet      가장 좋은 방법의 발전소별 검증 예측
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import (B, OUT, TRAIN_FROM, VAL_FROM, VAL_TO, log, load_sites,
                    load_generation, load_forecasts, load_train_smp, penalty,
                    reference_composition)

SITE_COLS = ["site_id", "current_group", "capacity_kw", "lat", "lon",
             "wa_station", "wb_station"]
WX = B.WA_COLS + B.WB_COLS                       # 예보 변수 15개
GEO = ["elev", "azim", "cosz", "doy_sin", "doy_cos", "hour", "cap", "lat", "lon"]
DIFF = ["wa_cloud", "wb_cloud", "wb_uv_idx", "wa_rain", "wb_precip_prob"]

PARAMS = dict(n_estimators=600, learning_rate=0.06, num_leaves=127,
              min_child_samples=200, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, n_jobs=-1, random_state=0)


def features_both_rounds(base, sites, fa, fb, index):
    """10시 예보와 17시 예보를 '옆으로 나란히' 붙인 특징 행렬.

    한쪽 라운드가 비어 있으면 다른 라운드 값으로 채운다 (시험 구간 A 예보 결측 대비).
    """
    d17 = B.features(base, sites, fa, fb, index, 17)
    d17 = d17.rename(columns={c: f"{c}_r17" for c in WX})
    a10 = fa[fa["round"] == 10].drop(columns="round").rename(columns={c: f"{c}_r10" for c in B.WA_COLS})
    b10 = fb[fb["round"] == 10].drop(columns="round").rename(columns={c: f"{c}_r10" for c in B.WB_COLS})
    d = d17.merge(a10, on=["wa_station", "ts"], how="left").merge(b10, on=["wb_station", "ts"], how="left")
    for c in WX:
        d[f"{c}_r17"] = d[f"{c}_r17"].fillna(d[f"{c}_r10"])
        d[f"{c}_r10"] = d[f"{c}_r10"].fillna(d[f"{c}_r17"])
    for c in DIFF:                                  # 예보가 하루 사이 바뀐 정도 = 불확실성 신호
        d[f"{c}_d"] = d[f"{c}_r17"] - d[f"{c}_r10"]
    d["site_cat"] = d.site_id.str[2:].astype("int16")
    return d


FEATS2 = [f"{c}_r10" for c in WX] + [f"{c}_r17" for c in WX] + [f"{c}_d" for c in DIFF] + GEO


def fit(X, y, w=None, objective="regression", cat=None):
    m = lgb.LGBMRegressor(objective=objective, **PARAMS)
    return m.fit(X, y, sample_weight=w, categorical_feature=cat or "auto")


def to_kwh(v, p):
    return np.where(v.elev.to_numpy() > 0, np.clip(p, 0, None), 0.0) * v.cap.to_numpy()


def main() -> None:
    sites = load_sites()[SITE_COLS]
    gen = load_generation()
    fa, fb = load_forecasts("train")
    smp = load_train_smp()
    comp = reference_composition(sites)

    train = gen[(gen.ts >= TRAIN_FROM) & (gen.ts < VAL_FROM)]
    val = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)]
    vidx = pd.DatetimeIndex(smp.ts[(smp.ts >= VAL_FROM) & (smp.ts <= VAL_TO)])
    results, preds = {}, {}

    def score(name, pred):
        results[name] = penalty(pred, val, comp, smp)
        preds[name] = pred
        log(f"{name:28s} W = {results[name]['W']/1e8:7.3f}억  오차율 {results[name]['err_ratio_%']:.2f}%")

    # ── A. 기준선 (1단계 결과 재사용) ──
    score("A. 기준선", pd.read_parquet(f"{OUT}/step1_val_pred_sites.parquet"))

    # ── 공통 학습 행렬 (두 라운드 나란히) ──
    d = features_both_rounds(train, sites, fa, fb, None)
    d = d[d.elev > 0].merge(smp[["ts", "smp", "k"]], on="ts", how="left")
    y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
    w = (d.cap * d.smp.fillna(d.smp.median()) * d.k).astype("float32")
    w = w / w.mean()
    v = features_both_rounds(None, sites, fa, fb, vidx)
    log(f"학습 행렬 {d.shape}, 검증 격자 {v.shape}")

    X, Xv = d[FEATS2].astype("float32"), v[FEATS2].astype("float32")
    out = lambda p: v[["site_id", "ts"]].assign(kwh=to_kwh(v, p))

    m = fit(X, y);                       score("B. +두 예보 한 모델", out(m.predict(Xv)))
    m = fit(X, y, objective="l1");       score("C. +L1 손실", out(m.predict(Xv)))
    m = fit(X, y, w, objective="l1");    score("D. +벌금 가중치", out(m.predict(Xv)))

    Xc, Xvc = X.assign(site_cat=d.site_cat.values), Xv.assign(site_cat=v.site_cat.values)
    m = fit(Xc, y, w, objective="l1", cat=["site_cat"])
    score("E. +발전소 ID", out(m.predict(Xvc)))

    # ── 저장 ──
    tab = pd.DataFrame(results).T
    base_W = tab.loc["A. 기준선", "W"]
    tab["W_감소율_%"] = 100 * (1 - tab.W / base_W)
    tab.to_csv(f"{OUT}/step2_ablation.csv")
    best = tab.W.idxmin()
    preds[best].to_parquet(f"{OUT}/step2_val_pred_sites.parquet", index=False)

    cols = ["W", "W_감소율_%", "err_ratio_%", "S", "W_complete_hours_only", "cancel_ratio"]
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print("\n" + tab[cols].to_string())
    print(f"\n→ 최고: {best}  (기준선 대비 W {tab.loc[best, 'W_감소율_%']:.1f}% 감소)")


if __name__ == "__main__":
    main()
