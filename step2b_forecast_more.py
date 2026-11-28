"""2b단계: 예측 추가 개선 (2단계 D 에서 출발, 하나씩 더하기).

    D. 출발점           : 2단계 최고 (두 예보 한 모델 + L1 + 벌금 가중치), 학습 2022-06 ~ 2024-05
    F. + 데이터 늘리기   : 학습을 2021-01 부터 전부 사용
    G. + 앞뒤 시간 예보  : 1시간 전·후 예보, 그날 낮 평균 구름
    H. + 설정 조정       : 나무 크기·학습 속도·나무 개수를 '연습 문제'로 골라 적용

[엿보기 방지]
H 의 설정은 모의고사(2024-06 ~ 2025-05)가 아니라 연습 문제로 고른다.
    연습: 2021-01 ~ 2023-05 로 학습 → 2023-06 ~ 2024-05 로 평가 (early stopping)

    python step2b_forecast_more.py
결과:
    outputs/step2b_ablation.csv              단계별 점수 (참조 배정 기준)
    outputs/step2b_tuning.csv                설정 후보별 연습 문제 점수
    outputs/step2b_val_pred_sites.parquet    가장 좋은 방법의 발전소별 검증 예측
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import (B, OUT, TZ, TRAIN_FROM, VAL_FROM, VAL_TO, log, load_sites,
                    load_generation, load_forecasts, load_train_smp, penalty,
                    reference_composition)
from step2_forecast_improve import SITE_COLS, FEATS2, PARAMS, features_both_rounds, to_kwh

ALL_FROM = pd.Timestamp("2021-01-01 01:00", tz=TZ)
TUNE_VAL_FROM = pd.Timestamp("2023-06-01 01:00", tz=TZ)

NB_A = ["wa_cloud", "wa_rain"]                       # 앞뒤 시간을 볼 예보 변수
NB_B = ["wb_cloud", "wb_uv_idx", "wb_precip_prob"]


# ── 앞뒤 시간 예보 특징 ──────────────────────────────────────────────────
def neighbor_features(f, station, cols):
    """관측소·시각별로 1시간 전/후 예보와 그날 낮(7~18시) 평균을 만든다.
    17시 예보를 쓰고, 없으면 10시 예보로 채운다. 둘 다 예측시점 전에 발표된 예보라 반칙이 아니다."""
    r17 = f[f["round"] == 17].set_index([station, "ts"])[cols]
    r10 = f[f["round"] == 10].set_index([station, "ts"])[cols]
    x = r17.combine_first(r10).reset_index()
    out = x[[station, "ts"]].copy()
    for lag, name in ((1, "m1"), (-1, "p1")):           # m1 = 1시간 전, p1 = 1시간 후
        s = x.assign(ts=x.ts + pd.Timedelta(hours=lag))
        out = out.merge(s.rename(columns={c: f"{c}_{name}" for c in cols}), on=[station, "ts"], how="left")
    day = (x.ts - pd.Timedelta(hours=1)).dt.floor("D")
    hour = x.ts.dt.hour
    dm = x[(hour >= 8) & (hour <= 18)].assign(day=day).groupby([station, "day"])[cols].mean()
    dm.columns = [f"{c}_daymean" for c in cols]
    out = out.assign(day=day).merge(dm.reset_index(), on=[station, "day"], how="left").drop(columns="day")
    return out


NEW_FEATS = ([f"{c}_{s}" for c in NB_A + NB_B for s in ("m1", "p1")]
             + [f"{c}_daymean" for c in NB_A + NB_B])
FEATS3 = FEATS2 + NEW_FEATS


def build(base, sites, fa, fb, index, xa, xb):
    d = features_both_rounds(base, sites, fa, fb, index)
    return d.merge(xa, on=["wa_station", "ts"], how="left").merge(xb, on=["wb_station", "ts"], how="left")


def train_rows(gen, lo, hi, sites, fa, fb, xa, xb, smp):
    d = build(gen[(gen.ts >= lo) & (gen.ts < hi)], sites, fa, fb, None, xa, xb)
    d = d[d.elev > 0].merge(smp[["ts", "smp", "k"]], on="ts", how="left")
    y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
    w = (d.cap * d.smp.fillna(d.smp.median()) * d.k).astype("float32")
    return d, y, w / w.mean()


def lgbm(params, X, y, w):
    return lgb.LGBMRegressor(objective="l1", **params).fit(X, y, sample_weight=w)


# ── 실행 ────────────────────────────────────────────────────────────────
def main() -> None:
    sites = load_sites()[SITE_COLS]
    comp = reference_composition(sites)
    gen = load_generation()
    fa, fb = load_forecasts("train")
    smp = load_train_smp()
    xa = neighbor_features(fa, "wa_station", NB_A)
    xb = neighbor_features(fb, "wb_station", NB_B)
    val = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)]
    vidx = pd.DatetimeIndex(smp.ts[(smp.ts >= VAL_FROM) & (smp.ts <= VAL_TO)])
    v = build(None, sites, fa, fb, vidx, xa, xb)
    log(f"앞뒤 시간 특징 {len(NEW_FEATS)}개 추가, 검증 격자 {v.shape}")

    results, preds = {}, {}

    def score(name, model, feats):
        p = v[["site_id", "ts"]].assign(kwh=to_kwh(v, model.predict(v[feats].astype("float32"))))
        results[name] = penalty(p, val, comp, smp)
        preds[name] = p
        log(f"{name:24s} W = {results[name]['W']/1e8:7.3f}억  오차율 {results[name]['err_ratio_%']:.2f}%")

    # D: 출발점 (2단계와 같은 설정을 다시 학습 → 재현 확인)
    d, y, w = train_rows(gen, TRAIN_FROM, VAL_FROM, sites, fa, fb, xa, xb, smp)
    score("D. 출발점 (2단계 최고)", lgbm(PARAMS, d[FEATS2].astype("float32"), y, w), FEATS2)

    # F: 2021-01 부터 전부
    d, y, w = train_rows(gen, ALL_FROM, VAL_FROM, sites, fa, fb, xa, xb, smp)
    log(f"학습 행 {len(d):,} (2021-01 ~ 2024-05)")
    score("F. + 데이터 늘리기", lgbm(PARAMS, d[FEATS2].astype("float32"), y, w), FEATS2)

    # G: + 앞뒤 시간 예보
    XG = d[FEATS3].astype("float32")
    score("G. + 앞뒤 시간 예보", lgbm(PARAMS, XG, y, w), FEATS3)

    # H: 설정 조정 — 연습 문제(2021-01~2023-05 학습, 2023-06~2024-05 평가)에서 고른다
    dt, yt, wt = train_rows(gen, ALL_FROM, TUNE_VAL_FROM, sites, fa, fb, xa, xb, smp)
    dv, yv, wv = train_rows(gen, TUNE_VAL_FROM, VAL_FROM, sites, fa, fb, xa, xb, smp)
    cands = [dict(num_leaves=63, min_child_samples=200), dict(num_leaves=127, min_child_samples=200),
             dict(num_leaves=255, min_child_samples=100)]
    tune = []
    for c in cands:
        prm = {**PARAMS, **c, "learning_rate": 0.03, "n_estimators": 4000}
        m = lgb.LGBMRegressor(objective="l1", **prm).fit(
            dt[FEATS3].astype("float32"), yt, sample_weight=wt,
            eval_set=[(dv[FEATS3].astype("float32"), yv)], eval_sample_weight=[wv],
            callbacks=[lgb.early_stopping(100, verbose=False)])
        tune.append({**c, "best_iter": m.best_iteration_, "연습문제_가중L1": m.best_score_["valid_0"]["l1"]})
        log(f"  설정 {c} → 나무 {m.best_iteration_}개, 연습 문제 가중 L1 {tune[-1]['연습문제_가중L1']:.5f}")
    tune = pd.DataFrame(tune)
    tune.to_csv(f"{OUT}/step2b_tuning.csv", index=False)
    b = tune.loc[tune["연습문제_가중L1"].idxmin()]
    best_params = {**PARAMS, "num_leaves": int(b.num_leaves), "min_child_samples": int(b.min_child_samples),
                   "learning_rate": 0.03, "n_estimators": int(b.best_iter * 1.1)}   # 학습 기간이 1년 길어서 10% 더
    score("H. + 설정 조정", lgbm(best_params, XG, y, w), FEATS3)

    # 저장
    tab = pd.DataFrame(results).T
    tab["기준선_대비_감소율_%"] = 100 * (1 - tab.W / 2245676836.55)
    tab["D_대비_감소율_%"] = 100 * (1 - tab.W / tab.iloc[0].W)
    tab.to_csv(f"{OUT}/step2b_ablation.csv")
    best = tab.W.idxmin()
    preds[best].to_parquet(f"{OUT}/step2b_val_pred_sites.parquet", index=False)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print("\n" + tab[["W", "기준선_대비_감소율_%", "D_대비_감소율_%", "err_ratio_%"]].to_string())
    print(f"\n→ 최고: {best}  / 고른 설정: {dict(b)}")


if __name__ == "__main__":
    main()
