"""1단계: 기준선(baseline.py)을 '검증 구간'에서 재현하고 페널티 W 를 잰다.

baseline.py 는 2023-06~2025-05 로 학습해 대회 평가 구간(정답 없음)을 예측한다.
여기서는 같은 모델·같은 피처를 '1년 앞당겨' 쓴다.
    학습: 2022-06 ~ 2024-05 (2년)   →   검증: 2024-06 ~ 2025-05 (1년, 정답 있음)
이 검증 W 가 이후 모든 개선의 '0점 기준'이 된다.

    python step1_baseline_validation.py
결과:
    outputs/step1_val_pred_sites.parquet   발전소별 검증 예측 (다음 단계에서 재사용)
    outputs/step1_result.csv               점수 요약
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import (B, OUT, TRAIN_FROM, VAL_FROM, VAL_TO, log, load_sites,
                    load_generation, load_forecasts, load_train_smp, penalty,
                    reference_composition)

SITE_COLS = ["site_id", "current_group", "capacity_kw", "lat", "lon",
             "wa_station", "wb_station"]


def main() -> None:
    sites = load_sites()[SITE_COLS]
    gen = load_generation()
    fa, fb = load_forecasts("train")
    smp = load_train_smp()

    train = gen[(gen.ts >= TRAIN_FROM) & (gen.ts < VAL_FROM)]
    val = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)]
    log(f"학습 {len(train):,}행  /  검증 {len(val):,}행")

    val_index = pd.DatetimeIndex(smp.ts[(smp.ts >= VAL_FROM) & (smp.ts <= VAL_TO)])
    log(f"검증 시각 {len(val_index):,}h ({val_index[0]} ~ {val_index[-1]})")

    # ── baseline.py 와 똑같이: 라운드(10시·17시 예보)마다 모델 하나씩 ──
    preds = []
    for r in B.ROUNDS:
        d = B.features(train, sites, fa, fb, None, r)
        d = d[d.elev > 0]                                   # 밤은 학습에서 뺀다
        y = (d.energy / d.cap).clip(0, 1.2).astype("float32")   # 이용률
        X = d[B.FEATS].astype("float32")
        model = lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.06, num_leaves=127,
            min_child_samples=200, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, verbose=-1, n_jobs=-1, random_state=0).fit(X, y)
        log(f"round={r} 학습 완료 {X.shape}")

        # 검증 구간: 253개소 × 8,760h 격자 전체를 예측 (실제 제출과 같은 방식)
        v = B.features(None, sites, fa, fb, val_index, r)
        p = np.where(v.elev.to_numpy() > 0, model.predict(v[B.FEATS].astype("float32")), 0.0)
        v["kwh"] = np.clip(p, 0, None) * v.cap.to_numpy()
        preds.append(v[["site_id", "ts", "kwh"]])

    # 두 라운드 예측의 평균 = 시각당 하나의 입찰 (baseline.py 와 동일)
    pred = pd.concat(preds).groupby(["site_id", "ts"], as_index=False).kwh.mean()
    pred.to_parquet(f"{OUT}/step1_val_pred_sites.parquet", index=False)

    comp = reference_composition(sites)
    res = penalty(pred, val, comp, smp)

    # 참고용 비교 대상: "항상 0이라고 예측" (아무것도 안 했을 때 얼마나 벌금을 내나)
    zero = pred.assign(kwh=0.0)
    res0 = penalty(zero, val, comp, smp)

    table = pd.DataFrame({"기준선(LightGBM)": res, "전부 0 예측": res0})
    table.to_csv(f"{OUT}/step1_result.csv")
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print("\n" + table.to_string())
    print(f"\n→ 기준선 검증 페널티 W = {res['W']:,.0f} 원 "
          f"(G1 {res['W_G1']:,.0f} / G2 {res['W_G2']:,.0f})")


if __name__ == "__main__":
    main()
