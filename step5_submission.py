"""5단계-1: 최종 제출 파일 만들기 (대회 평가 구간 2025-06 ~ 2026-05).

- 예측 모델: 2c단계 최종 방법 J (두 예보 + L1 + 벌금 가중치 + 넓은 시간 창 + 발전소 성능 점수)
- 학습 데이터: 2021-01 ~ 2025-05 전부 (모의고사 1년까지 포함 = 공부 자료를 끝까지 다 씀)
- 팀 배정: 4c단계 최종 구성 (outputs/step4c_composition.csv)

이 구간은 정답이 공개되지 않아 채점할 수 없다. 대신 형식 검사와 상식 검사를 한다.

    python step5_submission.py
결과:
    submission/composition.csv   (헤더 포함 254행)
    submission/forecast.csv      (헤더 포함 17,521행)
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import (DATA, TZ, OUT, PROJECT, log, load_sites, load_generation,
                    load_forecasts, load_train_smp)
from step2_forecast_improve import SITE_COLS, PARAMS, features_both_rounds, to_kwh
from step2b_forecast_more import ALL_FROM
from step2c_forecast_round3 import (VARS_A, VARS_B, FEATS_I, SITE_FEATS, window_features, site_scores)

SUB = os.path.join(PROJECT, "submission")
os.makedirs(SUB, exist_ok=True)
FEATS_J = FEATS_I + SITE_FEATS


def load_window(split, fa, fb):
    ceil = pd.read_parquet(f"{DATA}/{split}/forecast_wb.parquet", columns=["wb_station", "round", "ts", "wb_ceiling"])
    ceil["ts"] = pd.to_datetime(ceil.ts).dt.tz_convert(TZ).astype(fb.ts.dtype)
    xa = window_features(fa, "wa_station", VARS_A)
    xb = window_features(fb.merge(ceil, on=["wb_station", "round", "ts"], how="left"), "wb_station", VARS_B)
    return xa, xb


def main() -> None:
    sites = load_sites()[SITE_COLS]
    gen = load_generation()
    smp = load_train_smp()

    # ── 학습: 2021-01 ~ 2025-05 전부 ──
    fa, fb = load_forecasts("train")
    xa, xb = load_window("train", fa, fb)
    d = features_both_rounds(gen[gen.ts >= ALL_FROM], sites, fa, fb, None)
    d = d.merge(xa, on=["wa_station", "ts"], how="left").merge(xb, on=["wb_station", "ts"], how="left")
    d = d[d.elev > 0].merge(smp[["ts", "smp", "k"]], on="ts", how="left")
    y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
    w = (d.cap * d.smp.fillna(d.smp.median()) * d.k).astype("float32")
    sc = site_scores(d)
    d = d.merge(sc, on="site_id", how="left")
    log(f"학습 행렬 {d.shape} ({d.ts.min():%Y-%m} ~ {d.ts.max():%Y-%m}), 성능 점수 있는 발전소 {sc.site_peak_cf.notna().sum()}곳")
    model = lgb.LGBMRegressor(objective="l1", **PARAMS).fit(d[FEATS_J].astype("float32"), y, sample_weight=w / w.mean())
    log("학습 완료")
    del d, y, w, fa, fb, xa, xb

    # ── 평가 구간 예측 ──
    test_smp = pd.read_csv(f"{DATA}/smp.csv")
    index = pd.DatetimeIndex(pd.to_datetime(test_smp.ts).dt.tz_convert(TZ))
    fa, fb = load_forecasts("test")
    xa, xb = load_window("test", fa, fb)
    v = features_both_rounds(None, sites, fa, fb, index)
    v = v.merge(xa, on=["wa_station", "ts"], how="left").merge(xb, on=["wb_station", "ts"], how="left")
    v = v.merge(sc, on="site_id", how="left")
    v["kwh"] = to_kwh(v, model.predict(v[FEATS_J].astype("float32")))
    log(f"평가 구간 예측 {len(v):,}행, 예보 결측 행 비율 {v.wa_cloud_r17.isna().mean():.4%}")

    comp = pd.read_csv(f"{OUT}/step4c_composition.csv")
    v["group"] = v.site_id.map(comp.set_index("site_id").group)
    f = v.groupby(["group", "ts"], as_index=False).kwh.sum().rename(columns={"kwh": "forecast_kwh"})
    f = f.sort_values(["group", "ts"])
    f["ts"] = f.ts.dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(r"(\d{2})(\d{2})$", r"\1:\2", regex=True)

    # ── 형식 검사 (README 규칙) ──
    allsites = load_sites()
    cap = allsites.set_index("site_id").capacity_kw
    gcap = comp.assign(c=comp.site_id.map(cap)).groupby("group").c.sum()
    assert len(comp) == 253 and set(comp.site_id) == set(allsites.site_id), "구성: 253개소 전부여야 함"
    assert set(comp.group) == {"G1", "G2"} and (gcap >= 20000).all(), f"구성: 용량 제약 위반 {gcap.to_dict()}"
    assert len(f) == 17520 and f.groupby("group").size().eq(8760).all(), "예측: 팀마다 8,760행"
    assert f.forecast_kwh.notna().all() and (f.forecast_kwh >= 0).all(), "예측: 0 이상, 결측 없음"
    assert f.ts.str.endswith("+09:00").all(), "예측: ts 에 타임존 필요"
    comp.to_csv(f"{SUB}/composition.csv", index=False)
    f.to_csv(f"{SUB}/forecast.csv", index=False)
    log(f"형식 검사 통과 → submission/ 저장. 팀 용량 {gcap.round(1).to_dict()}")

    # ── 상식 검사: 모의고사 1년 실제 발전량과 월별 합계 비교 ──
    f2 = f.assign(m=pd.to_datetime(f.ts).dt.tz_convert(TZ).dt.month)
    mon = f2.groupby("m").forecast_kwh.sum() / 1e6
    act = gen[gen.ts >= pd.Timestamp("2024-06-01 01:00", tz=TZ)]
    full = act.groupby(act.ts.dt.month).energy.sum() / 1e6
    chk = pd.DataFrame({"평가구간_예측_GWh": mon.round(2), "작년_실적_GWh(결측 포함)": full.round(2)})
    chk.to_csv(f"{OUT}/step5_monthly_check.csv")
    print("\n" + chk.to_string())
    print(f"\n예측 1년 합계 {mon.sum():.1f} GWh / 작년 실적 합계 {full.sum():.1f} GWh (작년은 결측 때문에 조금 작음)")


if __name__ == "__main__":
    main()
