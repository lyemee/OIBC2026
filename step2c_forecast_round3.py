"""2c단계: 예측 개선 3라운드 (현재 최고 G 에서 출발, 좋아질 때만 남기기).

    G. 출발점            : 2b단계 최고 (저장된 예측을 그대로 사용, 다시 학습하지 않음)
    I. + 앞뒤 시간 창 넓히기 : ±1h → ±2h (구름은 ±3h), 구름 들쭉날쭉함(표준편차), 시정·운고·습도 추가
    J. + 발전소 성능 점수   : 맑은 날 낮의 평균 이용률, 오전/오후 비율 (학습 기간 기록만으로 계산)
    K. + 여러 모델 평균     : 씨앗이 다른 모델 3개의 평균

[모의고사를 덜 엿보기]
검증 1년을 홀수 달 / 짝수 달로 나눈다.
    - 아이디어를 남길지 버릴지는 '홀수 달 W' 로만 정한다.
    - 최종 보고 점수는 '짝수 달 W' 로 낸다 (고를 때 안 본 달).
팀 나누기도 같은 규칙: 홀수 달로 팀을 정하고 짝수 달로 채점한다.

[덮어쓰기 없음]
현재 최고 결과(step2b_*, step4b_*) 파일은 건드리지 않고 step2c_* 로 새로 저장한다.

    python step2c_forecast_round3.py
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import (DATA, TZ, OUT, VAL_FROM, VAL_TO, log, load_sites, load_generation, load_forecasts,
                    load_train_smp, penalty, reference_composition)
from step2_forecast_improve import SITE_COLS, PARAMS, features_both_rounds, to_kwh
from step2b_forecast_more import ALL_FROM, FEATS3
import step4_composition as S4

VARS_A = ["wa_cloud", "wa_rain", "wa_humidity"]
VARS_B = ["wb_cloud", "wb_uv_idx", "wb_precip_prob", "wb_ceiling", "wb_vis", "wb_rel_hum"]
CLOUDS = ["wa_cloud", "wb_cloud"]


# ── I. 넓은 시간 창 특징 ────────────────────────────────────────────────
def window_features(f, station, cols):
    r17 = f[f["round"] == 17].set_index([station, "ts"])[cols]
    r10 = f[f["round"] == 10].set_index([station, "ts"])[cols]
    x = r17.combine_first(r10).reset_index()
    out = x[[station, "ts"]].copy()
    for c in cols:
        out[c] = x[c].astype("float32")
    for c in cols:
        lags = (1, 2, 3) if c in CLOUDS else (1, 2)
        for L in lags:
            for sgn, nm in ((L, f"m{L}"), (-L, f"p{L}")):
                s = x[[station, "ts", c]].assign(ts=x.ts + pd.Timedelta(hours=sgn)).rename(columns={c: f"{c}_{nm}"})
                out = out.merge(s, on=[station, "ts"], how="left")
                out[f"{c}_{nm}"] = out[f"{c}_{nm}"].astype("float32")
    for c in CLOUDS:
        if c in cols:
            win = [c] + [f"{c}_{p}{L}" for L in (1, 2, 3) for p in ("m", "p")]
            out[f"{c}_std7"] = out[win].std(axis=1).astype("float32")      # 7시간 동안 구름이 얼마나 들쭉날쭉한지
    day = (x.ts - pd.Timedelta(hours=1)).dt.floor("D")
    hr = x.ts.dt.hour
    dm = x[(hr >= 8) & (hr <= 18)].assign(day=day).groupby([station, "day"])[cols].mean().astype("float32")
    dm.columns = [f"{c}_daymean" for c in cols]
    out = out.assign(day=day).merge(dm.reset_index(), on=[station, "day"], how="left").drop(columns=["day"] + cols)
    return out


def window_names(cols):
    names = []
    for c in cols:
        for L in ((1, 2, 3) if c in CLOUDS else (1, 2)):
            names += [f"{c}_m{L}", f"{c}_p{L}"]
    names += [f"{c}_std7" for c in cols if c in CLOUDS] + [f"{c}_daymean" for c in cols]
    return names


WIN_FEATS = window_names(VARS_A) + window_names(VARS_B)
BASE_FEATS = [f for f in FEATS3 if not (f.endswith(("_m1", "_p1", "_daymean")))]   # G 의 기본 특징 (앞뒤 시간 제외)
FEATS_I = BASE_FEATS + WIN_FEATS
SITE_FEATS = ["site_peak_cf", "site_ampm"]


# ── J. 발전소 성능 점수 (학습 기간만 사용) ──────────────────────────────
def site_scores(d):
    """맑은 날(두 예보 모두 구름 30% 미만) 기록으로 발전소의 '체력'과 '방향'을 잰다."""
    clear = d[(d.wa_cloud_r17 < 30) & (d.wb_cloud_r17 < 30)].assign(cf=d.energy / d.cap)
    h = clear.ts.dt.hour
    peak = clear[h.between(12, 14)].groupby("site_id").cf.agg(["median", "size"])
    am = clear[h.between(9, 10)].groupby("site_id").cf.mean()
    pm = clear[h.between(15, 16)].groupby("site_id").cf.mean()
    s = pd.DataFrame({"site_peak_cf": peak["median"].where(peak["size"] >= 30),
                      "site_ampm": (am / pm).where(peak["size"] >= 30)})
    return s.astype("float32").reset_index()


# ── 채점 ────────────────────────────────────────────────────────────────
def main() -> None:
    sites = load_sites()[SITE_COLS]
    comp = reference_composition(sites)
    gen = load_generation()
    fa, fb = load_forecasts("train")
    smp = load_train_smp()
    val = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)]
    odd_val, even_val = val[val.ts.dt.month % 2 == 1], val[val.ts.dt.month % 2 == 0]

    rows, preds = [], {}

    def score(name, p, note=""):
        r = {"방법": name, "W_홀수달(고르기용)": penalty(p, odd_val, comp, smp)["W"],
             "W_짝수달(보고용)": penalty(p, even_val, comp, smp)["W"],
             "W_1년": penalty(p, val, comp, smp)["W"], "비고": note}
        rows.append(r)
        preds[name] = p
        log(f"{name:22s} 홀수 {r['W_홀수달(고르기용)']/1e8:.3f}억 | 짝수 {r['W_짝수달(보고용)']/1e8:.3f}억 | 1년 {r['W_1년']/1e8:.3f}억")
        return r["W_홀수달(고르기용)"]

    # G: 저장된 예측
    best_name = "G. 출발점 (2b단계 최고)"
    best_W = score(best_name, pd.read_parquet(f"{OUT}/step2b_val_pred_sites.parquet"))

    # 특징 만들기
    xa = window_features(fa, "wa_station", VARS_A)
    # 운고(wb_ceiling)는 기준선이 읽지 않는 변수라 여기서만 따로 읽어 붙인다
    ceil = pd.read_parquet(f"{DATA}/train/forecast_wb.parquet", columns=["wb_station", "round", "ts", "wb_ceiling"])
    ceil["ts"] = pd.to_datetime(ceil.ts).dt.tz_convert(TZ).astype(fb.ts.dtype)
    xb = window_features(fb.merge(ceil, on=["wb_station", "round", "ts"], how="left"), "wb_station", VARS_B)
    del ceil
    log(f"넓은 시간 창 특징 {len(WIN_FEATS)}개")

    def build(base, index):
        d = features_both_rounds(base, sites, fa, fb, index)
        return d.merge(xa, on=["wa_station", "ts"], how="left").merge(xb, on=["wb_station", "ts"], how="left")

    d = build(gen[(gen.ts >= ALL_FROM) & (gen.ts < VAL_FROM)], None)
    d = d[d.elev > 0].merge(smp[["ts", "smp", "k"]], on="ts", how="left")
    y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
    w = (d.cap * d.smp.fillna(d.smp.median()) * d.k).astype("float32")
    w = w / w.mean()
    sc = site_scores(d)
    d = d.merge(sc, on="site_id", how="left")
    vidx = pd.DatetimeIndex(smp.ts[(smp.ts >= VAL_FROM) & (smp.ts <= VAL_TO)])
    v = build(None, vidx).merge(sc, on="site_id", how="left")
    log(f"학습 {d.shape}, 검증 격자 {v.shape}")

    def run(feats, seed=0):
        m = lgb.LGBMRegressor(objective="l1", **{**PARAMS, "random_state": seed})
        m.fit(d[feats].astype("float32"), y, sample_weight=w)
        return v[["site_id", "ts"]].assign(kwh=to_kwh(v, m.predict(v[feats].astype("float32"))))

    # G 의 특징(FEATS3)은 넓은 시간 창 특징 안에 같은 이름·같은 계산으로 모두 들어 있다.
    assert set(FEATS3) <= set(d.columns)
    best_feats = FEATS3

    # I
    W_I = score("I. + 앞뒤 시간 창 넓히기", run(FEATS_I))
    if W_I < best_W:
        best_name, best_W, best_feats = "I. + 앞뒤 시간 창 넓히기", W_I, FEATS_I
    log(f"→ 현재 최고: {best_name}")

    # J: 현재 최고의 특징 위에 더한다
    nm = "J. + 발전소 성능 점수"
    base_name = best_name[0]
    W_J = score(nm, run(best_feats + SITE_FEATS), note=f"기반: {base_name}")
    if W_J < best_W:
        best_name, best_W, best_feats = nm, W_J, best_feats + SITE_FEATS
    log(f"→ 현재 최고: {best_name}")

    # K: 현재 최고에 씨앗 2개를 더해 평균
    ps = [preds[best_name]] + [run(best_feats, seed=s) for s in (1, 2)]
    avg = ps[0][["site_id", "ts"]].assign(kwh=np.mean([p.kwh.to_numpy() for p in ps], axis=0))
    nm = "K. + 여러 모델 평균 (3개)"
    W_K = score(nm, avg, note=f"기반: {best_name}")
    if W_K < best_W:
        best_name, best_W = nm, W_K

    tab = pd.DataFrame(rows).set_index("방법")
    tab["기준선_대비_1년_%"] = 100 * (1 - tab["W_1년"] / 2245676836.55)
    tab.to_csv(f"{OUT}/step2c_ablation.csv")
    preds[best_name].to_parquet(f"{OUT}/step2c_val_pred_sites.parquet", index=False)
    log(f"최종 선택(홀수 달 기준): {best_name}")

    # ── 팀 나누기: 홀수 달로 고르고 짝수 달로 채점 (G 와 최종을 같은 기준으로 비교) ──
    comp_rows = []
    for label, file in (("G", "step2b_val_pred_sites.parquet"), ("최종", "step2c_val_pred_sites.parquet")):
        S4.PRED_FILE = file
        s_, E, ww, ts = S4.error_matrix()
        cap = s_.capacity_kw.to_numpy()
        hi = cap.sum() - S4.LO
        odd = np.asarray(ts.month % 2 == 1)
        ref = (reference_composition(s_) == "G1").to_numpy()
        x = S4.search(E[odd], ww[odd], cap, hi)
        comp_rows.append({"예측": label, "참조배정_짝수달W": S4.cost(ref, E[~odd], ww[~odd]),
                          "담금질_짝수달W": S4.cost(x, E[~odd], ww[~odd])})
    ct = pd.DataFrame(comp_rows)
    ct.to_csv(f"{OUT}/step2c_composition_even.csv", index=False)

    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print("\n" + tab.to_string())
    print("\n[팀 나누기 포함, 짝수 달 W]\n" + ct.to_string(index=False))


if __name__ == "__main__":
    main()
