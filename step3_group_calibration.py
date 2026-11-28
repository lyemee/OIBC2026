"""3단계: 팀(집합) 단위 보정.

발전소별 예측을 팀별로 더한 값에 '보정 배율' a 를 곱한다.
    보정된 팀 예측 = a(팀, 구간) × Σ 발전소별 예측
배율은 벌금 공식(SMP·k·|a·P − A|)이 가장 작아지는 값으로 고른다.

[왜 필요한가]
- 2단계 모델은 '발전소 하나하나'를 잘 맞히도록 공부했다.
  그런데 벌금은 '팀 합계'로 매긴다. 발전소별로 가장 좋은 답을 더한 것이
  팀 합계로 가장 좋은 답은 아니다 (절댓값 오차에서는 '중앙값의 합 ≠ 합의 중앙값').
- 모델이 특정 시간대·날씨에서 늘 조금씩 적게/많게 말하는 습관이 있으면 이걸 고친다.

[엿보기 방지]
배율은 검증 1년(2024-06~2025-05)을 보지 않고 정한다.
    보정용 모델: 2021-01 ~ 2023-05 로 학습 → 2023-06 ~ 2024-05 예측 → 여기서 배율 학습
    검증용 예측: 2단계 D 모델 예측(2022-06 ~ 2024-05 학습)에 그 배율을 적용해 채점

    python step3_group_calibration.py
결과:
    outputs/step3_calibration.csv            방법별 점수
    outputs/step3_factors.csv                고른 배율 표
    outputs/step3_val_pred_sites.parquet     보정 후 발전소별 검증 예측
"""
import numpy as np
import pandas as pd

from common import (OUT, VAL_FROM, VAL_TO, TZ, log, load_sites, load_generation,
                    load_forecasts, load_train_smp, penalty, reference_composition)
from step2_forecast_improve import (SITE_COLS, FEATS2, features_both_rounds, fit, to_kwh)

CAL_TRAIN_FROM = pd.Timestamp("2021-01-01 01:00", tz=TZ)
CAL_FROM = pd.Timestamp("2023-06-01 01:00", tz=TZ)
CAL_TO = VAL_FROM - pd.Timedelta(hours=1)
GRID = np.round(np.arange(0.70, 1.301, 0.005), 3)      # 시험해 볼 배율 후보


def train_model_D(train, sites, fa, fb, smp):
    """2단계 최고 방법(D): 두 예보 한 모델 + L1 손실 + 벌금 가중치."""
    d = features_both_rounds(train, sites, fa, fb, None)
    d = d[d.elev > 0].merge(smp[["ts", "smp", "k"]], on="ts", how="left")
    y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
    w = (d.cap * d.smp.fillna(d.smp.median()) * d.k).astype("float32")
    return fit(d[FEATS2].astype("float32"), y, w / w.mean(), objective="l1")


def group_table(pred, actual, comp, smp):
    """(팀, 시각)별 예측합 P, 실적합 A. 실적이 없는 발전소-시각은 양쪽에서 뺀다 (common.penalty 와 같은 규칙)."""
    d = pred.merge(actual[["site_id", "ts", "energy"]], on=["site_id", "ts"])
    d["group"] = d.site_id.map(comp)
    g = d.groupby(["group", "ts"]).agg(P=("kwh", "sum"), A=("energy", "sum")).reset_index()
    g = g.merge(smp[["ts", "smp", "k"]], on="ts")
    g["w"] = g.smp * g.k
    # 팀 예측이 설비용량의 몇 %인지 (흐린 날 / 맑은 날 구분용)
    cap = comp.rename("group").reset_index().merge(load_sites()[["site_id", "capacity_kw"]]) \
              .groupby("group").capacity_kw.sum()
    g["cf"] = g.P / g.group.map(cap)
    return g


BUCKETS = {
    # 이름: (팀, 시각) 행을 어떤 칸으로 묶어서 칸마다 배율 하나를 쓸지
    "팀별 1개":          lambda g: g.group,
    "팀 × 시간대":        lambda g: g.group + "_h" + g.ts.dt.hour.astype(str),
    "팀 × 시간대 × 계절":  lambda g: g.group + "_h" + g.ts.dt.hour.astype(str)
                                   + "_s" + ((g.ts.dt.month % 12) // 3).astype(str),
    "팀 × 시간대 × 맑음정도": lambda g: g.group + "_h" + g.ts.dt.hour.astype(str)
                                   + "_c" + pd.cut(g.cf, [-1, 0.15, 0.35, 9], labels=["흐림", "보통", "맑음"]).astype(str),
}


def best_factor(P, A, w):
    """Σ w·|a·P − A| 를 가장 작게 만드는 a 를 후보 GRID 에서 고른다."""
    loss = np.abs(GRID[:, None] * P[None, :] - A[None, :]) @ w
    return GRID[loss.argmin()]


def fit_factors(g, key):
    g = g.assign(b=key(g))
    return {b: best_factor(x.P.to_numpy(), x.A.to_numpy(), x.w.to_numpy())
            for b, x in g.groupby("b")}


def main() -> None:
    sites = load_sites()[SITE_COLS]
    comp = reference_composition(sites)
    gen = load_generation()
    fa, fb = load_forecasts("train")
    smp = load_train_smp()

    # ── 1. 배율을 정할 '연습 문제' 만들기 ──
    log("보정용 모델 학습 (2021-01 ~ 2023-05)")
    m = train_model_D(gen[(gen.ts >= CAL_TRAIN_FROM) & (gen.ts < CAL_FROM)], sites, fa, fb, smp)
    cidx = pd.DatetimeIndex(smp.ts[(smp.ts >= CAL_FROM) & (smp.ts <= CAL_TO)])
    v = features_both_rounds(None, sites, fa, fb, cidx)
    cal_pred = v[["site_id", "ts"]].assign(kwh=to_kwh(v, m.predict(v[FEATS2].astype("float32"))))
    cal_act = gen[(gen.ts >= CAL_FROM) & (gen.ts <= CAL_TO)]
    gc = group_table(cal_pred, cal_act, comp, smp)
    log(f"연습 문제 준비 완료: {gc.ts.nunique():,}h")

    # ── 2. 검증(모의고사) 예측 = 2단계 D ──
    val_pred = pd.read_parquet(f"{OUT}/step2_val_pred_sites.parquet")
    val_act = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)]
    gv = group_table(val_pred, val_act, comp, smp)

    # 발전소별 예측에 그 발전소가 속한 (팀, 시각)의 배율을 곱한다 → common.penalty 로 채점
    def apply(factors, key):
        f = gv.assign(a=key(gv).map(factors).fillna(1.0))[["group", "ts", "a", "cf"]]
        grid_cf = val_pred.assign(group=val_pred.site_id.map(comp))
        out = grid_cf.merge(f[["group", "ts", "a"]], on=["group", "ts"], how="left")
        return out.assign(kwh=out.kwh * out.a.fillna(1.0))[["site_id", "ts", "kwh"]]

    results = {"보정 없음 (2단계 D)": penalty(val_pred, val_act, comp, smp)}
    kept, rows = {}, []
    for name, key in BUCKETS.items():
        fac = fit_factors(gc, key)
        p = apply(fac, key)
        results[name] = penalty(p, val_act, comp, smp)
        kept[name] = p
        rows += [{"방법": name, "칸": b, "배율": a} for b, a in fac.items()]
        log(f"{name:16s} 칸 {len(fac):3d}개  W = {results[name]['W']/1e8:.3f}억")

    tab = pd.DataFrame(results).T
    base = 2245676836.55                                       # 1단계 기준선 W
    tab["기준선_대비_감소율_%"] = 100 * (1 - tab.W / base)
    tab["2단계_대비_감소율_%"] = 100 * (1 - tab.W / tab.loc["보정 없음 (2단계 D)", "W"])
    tab.to_csv(f"{OUT}/step3_calibration.csv")
    pd.DataFrame(rows).to_csv(f"{OUT}/step3_factors.csv", index=False)

    best = tab.W.idxmin()
    if best in kept:
        kept[best].to_parquet(f"{OUT}/step3_val_pred_sites.parquet", index=False)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print("\n" + tab[["W", "기준선_대비_감소율_%", "2단계_대비_감소율_%", "err_ratio_%"]].to_string())
    print(f"\n→ 최고: {best}")
    fac1 = fit_factors(gc, BUCKETS["팀별 1개"])
    print("팀별 1개 배율 (연습 문제에서 고른 값):", fac1)

    # ── 진단: 보정으로 얻을 수 있는 최대치 ──
    # 모의고사 정답을 보고 배율을 고르는 '반칙 보정'. 실제로 쓸 수는 없고, 상한선을 재는 용도.
    diag = []
    for name, key in BUCKETS.items():
        f = fit_factors(gv, key)
        a = key(gv).map(f)
        diag.append({"방법": name, "반칙 보정 W": float((gv.w * (a * gv.P - gv.A).abs()).sum())})
    diag = pd.DataFrame(diag)
    diag.to_csv(f"{OUT}/step3_oracle.csv", index=False)
    print("\n[반칙 보정 상한선]\n" + diag.to_string(index=False))
    print("모의고사 예측합/실적합:", gv.groupby("group").apply(lambda x: x.P.sum() / x.A.sum()).round(3).to_dict())
    n = gen.assign(m=gen.ts.dt.strftime("%Y-%m")).groupby("m").site_id.nunique()
    print("월별 기록 있는 발전소 수:", n.loc["2023-06":"2025-05"].to_dict())


if __name__ == "__main__":
    main()
