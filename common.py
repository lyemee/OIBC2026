"""프로젝트 공통 도구: 경로, 데이터 읽기, 검증 구간 정의, 페널티 W 계산.

모든 단계(step1, step2, ...)가 이 파일을 같이 쓴다.
그래야 "점수 계산 방법"이 단계마다 달라지지 않는다.
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np
import pandas as pd

# ── 경로 ────────────────────────────────────────────────────────────────
PROJECT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(PROJECT), "01_participant_dataset")
OUT = os.path.join(PROJECT, "outputs")
os.makedirs(OUT, exist_ok=True)

# 대회가 준 baseline.py 의 함수(solar, features, FEATS ...)를 그대로 가져다 쓴다.
# baseline.py 파일 자체는 수정하지 않는다.
sys.path.insert(0, DATA)
import baseline as B  # noqa: E402

TZ = "Asia/Seoul"

# ── 검증 설계 ───────────────────────────────────────────────────────────
# 대회 평가 구간(2025-06 ~ 2026-05)은 정답이 없으므로,
# 학습 구간의 마지막 1년을 "가짜 시험"으로 떼어 놓는다.
# 기준선은 '평가 직전 2년'으로 학습하므로, 검증에서도 '검증 직전 2년'으로 학습한다.
TRAIN_FROM = pd.Timestamp("2022-06-01 01:00", tz=TZ)
VAL_FROM = pd.Timestamp("2024-06-01 01:00", tz=TZ)
VAL_TO = pd.Timestamp("2025-06-01 00:00", tz=TZ)   # 포함

_t0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _t0:6.1f}s] {msg}", flush=True)


# ── 데이터 읽기 ─────────────────────────────────────────────────────────
def _to_kst(s: pd.Series) -> pd.Series:
    # 파일마다 시각 정밀도(ms/us)가 달라 merge 가 꼬이지 않도록 하나로 맞춘다.
    return pd.to_datetime(s).dt.tz_convert(TZ).astype(f"datetime64[ns, {TZ}]")


def load_sites() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, "sites.csv"))


def load_generation() -> pd.DataFrame:
    g = pd.read_parquet(os.path.join(DATA, "train", "generation.parquet"))
    g["ts"] = _to_kst(g.ts)
    return g


def load_forecasts(split: str = "train"):
    fa = pd.read_parquet(os.path.join(DATA, split, "forecast_wa.parquet"),
                         columns=["wa_station", "round", "ts"] + B.WA_COLS)
    fb = pd.read_parquet(os.path.join(DATA, split, "forecast_wb.parquet"),
                         columns=["wb_station", "round", "ts"] + B.WB_COLS)
    fa["ts"] = _to_kst(fa.ts)
    fb["ts"] = _to_kst(fb.ts)
    return fa, fb


def load_train_smp() -> pd.DataFrame:
    """학습 구간 SMP 에 대회와 같은 규칙으로 가중치 k 를 붙인다 (ts 의 시가 11~15 → 3)."""
    s = pd.read_csv(os.path.join(DATA, "train", "smp.csv"))
    s["ts"] = _to_kst(s.ts)
    s["k"] = np.where(s.ts.dt.hour.between(11, 15), 3, 1)
    return s


# ── 점수: 페널티 W ──────────────────────────────────────────────────────
def penalty(pred: pd.DataFrame, actual: pd.DataFrame, composition: pd.Series,
            smp: pd.DataFrame) -> dict:
    """대회 공식 W = Σ_g Σ_t SMP_t · k_t · |예측(g,t) − 실적(g,t)| 를 검증 구간에서 계산.

    pred        : site_id, ts, kwh      (발전소별 예측)
    actual      : site_id, ts, energy   (발전소별 실적; 행이 없으면 결측)
    composition : index=site_id, 값=G1/G2
    smp         : ts, smp, k

    [결측 처리] 실적이 비어 있는 (발전소, 시각)은 예측도 함께 빼고 계산한다.
    즉 그 칸은 '오차 0'으로 본다. 검증 1년 중 253개소가 전부 기록된 시각은
    3,802h 뿐이라, 이렇게 하지 않으면 쓸 수 있는 시간이 절반 이하로 줄어든다.
    모든 방법을 같은 규칙으로 채점하므로 '방법끼리 비교'는 공정하다.
    (참고용으로 '전 발전소가 기록된 시각만' 쓴 W 도 같이 계산한다.)
    """
    d = pred.merge(actual[["site_id", "ts", "energy"]], on=["site_id", "ts"], how="inner")
    d["group"] = d.site_id.map(composition)
    d["err"] = d.kwh - d.energy

    n_sites = composition.value_counts()
    g = d.groupby(["group", "ts"]).agg(err=("err", "sum"), n=("site_id", "size"),
                                       actual=("energy", "sum")).reset_index()
    g = g.merge(smp[["ts", "smp", "k"]], on="ts", how="inner")
    g["w_err"] = g.smp * g.k * g.err.abs()
    g["complete"] = g.n == g.group.map(n_sites)
    # 두 집합 모두 소속 발전소가 전부 기록된 시각
    both = g.groupby("ts").complete.transform("all") & (g.groupby("ts").group.transform("nunique") == 2)

    by_group = g.groupby("group").w_err.sum()
    full = g[both]
    revenue = float((g.smp * g.actual).sum())
    return {
        "W": float(g.w_err.sum()),                        # 주 지표 (원)
        "revenue": revenue,                               # 매전수익 Σ SMP·실적 (예측과 무관)
        "S": revenue - 0.10 * float(g.w_err.sum()),       # 정산금 = 매전수익 − 0.1·W
        "W_G1": float(by_group.get("G1", 0.0)),
        "W_G2": float(by_group.get("G2", 0.0)),
        "abs_err_kwh": float(g.err.abs().sum()),          # 가격 가중 없는 오차
        "actual_kwh": float(g.actual.sum()),
        "err_ratio_%": float(100 * g.err.abs().sum() / g.actual.sum()),
        "W_complete_hours_only": float(full.w_err.sum()),
        "complete_hours": int(full.ts.nunique()),
        # 오차 상쇄율: 집합 오차 ÷ 발전소별 오차 합. 낮을수록 묶어서 이득.
        "cancel_ratio": float(g.err.abs().sum() / d.err.abs().sum()),
    }


def reference_composition(sites: pd.DataFrame) -> pd.Series:
    """sites.csv 의 참조 배정(A/B)을 G1/G2 로 바꾼 것. 기준선이 쓰는 구성."""
    return sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"})
