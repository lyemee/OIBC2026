"""4단계: 팀 나누기(구성) 최적화.

예측은 2단계 D 로 고정하고, 253개 발전소를 G1/G2 로 나누는 방법만 바꿔 W 를 비교한다.

[핵심 식]
발전소 i 의 시각 t 오차 e_it = 예측 − 실적 (실적이 없으면 0 → common.penalty 와 같은 규칙)
    W(구성) = Σ_t w_t · ( |Σ_{i∈G1} e_it| + |Σ_{i∈G2} e_it| ),   w_t = SMP_t · k_t
제약: 각 팀 설비용량 ≥ 20,000 kW  (→ 한 팀은 20,000 ~ 22,655.4 kW)

[엿보기 방지: 홀짝 달 교차 검증]
검증 1년(2024-06 ~ 2025-05)을 홀수 달 / 짝수 달로 나눈다.
    폴드 1: 홀수 달 오차로 팀을 정하고 → 짝수 달로 채점
    폴드 2: 짝수 달 오차로 팀을 정하고 → 홀수 달로 채점
두 채점 결과를 더하면 '팀을 정할 때 안 본 1년 전체'의 W 가 된다.

[비교하는 방법]
    1. 참조 배정        : sites.csv 의 current_group
    2. 무작위 배정       : 제약을 지키는 무작위 분할 200개 (운으로 나누면 이 정도)
    3. 스펙트럴 (제안서)  : 오차 공분산 행렬의 가장 작은 고유벡터 부호로 분할 (Max-Cut 근사)
    4. 탐욕 배정 (논문)   : 강은경 외(2023)처럼 오차가 큰 발전소부터 하나씩,
                           W 가 가장 덜 늘어나는 팀에 넣는다
    5. 담금질 탐색       : 4의 결과에서 출발해 발전소 옮기기/맞바꾸기를 반복 (Simulated Annealing)

    python step4_composition.py
결과:
    outputs/step4_results.csv        방법별 점수
    outputs/step4_composition.csv    최종 구성 (검증 1년 전체로 다시 고른 것; 제출용)
"""
import numpy as np
import pandas as pd

from common import OUT, VAL_FROM, VAL_TO, log, load_sites, load_generation, load_train_smp, reference_composition

LO = 20000.0
RNG = np.random.default_rng(0)


# ── 데이터 → 오차 행렬 ──────────────────────────────────────────────────
PRED_FILE = "step2_val_pred_sites.parquet"   # --pred 로 바꿀 수 있다
TAG = "step4"                                 # --tag 로 바꿀 수 있다 (결과 파일 이름 앞부분)


def error_matrix():
    sites = load_sites()
    pred = pd.read_parquet(f"{OUT}/{PRED_FILE}")
    gen = load_generation()
    act = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)][["site_id", "ts", "energy"]]
    d = pred.merge(act, on=["site_id", "ts"], how="left")
    d["err"] = (d.kwh - d.energy).fillna(0.0)                 # 실적 없음 → 오차 0
    E = d.pivot(index="ts", columns="site_id", values="err")[sites.site_id]
    smp = load_train_smp().set_index("ts")
    w = (smp.smp * smp.k).reindex(E.index).fillna(0.0)
    keep = (w > 0) & (E.abs().sum(axis=1) > 0)                # 벌금이 생길 수 있는 시각만
    E, w = E[keep], w[keep]
    return sites, E.to_numpy(), w.to_numpy(), E.index


def cost(x, E, w):
    """x: 길이 N 의 bool (True = G1)."""
    s1 = E @ x
    return float(w @ (np.abs(s1) + np.abs(E.sum(1) - s1)))


def feasible(x, cap, hi):
    c = cap @ x
    return LO <= c <= hi


# ── 방법들 ──────────────────────────────────────────────────────────────
def random_split(cap, hi):
    while True:
        x = RNG.random(len(cap)) < 0.5
        if feasible(x, cap, hi):
            return x


def spectral(E, w, cap, hi):
    """오차가 같이 움직이는(공분산이 큰) 발전소끼리 다른 팀으로 → 두 팀 오차가 닮아진다."""
    Ew = E * np.sqrt(w)[:, None]
    C = Ew.T @ Ew
    vals, vecs = np.linalg.eigh(C)
    v = vecs[:, 0]                                            # 가장 작은 고유값의 벡터
    x = v > 0
    order = np.argsort(np.abs(v))                             # 확신이 약한 발전소부터 옮겨 용량을 맞춘다
    for i in order:
        c = cap @ x
        if LO <= c <= hi:
            break
        if c > hi and x[i]:
            x[i] = False
        elif c < LO and not x[i]:
            x[i] = True
    return x


def greedy(E, w, cap, hi):
    """강은경 외(2023)의 아이디어: 손해가 큰 발전소부터, 벌금이 가장 덜 늘어나는 팀에 배정."""
    order = np.argsort(-(w @ np.abs(E)))
    S = [np.zeros(E.shape[0]), np.zeros(E.shape[0])]
    c = [0.0, 0.0]
    x = np.zeros(E.shape[1], bool)
    for i in order:
        best_g, best_d = None, np.inf
        for g in (0, 1):
            if c[g] + cap[i] > hi:                             # 이 팀이 너무 커지면 상대 팀이 20MW 미만
                continue
            dlt = w @ (np.abs(S[g] + E[:, i]) - np.abs(S[g]))
            if dlt < best_d:
                best_g, best_d = g, dlt
        S[best_g] += E[:, i]
        c[best_g] += cap[i]
        x[i] = best_g == 0
    return x


def anneal(E, w, cap, hi, x0, iters=80000, seed=0):
    """담금질: 발전소 하나 옮기기 / 두 개 맞바꾸기를 무작위로 시도.
    좋아지면 받아들이고, 나빠져도 처음엔 가끔 받아들인다 (온도가 내려갈수록 덜 받아들임).
    그래야 '동네에서만 최고'인 답에 갇히지 않는다."""
    rng = np.random.default_rng(seed)
    ET = np.ascontiguousarray(E.T)
    tot = E.sum(1)
    x = x0.copy()
    s1 = E @ x
    c1 = cap @ x
    cur = float(w @ (np.abs(s1) + np.abs(tot - s1)))
    best, best_x = cur, x.copy()
    T0 = 0.003 * cur
    N = len(cap)
    for it in range(iters):
        T = T0 * (1 - it / iters) + 1e-9
        if rng.random() < 0.5:                                  # 옮기기
            i = rng.integers(N)
            sgn = -1.0 if x[i] else 1.0
            nc1 = c1 + sgn * cap[i]
            if not (LO <= nc1 <= hi):
                continue
            ns1 = s1 + sgn * ET[i]
            move = (i,)
        else:                                                    # 맞바꾸기 (G1의 i ↔ G2의 j)
            i, j = rng.integers(N), rng.integers(N)
            if x[i] == x[j]:
                continue
            if not x[i]:
                i, j = j, i
            nc1 = c1 - cap[i] + cap[j]
            if not (LO <= nc1 <= hi):
                continue
            ns1 = s1 - ET[i] + ET[j]
            move = (i, j)
        new = float(w @ (np.abs(ns1) + np.abs(tot - ns1)))
        if new < cur or rng.random() < np.exp(-(new - cur) / T):
            for m in move:
                x[m] = ~x[m]
            s1, c1, cur = ns1, nc1, new
            if cur < best:
                best, best_x = cur, x.copy()
    return best_x


def search(E, w, cap, hi, restarts=4):
    """탐욕 배정에서 출발한 담금질을 여러 번(씨앗을 바꿔) 하고 가장 좋은 것을 고른다."""
    x0 = greedy(E, w, cap, hi)
    cands = [anneal(E, w, cap, hi, x0, seed=s) for s in range(restarts)]
    return min(cands, key=lambda x: cost(x, E, w))


# ── 실행 ────────────────────────────────────────────────────────────────
def main() -> None:
    sites, E, w, ts = error_matrix()
    cap = sites.capacity_kw.to_numpy()
    hi = cap.sum() - LO
    ref = (reference_composition(sites) == "G1").to_numpy()
    log(f"오차 행렬 {E.shape} (시각 × 발전소), 참조 배정 전체 W = {cost(ref, E, w)/1e8:.3f}억")
    # 이론상 최저: |a|+|b| ≥ |a+b| 이므로 어떤 구성도 '253개를 한 팀으로 계산한 W'보다 작을 수 없다.
    lower = float(w @ np.abs(E.sum(1)))
    log(f"이론상 최저 W (두 팀이 늘 같은 방향으로 틀릴 때) = {lower/1e8:.3f}억, "
        f"발전소별 오차 단순 합 = {float((w @ np.abs(E)).sum())/1e8:.3f}억")

    odd = np.asarray(ts.month % 2 == 1)
    folds = [("홀수 달로 고르고 짝수 달로 채점", odd, ~odd), ("짝수 달로 고르고 홀수 달로 채점", ~odd, odd)]
    methods = {
        "1. 참조 배정": lambda E_, w_: ref,
        "3. 스펙트럴 (제안서)": lambda E_, w_: spectral(E_, w_, cap, hi),
        "4. 탐욕 배정 (논문)": lambda E_, w_: greedy(E_, w_, cap, hi),
        "5. 탐욕 + 담금질": lambda E_, w_: search(E_, w_, cap, hi),
    }

    rows = []
    for name, f in methods.items():
        test_W, train_W = 0.0, 0.0
        for fold, sel, ev in folds:
            x = f(E[sel], w[sel])
            assert feasible(x, cap, hi)
            train_W += cost(x, E[sel], w[sel])
            test_W += cost(x, E[ev], w[ev])
        rows.append({"방법": name, "W_검증": test_W, "W_고를때본달": train_W})
        log(f"{name:18s} 검증 W = {test_W/1e8:.3f}억  (고를 때 본 달 기준 {train_W/1e8:.3f}억)")

    # 무작위: 정할 때 아무것도 안 보므로 1년 전체로 바로 채점
    rnd = np.array([cost(random_split(cap, hi), E, w) for _ in range(200)])
    rows.insert(1, {"방법": "2. 무작위 배정 (200개 평균)", "W_검증": rnd.mean(), "W_고를때본달": np.nan,
                    "무작위_최소": rnd.min(), "무작위_최대": rnd.max()})
    log(f"무작위 200개: 평균 {rnd.mean()/1e8:.3f}억 (최소 {rnd.min()/1e8:.3f}, 최대 {rnd.max()/1e8:.3f})")

    tab = pd.DataFrame(rows).set_index("방법")
    tab.loc[:, "예측파일"] = PRED_FILE
    tab["기준선_대비_감소율_%"] = 100 * (1 - tab.W_검증 / 2245676836.55)
    tab["참조배정_대비_감소율_%"] = 100 * (1 - tab.W_검증 / tab.loc["1. 참조 배정", "W_검증"])
    tab["무작위보다_좋은_비율_%"] = [100 * (rnd > v).mean() for v in tab.W_검증]
    ref_W = tab.loc["1. 참조 배정", "W_검증"]
    tab["줄일수있는몫_중_달성_%"] = 100 * (ref_W - tab.W_검증) / (ref_W - lower)
    tab.to_csv(f"{OUT}/{TAG}_results.csv")

    # ── 최종 구성: 1년 전체로 다시 고른다 (제출용) ──
    xf = search(E, w, cap, hi)
    comp = pd.DataFrame({"site_id": sites.site_id, "group": np.where(xf, "G1", "G2")})
    comp.to_csv(f"{OUT}/{TAG}_composition.csv", index=False)

    # ── 최종 구성 들여다보기 ──
    s = sites.assign(g=np.where(xf, "G1", "G2"), ref=np.where(ref, "G1", "G2"))
    big = s[s.capacity_kw > 900]
    same_station = s.groupby("wa_station").g.agg(lambda v: v.nunique() == 1 and len(v) > 1).sum()
    multi_station = (s.groupby("wa_station").size() > 1).sum()
    site_err = w @ np.abs(E)
    grp_err = cost(xf, E, w)
    info = {
        "G1 용량 kW": float(cap @ xf), "G2 용량 kW": float(cap @ ~xf),
        "G1 개수": int(xf.sum()), "G2 개수": int((~xf).sum()),
        "900kW 초과 발전소 G1/G2": f"{(big.g == 'G1').sum()}/{(big.g == 'G2').sum()}",
        "참조 배정과 팀이 바뀐 발전소 수": int((s.g != s.ref).sum()),
        "A 관측소 공유 그룹 중 한 팀에 몰린 비율": f"{same_station}/{multi_station}",
        "오차 상쇄율 (참조)": cost(ref, E, w) / site_err.sum(),
        "오차 상쇄율 (최종, 1년 전체로 고름)": grp_err / site_err.sum(),
        "최종 구성의 1년 W (고를 때 본 데이터라 낙관적)": grp_err,
    }
    pd.Series(info).to_csv(f"{OUT}/{TAG}_final_info.csv")

    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print("\n" + tab.to_string())
    print("\n[최종 구성]")
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=PRED_FILE, help="outputs/ 안의 발전소별 검증 예측 파일")
    ap.add_argument("--tag", default=TAG, help="결과 파일 이름 앞부분")
    a = ap.parse_args()
    PRED_FILE, TAG = a.pred, a.tag
    main()
