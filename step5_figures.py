"""5단계-2: 발표용 그림 (figures/*.png).

    fig1_stages.png        단계별 W (기준선 → 최종)
    fig2_composition.png   팀 나누기 방법 비교 (무작위 200개 분포 위에 표시)
    fig3_aggregation.png   발전소를 많이 묶을수록 오차율이 줄어드는 모습
    fig4_example_days.png  잘 맞힌 날 / 어려웠던 날의 팀 예측과 실제

모든 수치는 모의고사(2024-06 ~ 2025-05) 기준이다.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT, PROJECT, VAL_FROM, VAL_TO, load_sites, load_generation, load_train_smp
import step4_composition as S4

FIG = os.path.join(PROJECT, "figures")
os.makedirs(FIG, exist_ok=True)

# 색: 참조 팔레트(dataviz) 1~4번 슬롯을 고정 순서로, 보조는 회색
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, MUTE = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 11,
    "axes.edgecolor": MUTE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "text.color": INK,
})
EOK = 1e8


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("저장:", name)


# ── 그림 1: 단계별 W ─────────────────────────────────────────────────────
def fig_stages():
    base = 2245676836.55
    steps = [("기준선 (대회 제공)", base),
             ("예측 개선 1라운드\n두 예보·L1·벌금 가중치", 2116357443.0),
             ("예측 개선 2라운드\n+ 앞뒤 시간 예보", 2011940938.7),
             ("예측 개선 3라운드\n+ 시간 창·발전소 성능 점수", 1938188676.9),
             ("+ 팀 나누기 최적화\n(최종)", pd.read_csv(f"{OUT}/step4c_results.csv", index_col=0).loc["5. 탐욕 + 담금질", "W_검증"])]
    labels = [s[0] for s in steps][::-1]
    vals = np.array([s[1] for s in steps][::-1]) / EOK
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    colors = [BLUE] + [MUTE] * (len(vals) - 2) + [INK2]
    ax.barh(labels, vals, color=colors, height=0.55)
    for i, v in enumerate(vals):
        cut = 100 * (1 - v * EOK / base)
        txt = f"{v:.2f}억" + (f"  ({cut:.1f}% 감소)" if cut > 0.05 else "")
        ax.text(v + 0.2, i, txt, va="center", fontsize=11, color=INK)
    ax.set_xlim(0, 27)
    ax.set_xlabel("페널티 W (억 원, 모의고사 1년)")
    ax.grid(axis="y", visible=False)
    ax.set_title("단계별 페널티 W: 기준선 대비 15.3% 감소", loc="left", fontsize=14, fontweight="bold")
    save(fig, "fig1_stages.png")


# ── 그림 2: 팀 나누기 비교 ───────────────────────────────────────────────
def fig_composition():
    S4.PRED_FILE = "step2c_val_pred_sites.parquet"
    sites, E, w, ts = S4.error_matrix()
    cap = sites.capacity_kw.to_numpy()
    hi = cap.sum() - S4.LO
    rnd = np.array([S4.cost(S4.random_split(cap, hi), E, w) for _ in range(200)]) / EOK
    lower = float(w @ np.abs(E.sum(1))) / EOK
    r = pd.read_csv(f"{OUT}/step4c_results.csv", index_col=0)["W_검증"] / EOK
    marks = [("참조 배정 (대회 제공)", r["1. 참조 배정"], ORANGE),
             ("논문 방법 (탐욕 배정)", r["4. 탐욕 배정 (논문)"], YELLOW),
             ("제안서 방법 (스펙트럴)", r["3. 스펙트럴 (제안서)"], AQUA),
             ("탐욕 + 담금질 (최종)", r["5. 탐욕 + 담금질"], BLUE)]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.hist(rnd, bins=24, color=GRID, edgecolor="white", linewidth=1.5, label="무작위 배정 200개")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.55)
    ax.axvline(lower, color=INK2, linestyle=(0, (4, 3)), linewidth=1.5)
    ax.text(lower, top * 1.48, f"  이론상 최저\n  {lower:.2f}억", ha="left", va="top", fontsize=10, color=INK2)
    # (높이, 가로 정렬): 서로 가까운 선의 라벨이 겹치지 않게 위아래·좌우로 비켜 놓는다
    place = [(1.30, "right"), (1.05, "left"), (1.05, "center"), (1.30, "center")]
    for (name, val, col), (h, ha) in zip(marks, place):
        ax.axvline(val, color=col, linewidth=2.2)
        ax.text(val, top * h, f"{name}\n{val:.2f}억", ha=ha, va="top", fontsize=9.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1))
    ax.set_xlabel("페널티 W (억 원, 팀을 고를 때 안 본 달로 채점)")
    ax.set_ylabel("무작위 배정 개수")
    ax.legend(loc="center left", bbox_to_anchor=(0.06, 0.45), frameon=False, fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.set_title("팀 나누기: 최종 방법은 무작위 200개를 모두 이김", loc="left", fontsize=14, fontweight="bold")
    save(fig, "fig2_composition.png")


# ── 그림 3: 묶음 효과 ────────────────────────────────────────────────────
def fig_aggregation():
    sites = load_sites()
    pred = pd.read_parquet(f"{OUT}/step2c_val_pred_sites.parquet")
    gen = load_generation()
    act = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)][["site_id", "ts", "energy"]]
    d = pred.merge(act, on=["site_id", "ts"], how="inner")        # 실적이 있는 칸만
    d["err"] = d.kwh - d.energy
    E = d.pivot(index="ts", columns="site_id", values="err").reindex(columns=sites.site_id).fillna(0).to_numpy()
    A = d.pivot(index="ts", columns="site_id", values="energy").reindex(columns=sites.site_id).fillna(0).to_numpy()
    rng = np.random.default_rng(0)
    sizes = [1, 2, 5, 10, 20, 50, 100, 253]
    med, lo, hi_ = [], [], []
    for n in sizes:
        vals = []
        for _ in range(1 if n == 253 else 60):
            idx = rng.choice(253, n, replace=False)
            vals.append(100 * np.abs(E[:, idx].sum(1)).sum() / A[:, idx].sum())
        med.append(np.median(vals)); lo.append(np.percentile(vals, 25)); hi_.append(np.percentile(vals, 75))
    pd.DataFrame({"발전소_수": sizes, "오차율_중앙값_%": med, "하위25%": lo, "상위25%": hi_}).to_csv(
        f"{OUT}/step5_aggregation.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.fill_between(sizes, lo, hi_, color=BLUE, alpha=0.15, linewidth=0, label="무작위로 고른 묶음의 가운데 50%")
    ax.plot(sizes, med, color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label="오차율 (중앙값)")
    ax.set_xscale("log")
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.minorticks_off()
    for i in (0, 4, 7):
        ax.annotate(f"{med[i]:.1f}%", (sizes[i], med[i]), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=11, color=INK)
    ax.set_ylim(0, max(hi_) * 1.2)
    ax.set_xlabel("한 팀으로 묶은 발전소 수")
    ax.set_ylabel("오차율 (%) = Σ|팀 오차| ÷ Σ실제 발전량")
    ax.legend(frameon=False, fontsize=10)
    ax.set_title("많이 묶을수록 오차가 서로 상쇄된다", loc="left", fontsize=14, fontweight="bold")
    save(fig, "fig3_aggregation.png")


# ── 그림 4: 예측 예시 ────────────────────────────────────────────────────
def fig_days():
    sites = load_sites()
    comp = pd.read_csv(f"{OUT}/step4c_composition.csv").set_index("site_id").group
    pred = pd.read_parquet(f"{OUT}/step2c_val_pred_sites.parquet")
    gen = load_generation()
    act = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)][["site_id", "ts", "energy"]]
    d = pred.merge(act, on=["site_id", "ts"], how="inner")
    d = d[d.site_id.map(comp) == "G1"]
    g = d.groupby("ts").agg(P=("kwh", "sum"), A=("energy", "sum"), n=("site_id", "size")).reset_index()
    n_g1 = int((comp == "G1").sum())
    g["day"] = (g.ts - pd.Timedelta(hours=1)).dt.floor("D")
    full = g.groupby("day").n.transform("min") == n_g1                # G1 전원 출석한 날만
    g = g[full]
    day = g.groupby("day").agg(A=("A", "sum"), err=("P", lambda s: 0))
    day["err"] = g.assign(e=(g.P - g.A).abs()).groupby("day").e.sum()
    day = day[day.A > day.A.quantile(0.3)]
    day["ratio"] = day.err / day.A
    good, hard = day.ratio.idxmin(), day.ratio.idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, dd, title in ((axes[0], good, "잘 맞힌 날"), (axes[1], hard, "어려웠던 날")):
        x = g[g.day == dd]
        h = x.ts.dt.hour.replace(0, 24)
        ax.plot(h, x.A / 1000, color=INK2, linewidth=2, marker="o", markersize=5, label="실제")
        ax.plot(h, x.P / 1000, color=BLUE, linewidth=2, linestyle=(0, (5, 2)), label="예측 (전날 17시)")
        ax.set_xlim(5, 21)
        ax.set_xticks(range(6, 21, 2))
        ax.set_xlabel("시각")
        r = day.loc[dd, "ratio"] * 100
        ax.set_title(f"{title}: {dd:%Y-%m-%d} (오차율 {r:.1f}%)", loc="left", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("G1 팀 발전량 (MWh)")
    axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    save(fig, "fig4_example_days.png")


if __name__ == "__main__":
    fig_stages()
    fig_composition()
    fig_aggregation()
    fig_days()
