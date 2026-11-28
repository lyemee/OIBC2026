"""5단계-3: 발표 부록용 데이터 통계 → outputs/step5_data_stats.json"""
import json
import numpy as np
import pandas as pd
from common import DATA, OUT, VAL_FROM, VAL_TO, load_sites, load_generation, load_train_smp

s = load_sites()
gen = load_generation()
smp = load_train_smp()
tsmp = pd.read_csv(f"{DATA}/smp.csv")
st = {}

st["sites"] = {
    "n": len(s), "cap_total": round(s.capacity_kw.sum(), 1),
    "cap_min": s.capacity_kw.min(), "cap_q25": s.capacity_kw.quantile(.25), "cap_median": s.capacity_kw.median(),
    "cap_mean": round(s.capacity_kw.mean(), 1), "cap_q75": s.capacity_kw.quantile(.75), "cap_max": s.capacity_kw.max(),
    "n_le_100kw": int((s.capacity_kw <= 100).sum()), "n_gt_900kw": int((s.capacity_kw > 900).sum()),
    "cap_share_gt_900kw_%": round(100 * s.capacity_kw[s.capacity_kw > 900].sum() / s.capacity_kw.sum(), 1),
    "wa_stations": s.wa_station.nunique(), "wb_stations": s.wb_station.nunique(),
    "wa_dist_median_km": s.wa_dist.median() / 1000, "wb_dist_median_km": s.wb_dist.median() / 1000,
    "wa_dist_max_km": s.wa_dist.max() / 1000, "wb_dist_max_km": s.wb_dist.max() / 1000,
    "max_sites_per_wa_station": int(s.wa_station.value_counts().max()),
    "max_sites_per_wb_station": int(s.wb_station.value_counts().max()),
    "ref_group_A": {"n": int((s.current_group == "A").sum()), "cap": round(s.capacity_kw[s.current_group == "A"].sum(), 1)},
    "ref_group_B": {"n": int((s.current_group == "B").sum()), "cap": round(s.capacity_kw[s.current_group == "B"].sum(), 1)},
}

first = gen.groupby("site_id").ts.min()
st["generation"] = {
    "rows": len(gen), "from": str(gen.ts.min()), "to": str(gen.ts.max()),
    "sites_first_seen_by_year": first.dt.year.value_counts().sort_index().to_dict(),
    "rows_per_site_min": int(gen.groupby("site_id").size().min()),
    "rows_per_site_median": int(gen.groupby("site_id").size().median()),
    "total_GWh": round(gen.energy.sum() / 1e6, 1),
}
val = gen[(gen.ts >= VAL_FROM) & (gen.ts <= VAL_TO)]
n = val.groupby("ts").site_id.nunique()
st["validation_year"] = {
    "rows": len(val), "hours": 8760, "hours_all_253": int((n == 253).sum()),
    "hours_ge_250": int((n >= 250).sum()), "actual_GWh_observed": round(val.energy.sum() / 1e6, 1),
}
m = gen.assign(m=gen.ts.dt.strftime("%Y-%m")).groupby("m").site_id.nunique()
st["sites_reporting_by_month"] = {k: int(v) for k, v in m.items() if k.endswith(("-01", "-07"))}

cf = gen.merge(s[["site_id", "capacity_kw"]]).assign(cf=lambda d: d.energy / d.capacity_kw)
noon = cf[cf.ts.dt.hour == 13]
st["capacity_factor"] = {"annual_mean_%": round(100 * cf.cf.mean(), 1),
                         "13h_mean_%": round(100 * noon.cf.mean(), 1),
                         "13h_p90_%": round(100 * noon.cf.quantile(.9), 1)}

st["smp_train"] = {"rows": len(smp), "mean": round(smp.smp.mean(), 1), "median": round(smp.smp.median(), 1),
                   "min": smp.smp.min(), "max": smp.smp.max(), "zero_hours": int((smp.smp == 0).sum()),
                   "k3_hour_share_%": round(100 * (smp.k == 3).mean(), 1)}
st["smp_test"] = {"rows": len(tsmp), "mean": round(tsmp.smp.mean(), 1), "median": round(tsmp.smp.median(), 1),
                  "min": tsmp.smp.min(), "max": tsmp.smp.max(), "zero_hours": int((tsmp.smp == 0).sum())}

rows = {}
for split, names in (("train", ["forecast_wa", "forecast_wb", "observed_wa", "observed_wb"]), ("test", ["forecast_wa", "forecast_wb"])):
    for nm in names:
        rows[f"{split}/{nm}"] = int(pd.read_parquet(f"{DATA}/{split}/{nm}.parquet", columns=["ts"]).shape[0])
st["file_rows"] = rows

json.dump(st, open(f"{OUT}/step5_data_stats.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(st, ensure_ascii=False, indent=1, default=float))
