"""Existing-plan diagnostics per dataset, next to the paper's published values (Tables 2 and 3).   python -m experiments.diagnose"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from pcrl.instance import Instance, PROCESSED
from pcrl.metrics import describe, existing_norms, existing_state
PAPER = {"hannover_1": (7.27, 32.38), "hannover_2": (15.94, 13.96), "dresden_1": (27.30, 42.52), "dresden_2": (7.75, 42.29)}
if __name__ == "__main__":
    rows = []
    from experiments.run import DATASETS
    for n in DATASETS + [d + "_lodes" for d in DATASETS if not d.startswith(("hann", "dres"))]:
        if not os.path.exists(os.path.join(PROCESSED, n, "nodes.csv")): continue
        i = Instance.load(n); r = describe(existing_state(i), existing_norms(i)); t, w = PAPER.get(n, ("", ""))
        rows.append(dict(dataset=n, nodes=i.n, existing=len(i.existing), chargers=r["chargers"], over_k=r["over_k"], saturated=r["saturated"], travel_max=round(r["travel_max"], 2), paper_travel=t,
                         wait_max=round(r["wait_max"], 1), paper_wait=w, uncovered=round(r["uncovered"], 1), benefit=round(r["raw_benefit"], 2), demand_mean=round(i.demand.mean(), 3), demand_p90=round(np.quantile(i.demand, .9), 2),
                         station_cost=round(1400 * i.estate.mean() + 3000), stations_per_budget=int(5e6 / (1400 * i.estate.mean() + 3000)), home=round(i.home.mean(), 2)))
    print(pd.DataFrame(rows).to_string(index=False))
