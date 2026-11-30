"""Writes test_curves_public.csv: per test field (anonymised code), recorded angle and Brenner score divided by the field maximum (P).
Needs the private key map and the simulation data (not public); the output contains no image path or identifier."""
import sys, pandas as pd
from pathlib import Path
EXP = Path(__file__).resolve().parent.parent; P3 = EXP / "03_pipeline_validation"; sys.path.insert(0, str(P3)); sys.path.insert(0, str(EXP / "01_data_preparation"))
from select_on_val import load_curves
km = pd.read_csv(Path(__file__).parent / "field_key_map_PRIVATE.csv"); km = km[km.split == "test"]
code = {(r.dataset, str(r.fov_id)): r.field_code for r in km.itertuples()}
rows = []
for c in load_curves(P3 / "output/simulation_fov_data.csv"):
    k = (c.dataset, str(c.fov_id))
    if k not in code: continue
    P = c.brenner / c.brenner.max()
    for a, b, p in zip(c.positions, c.brenner, P): rows.append(dict(field_code=code[k], angle_deg=round(float(a), 3), brenner=float(b), P=round(float(p), 6)))
pd.DataFrame(rows).sort_values(["field_code", "angle_deg"]).to_csv(Path(__file__).parent / "test_curves_public.csv", index=False)
print(len(rows), "rows,", len({r['field_code'] for r in rows}), "fields")
