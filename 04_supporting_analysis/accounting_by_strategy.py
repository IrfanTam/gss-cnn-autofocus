"""Editor comment 1 (round 3): requests, distinct recorded frames and final repositioning under one convention.
Convention: a step is charged for every distinct commanded angle that is moved to and imaged; a repeat of an identical
commanded angle reuses the stored frame and is not charged. A final repositioning move (no image, not charged) is needed
whenever the returned frame is not the frame at which the stage stands after the last move."""
import sys, numpy as np, pandas as pd
from pathlib import Path
EXP = Path(__file__).resolve().parent.parent; P3 = EXP / "03_pipeline_validation"; sys.path.insert(0, str(P3))
from rerun_unitfix import load_curves
curves = load_curves()
rows = []
def add(name, charged, distinct, revisits, final_move): rows.append(dict(strategy=name, charged_steps=charged, distinct_recorded_frames=distinct, uncharged_revisit_moves=revisits, final_move=final_move))
for c in curves:
    n = len(c.positions); pk = int(np.argmax(c.brenner))
    add("full_sweep", n, n, 0, pk != n - 1)
    idx, steps = 0, 1; last = 0
    while True:
        nxt = idx + 1 if idx + 1 < n else None
        if nxt is not None and c.brenner[nxt] > c.brenner[idx]: idx = nxt; steps += 1; last = idx
        else:
            if nxt is not None: steps += 1; last = nxt
            break
    add("hill_climbing", steps, steps, 0, last != idx)
    idx, step, d = 0, 10, +1; best = c.brenner[0]; vis = {0}; steps = 1; rev = 0; last = 0
    while True:
        nxt = idx + d * step
        if nxt < 0 or nxt >= n:
            if step == 1: break
            step = max(1, step // 2); d = -d; continue
        last = nxt
        if nxt not in vis: vis.add(nxt); steps += 1
        else: rev += 1
        if c.brenner[nxt] > best: idx, best = nxt, c.brenner[nxt]
        else:
            if step == 1: break
            step = max(1, step // 2); d = -d
    add("hill_climb_adaptive", steps, steps, rev, last != idx)
    coarse = np.unique(np.linspace(0, n - 1, 10).round().astype(int)); bc = coarse[np.argmax(c.brenner[coarse])]
    k = int(np.where(coarse == bc)[0][0]); lo = coarse[max(0, k - 1)]; hi = coarse[min(len(coarse) - 1, k + 1)]
    fine = np.arange(lo, hi + 1); new = [i for i in fine if i not in set(coarse)]; ret = int(fine[np.argmax(c.brenner[fine])])
    last = new[-1] if new else int(coarse[-1])
    add("coarse_to_fine", len(coarse) + len(new), len(coarse) + len(new), 0, last != ret)
b = pd.DataFrame(rows)
r = pd.read_csv(EXP / "05_reproducibility_archive/per_run_test.csv")
r["first_req"] = r.requested_angles.str.split(";").str[0].astype(float)
r["move"] = (r.stop_reason == "classifier") & (r.charged_steps == 2) & (np.isclose(r.final_requested, r.first_req))
out = []
for s, g in b[~b.strategy.str.startswith("gss_")].groupby("strategy"):
    out.append(dict(strategy=s, mean_charged_steps=g.charged_steps.mean(), mean_distinct_frames=g.distinct_recorded_frames.mean(), mean_uncharged_revisit_moves=g.uncharged_revisit_moves.mean(), share_runs_final_move=g.final_move.mean()))
def agg(name, g): out.append(dict(strategy=name, mean_charged_steps=g.charged_steps.mean(), mean_distinct_frames=g.distinct_recorded_frames.mean(), mean_uncharged_revisit_moves=0.0, share_runs_final_move=g.move.mean()))
agg("gss_only", r[r.strategy == "gss_only"]); agg("gss_vit_tiny", r[r.strategy == "gss_vit_tiny"]); agg("gss_all_15_classifiers", r[~r.strategy.isin(["gss_only"])])
o = pd.DataFrame(out); o.to_csv(Path(__file__).parent / "output" / "accounting_by_strategy.csv", index=False); print(o.round(3).to_string())
print("classifier runs with final move:", int(r[r.strategy != "gss_only"].move.sum()), "of", len(r[r.strategy != "gss_only"]))
