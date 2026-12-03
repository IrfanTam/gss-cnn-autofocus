"""Regenerates, from the archived CSV files only (no images, no trained weights), the result tables of the manuscript:
Table 5 (strategies), Table 6 (classifier pipelines), Table 8 (final-frame focus labels by stop criterion), the error ranges of
Section 4.3 and the data of Fig. 10, and the step accounting of Section 3.4.
Usage: python regenerate_tables_from_archive.py   (writes ./regenerated/*.csv and prints the key numbers)"""
import math, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).parent; OUT = H / "regenerated"; OUT.mkdir(exist_ok=True)
r = pd.read_csv(H / "per_run_test.csv"); b = pd.read_csv(H / "baselines_per_field.csv"); cv = pd.read_csv(H / "test_curves_public.csv"); sp = pd.read_csv(H / "splits_public.csv"); BO = dict(zip(sp.field_code, sp.bootstrap_order))  # bootstrap_order = original order of the test fields
def mcnemar(x, y):  # exact two-sided, x,y boolean success per field
    n10, n01 = int((x & ~y).sum()), int((~x & y).sum()); n = n10 + n01
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - s) / d, (c + s) / d
g = r[r.strategy == "gss_only"].set_index("field_code").sort_index()
rows = []
for name, lab in [("full_sweep", "Full sweep"), ("coarse_to_fine", "Coarse-to-fine"), ("hill_climbing", "Hill climbing"), ("hill_climb_adaptive", "Adaptive h.c.")]:
    x = b[b.strategy == name].set_index("field_code").sort_index()
    rows.append(dict(strategy=lab, success=int(x.success.sum()), steps=x.n_steps.mean(), sd=x.n_steps.std(), saved_pct=100 * (1 - x.n_steps.mean() / g.charged_steps.mean()), est_time_s=x.n_steps.mean() * 0.65, p_mcnemar=mcnemar(x.success.values, g.success_1deg.values)))
rows.append(dict(strategy="GSS only", success=int(g.success_1deg.sum()), steps=g.charged_steps.mean(), sd=g.charged_steps.std(), saved_pct=0.0, est_time_s=g.charged_steps.mean() * 0.65, p_mcnemar=np.nan))
t5 = pd.DataFrame(rows); t5.to_csv(OUT / "table5_baselines_and_gss_only.csv", index=False)
out6 = []; allerr = {}
for m, x in r[r.strategy != "gss_only"].groupby("strategy"):
    x = x.set_index("field_code"); x = x.loc[sorted(x.index, key=BO.get)]; stopped = x[x.stop_reason == "classifier"]
    d = g.loc[x.index].charged_steps.values - x.charged_steps.values; rng = np.random.default_rng(0); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)  # percentile bootstrap over fields: 10,000 resamples, numpy default_rng(0), one generator per classifier, fields in bootstrap_order
    lo, hi = wilson(int(x.success_1deg.sum()), len(x)); allerr[m] = x.final_error_deg.mean()
    out6.append(dict(classifier=m[4:], success=int(x.success_1deg.sum()), success_ci_low=100 * lo, success_ci_high=100 * hi, steps_mean=x.charged_steps.mean(), steps_sd=x.charged_steps.std(), median=x.charged_steps.median(), p90=np.percentile(x.charged_steps, 90), max=x.charged_steps.max(), classifier_stop_pct=100 * (x.stop_reason == "classifier").mean(), err_all_runs=x.final_error_deg.mean(), err_classifier_stopped=stopped.final_error_deg.mean(), saved_steps=d.mean(), saved_ci_low=np.percentile(bs, 2.5), saved_ci_high=np.percentile(bs, 97.5), p_mcnemar=mcnemar(x.success_1deg.values, g.loc[x.index].success_1deg.values)))
t6 = pd.DataFrame(out6).sort_values("steps_mean"); t6[["saved_ci_low", "saved_ci_high"]] = t6[["saved_ci_low", "saved_ci_high"]].round(3)  # the original pipeline stores the bounds with 3 decimals, and Table 6 prints them from there
t6["saved_95ci_text"] = [f"{m:.2f} ({lo:.2f}\u2013{hi:.2f})" for m, lo, hi in zip(t6.saved_steps, t6.saved_ci_low, t6.saved_ci_high)]; t6.to_csv(OUT / "table6_classifier_pipelines.csv", index=False)
c = r[r.strategy != "gss_only"].copy()
lut = {f: (d.angle_deg.values, d.P.values) for f, d in cv.groupby("field_code")}
c["P_final"] = [lut[f][1][np.argmin(np.abs(lut[f][0] - a))] for f, a in zip(c.field_code, c.final_sampled)]
c["label"] = np.where(c.P_final > 0.55, "Focused", np.where(c.P_final > 0.30, "Medium", "Blur"))
t8 = pd.crosstab(c.stop_reason, c.label, margins=True); t8.to_csv(OUT / "table8_final_frame_labels_by_stop.csv")
c["error_deg"] = c.final_error_deg; c[["strategy", "field_code", "stop_reason", "final_error_deg", "P_final", "label"]].to_csv(OUT / "fig10_and_table8_per_run.csv", index=False)
print(t5.round(2).to_string()); print(t6.round(2).to_string()); print(t8.to_string())
print("\nSection 4.3 error ranges (deg): all 71 runs per classifier %.2f-%.2f; classifier-stopped runs only %.2f-%.2f" % (min(allerr.values()), max(allerr.values()), t6.err_classifier_stopped.min(), t6.err_classifier_stopped.max()))
print("Fig. 10: %d classifier-assisted runs; mean error %.3f; within 0.5 deg %.1f%%; within 1.0 deg %.1f%%; mean P_final %.2f" % (len(c), c.final_error_deg.mean(), 100 * (c.final_error_deg <= 0.5).mean(), 100 * (c.final_error_deg <= 1.0).mean(), c.P_final.mean()))
print("Accounting (classifier-assisted): mean charged steps %.2f, mean distinct recorded frames %.2f" % (c.charged_steps.mean(), c.distinct_recorded_frames.mean()))
first = c.requested_angles.str.split(";").str[0].astype(float)
move = (c.charged_steps == 2) & np.isclose(c.final_requested, first)
print("Classifier stops that return c after d was captured (final repositioning move, not charged): %d of %d runs (%.1f%%)" % (move.sum(), len(c), 100 * move.mean()))
