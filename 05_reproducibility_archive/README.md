# Reproducibility archive (GSS-CNN autofocus, IJIES revision)

Revision: the commit cited in the Data and Code Availability statement of the manuscript (repository https://github.com/IrfanTam/gss-cnn-autofocus).

## Files
- `splits_public.csv`: anonymised field code, capture session, slide group ("not recorded"), split (train 299, val 63, test 71, excluded 10), and `bootstrap_order` (test fields only; the order used by the bootstrap).
- `field_key_map_PRIVATE.csv`: link from field code to the original dataset/field id. Not for public release.
- `classifier_selection.csv`: validation-selected confidence threshold, checkpoint file and test result for each of the 15 classifiers.
- `per_run_test.csv`: one row per (strategy, test field): requested angles, sampled (recorded) angles, stop reason, final requested/sampled angle, charged steps, distinct recorded frames, final error, success at 1.0 degree, estimated time.
- `baselines_per_field.csv`: per-field outcomes of full sweep, hill climbing, adaptive hill climbing, coarse-to-fine and GSS-only (tolerance 1.0 degree).
- `test_curves_public.csv`: for each of the 71 test fields (anonymised code), the recorded angles with the Brenner score and P = score / field maximum. Contains no image path or identifier. Written by `make_curves_public.py`.
- `regenerate_tables_from_archive.py`: regenerates Table 5, Table 6, Table 8, the error ranges of Section 4.3, the data of Fig. 10 and the step accounting of Section 3.4 from the CSV files of this folder alone. Output: `regenerated/`; a copy of the output used for the manuscript is in `../results/regenerated_from_archive/`.
- `make_archive.py`: regenerates the tables above and checks that the per-run log reproduces the official replay (1,065 classifier runs).

## Reproduction without the trained weights
Run `python regenerate_tables_from_archive.py` in this folder (needs only Python 3, numpy and pandas). Input: `per_run_test.csv`, `baselines_per_field.csv`, `test_curves_public.csv`. It reproduces the step counts, success counts, McNemar p-values, stop-reason shares, error ranges, final-frame labels and step accounting reported in Sections 3.4 and 4.3 to 4.5 of the manuscript. The bootstrap intervals of the step saving (Table 6) are reproduced exactly: percentile bootstrap over the 71 test fields, 10,000 resamples, `numpy.random.default_rng(0)` created anew for each classifier, fields taken in the column `bootstrap_order` of `splits_public.csv` (the original sort order of the fields), bounds stored with 3 decimals and printed with 2.
Not reproducible from this archive, because they need the images, the trained weights or the prediction caches: Tables 1 to 3 (labels, classification metrics, latency), Fig. 6 and 7, Table 4 (needs only the scan ranges, not archived), the threshold sweeps of Section 4.7 and the Spearman analysis of Table 10 (needs the per-class test metrics). The trained weights are not released.

## Regeneration order (full pipeline, needs the images and the weights)
`01_data_preparation/data_preparation.py` -> `02_backbone_training/` (seed and hyper-parameters in the paper, Table of settings) -> `03_pipeline_validation/cnn_inference_cache*.py`, `prepare_*simulation_data.py` -> `select_on_val.py` -> `rerun_unitfix.py` -> `report_train_replay.py` -> `retained_sharpness.py` -> `04_supporting_analysis/*` -> `05_reproducibility_archive/make_archive.py`.

## Conventions
- A step is a distinct commanded position with an image capture. The returned midpoint of an interval-terminated GSS search counts as one further step (`STEP_CONVENTION_R1-1.md`). Requests are mapped to the nearest recorded angle (`nearest_index`); requests are charged even if they map to an already used recorded angle.
- A final repositioning move (no image) is needed whenever the returned frame is not the last captured frame: full sweep, hill climbing, adaptive hill climbing and coarse-to-fine (all runs), and classifier stops at c after d was captured (32 of 1,065 runs). It is never charged. `../04_supporting_analysis/accounting_by_strategy.py` computes requests, distinct recorded frames and the share of runs with a final move per strategy.
- Success: |returned angle - Brenner maximum| <= 1.0 degree (0.5 and 2.0 reported as sensitivity). Servo counts to degrees: 300/1023 (session 93FOV only).

## Timing assumptions
- Estimated time = steps x 0.65 s. 0.65 s is the step interval programmed in the dataset acquisition software: one step covers the position command, the 400 ms settling wait, the image capture and the saving of the frame. The estimate excludes classifier inference (measured separately), the final repositioning move, stage movement between fields and any other controller overhead.
- Median interval between consecutive saved images for 0.5 degree moves: 0.66 s (two sessions), 1.13 s (one session). These time stamps are file-save times, so the interval covers one complete step (command, settling, capture, saving).
- Measured GPU forward-pass latency (batch 1): FocusNet-Nano 0.79 ms, ViT-Tiny 3.51 ms, DenseNet-121 14.54 ms. End-to-end controller time on the instrument was not measured.

## Not included
Slide or specimen identifiers (not recorded), the raw images (see the dataset link in the paper), and live-instrument measurements.
