# Ring-Road Lane & Vehicle-Edge Detector

A classical, explainable lane-marking detector for dashcam footage, built with Python and OpenCV (Google Colab).
Every stage is an inspectable function; no neural network is used, so the system can be audited line by line.

## Pipeline
`resize -> night check (gamma) -> grayscale -> CLAHE -> Gaussian blur -> auto-Canny (+ HLS white/yellow colour mask)
-> trapezoid ROI -> HoughLinesP -> slope-based left/right split -> weighted line fit -> outlier-gated EMA smoothing
-> lane-departure warning -> vehicle-edge candidates (inside the ego lane)`

## Improvements over the base pipeline
1. **CLAHE** contrast enhancement for faint paint.
2. **HLS colour mask** (adaptive white threshold + yellow) fused with Canny to reject shadow/crack edges.
3. **Auto-Canny** thresholds from the image median (no manual tuning).
4. **Night mode**: brightness check + gamma correction.
5. **Length-weighted fit** of x = m*y + b (no vertical-line singularity).
6. **Outlier-gated EMA + hold-last-lane** for stable lines through dashed-marking gaps.
7. **Lane-departure warning** from the lane-centre offset in metres (assumed lane width 3.5 m, threshold 0.5 m).
8. **Vehicle-edge candidates** inside the ego lane (centred in the lane, not wider than it, above the bonnet).
9. **Evaluation**: synthetic ground truth, ablation study, real-footage runs and a hand-labelled real error.

## Results on synthetic clips (ablation, known ground truth)

| variant | clip | both_found_raw_% | both_tracked_% | jitter_smooth_px | fps |
|---|---|---|---|---|---|
| 0 baseline (textbook) | day | 59.26 | 59.26 | 42.89 | 57.16 |
| 0 baseline (textbook) | night | 59.26 | 59.26 | 42.89 | 58.26 |
| 1 + CLAHE | day | 57.24 | 57.24 | 71.51 | 39.75 |
| 1 + CLAHE | night | 57.24 | 57.24 | 71.51 | 37.27 |
| 2 + colour mask | day | 78.0 | 78.0 | 44.32 | 34.96 |
| 2 + colour mask | night | 78.0 | 78.0 | 44.32 | 35.06 |
| 3 + night mode | day | 78.0 | 78.0 | 44.32 | 35.1 |
| 3 + night mode | night | 78.0 | 78.0 | 44.32 | 35.12 |
| 4 + smoothing (full) | day | 78.0 | 99.33 | 4.59 | 33.79 |
| 4 + smoothing (full) | night | 78.0 | 99.33 | 4.59 | 33.51 |


## Results on real footage (stability + accuracy)

| clip | condition | source | frames | both_tracked_% | jitter_smooth_px | warn_rate_% | fps |
|---|---|---|---|---|---|---|---|
| day_white_right | day | public sample clip (Udacity CarND) | 221 | 100.0 | 0.81 | 0.0 | 33.44 |
| day_yellow_left | day | public sample clip (Udacity CarND) | 300 | 100.0 | 0.88 | 0.0 | 33.07 |
| day_shadows_bridge | day | public sample clip (Udacity CarND) | 251 | 100.0 | 1.89 | 0.0 | 18.81 |
| night_simulated | night | SIMULATED from day_white_right (replace with a real night clip) | 221 | 100.0 | 0.85 | 0.0 | 35.86 |
> **Note:** the night clip in this run is **simulated** from a real day clip; replace it with real night footage for a final report.



## Hand-labelled real lane-position error

_Hand labels were not available when this README was generated: run section 8 of the notebook and regenerate._

## Limitations
Straight-line lane model, per-camera ROI, glare/worn paint, uncalibrated pixel-to-metre conversion, edge-based vehicle candidates,
small hand-labelled sample (spot check, about +-2-4 px labelling noise). See the notebook, section 9.
