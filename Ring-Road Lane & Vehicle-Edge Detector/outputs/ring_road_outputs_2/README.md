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
10. **Configurable render styles** (`filled`, `lines`, `minimal`, `debug`) with smooth, anti-aliased drawing and a risk colour that eases from green to red.

## Results on synthetic clips (ablation, known ground truth)

| variant | clip | both_found_raw_% | both_tracked_% | jitter_smooth_px | fps | mae_px |
|---|---|---|---|---|---|---|
| 0 baseline (textbook) | day | 76.0 | 76.0 | 3.33 | 75.09 | 1.86 |
| 0 baseline (textbook) | night | 76.67 | 76.67 | 3.87 | 49.15 | 2.03 |
| 1 + CLAHE | day | 77.33 | 77.33 | 3.55 | 40.67 | 1.94 |
| 1 + CLAHE | night | 94.0 | 94.0 | 22.08 | 40.71 | 14.67 |
| 2 + colour mask | day | 76.0 | 76.0 | 3.49 | 41.99 | 1.91 |
| 2 + colour mask | night | 76.67 | 76.67 | 3.65 | 26.34 | 1.93 |
| 3 + night mode | day | 76.0 | 76.0 | 3.49 | 41.91 | 1.91 |
| 3 + night mode | night | 76.0 | 76.0 | 3.37 | 34.63 | 1.83 |
| 4 + smoothing (full) | day | 76.0 | 100.0 | 2.6 | 27.49 | 9.49 |
| 4 + smoothing (full) | night | 76.0 | 100.0 | 2.6 | 32.5 | 9.53 |


## Results on real footage (stability + accuracy)

| clip | condition | source | frames | both_tracked_% | jitter_smooth_px | warn_rate_% | fps |
|---|---|---|---|---|---|---|---|
| day_white_right | day | public sample clip (Udacity CarND) | 221 | 100.0 | 0.81 | 0.0 | 27.38 |
| day_yellow_left | day | public sample clip (Udacity CarND) | 300 | 100.0 | 0.88 | 0.0 | 27.62 |
| day_shadows_bridge | day | public sample clip (Udacity CarND) | 251 | 100.0 | 1.89 | 0.0 | 17.83 |
| night_simulated | night | SIMULATED from day_white_right (replace with a real night clip) | 221 | 100.0 | 0.85 | 0.0 | 26.25 |
> **Note:** the night clip in this run is **simulated** from a real day clip; replace it with real night footage for a final report.



## Hand-labelled real lane-position error

_Hand labels were not available when this README was generated: run section 8 of the notebook and regenerate._

## Limitations
Straight-line lane model, per-camera ROI, glare/worn paint, uncalibrated pixel-to-metre conversion, edge-based vehicle candidates,
small hand-labelled sample (spot check, about +-2-4 px labelling noise). See the notebook, section 9.
