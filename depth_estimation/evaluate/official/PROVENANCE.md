# Official metric code — COPIED VERBATIM (not reimplemented)

These files are unmodified copies of upstream official implementations, kept here so
our evaluation uses authoritative metric code rather than our own. Do not edit the
copied files; wrap/call them instead.

| file | source (fetched 2026-06-12) | license | provides |
|---|---|---|---|
| `marigold_metric.py` | https://raw.githubusercontent.com/prs-eth/Marigold/main/src/util/metric.py | Apache-2.0 (ETH Zürich) | `abs_relative_difference`, `squared_relative_difference`, `rmse_linear`, `rmse_log`, `delta1_acc`/`delta2_acc`/`delta3_acc`, `silog_rmse`, plus surface-normal angular metrics (`mean_angular_error`, `median_angular_error`, `sub11_25_error`, …) |
| `marigold_alignment.py` | https://raw.githubusercontent.com/prs-eth/Marigold/main/src/util/alignment.py | Apache-2.0 (ETH Zürich) | `align_depth_least_square` (least-squares scale+shift), `depth2disparity`, `disparity2depth` |
| `midas_loss.py` | https://gist.githubusercontent.com/dvdhfnr/732c26b61a0e63a0abc8a5d769dbebd0/raw | MIT (Intel ISL / MiDaS) | `compute_scale_and_shift` — the closed-form least-squares scale+shift we validated reproduces DA's published KITTI/NYU numbers |

## Validated protocol (what to call)

Qwen luminance and DA-relative both output **disparity-like** maps, so align in
**disparity space** (the MiDaS / Depth-Anything standard):

1. `gt_disp = depth2disparity(gt)`                          # official helper
2. `scale, shift = compute_scale_and_shift(pred, gt_disp, mask)`   # MiDaS closed form
   (equivalently `align_depth_least_square(gt_disp, pred, mask)` — same least squares)
3. `pred_depth = disparity2depth(scale*pred + shift)`
4. metrics via `delta1_acc`, `abs_relative_difference`, `rmse_linear` (Marigold)

Validation (2026-06-12, n=10, same ruler for both models):
- KITTI: DA AbsRel 0.071 (paper ≈0.076) ✓ ; Qwen δ1 0.994 / AbsRel 0.035
- NYU:   DA AbsRel 0.046 / δ1 0.982 (paper 0.043 / 0.98) ✓ ; Qwen δ1 0.944 / AbsRel 0.085

DA reproduces its paper under this exact protocol → the ruler is correct.
