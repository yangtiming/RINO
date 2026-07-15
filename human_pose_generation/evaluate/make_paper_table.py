"""Assemble the paper LaTeX table row for each editor.

Reads existing eval outputs and prints:
  1. A plain summary
  2. The LaTeX rows to paste into the `Generative image editors` block
     of `tab:pose_generation`

Expected inputs (already produced by the eval stages):
  output/{label}_full_humanart/results_official_v2.json    ← AP/CAP/PCE/CLIP
  output/_stablepose_quality_table.json                    ← per-scenario FID/KID
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_HPG = _HERE.parent


def load_pose_clip(out_dir: Path) -> dict:
    """AP / CAP / PCE / CLIPSIM from eval_official.py results_official_v2.json."""
    for name in ("results_official_v2.json", "results_official.json"):
        p = out_dir / name
        if p.exists():
            d = json.loads(p.read_text())
            return {
                "AP":   d["DAP"],       # code's "DAP" = paper's AP (OKS-based)
                "CAP":  d["CAP"],
                "PCE":  d["PCE"],
                "CLIP": d["CLIPSIM"],
            }
    raise FileNotFoundError(f"no results_official*.json in {out_dir}")


def load_fid_kid(table_path: Path, label: str) -> dict:
    """FID / KID×100 (paper per-scenario aggregation)."""
    d = json.loads(table_path.read_text())
    if label not in d:
        raise KeyError(f"{label} not in {table_path}; have {list(d)}")
    return {"FID": d[label]["overall_FID"], "KID": d[label]["overall_KID"]}


def latex_row(name: str, r: dict) -> str:
    def cell(v):
        if v is None or (isinstance(v, float) and v != v):  # NaN
            return "--"
        return f"{v:.2f}"
    return (f"{name:22s} & {cell(r['AP']):>5s} & {cell(r['CAP']):>5s} & "
            f"{cell(r['PCE']):>4s} & {cell(r['FID']):>5s} & {cell(r['KID']):>4s} & "
            f"{cell(r['CLIP']):>5s} \\\\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(_HPG / "output"))
    ap.add_argument("--quality-table",
                    default=str(_HPG / "output/_stablepose_quality_table.json"))
    ap.add_argument("--labels", default="qwen,firered,longcat",
                    help="comma-separated label list; each maps to "
                         "output/<label>_full_humanart/")
    ap.add_argument("--display-names", default="",
                    help="comma-separated LaTeX display names, matching --labels; "
                         "empty = capitalise the label")
    args = ap.parse_args()

    labels = args.labels.split(",")
    display = (args.display_names.split(",") if args.display_names
               else [l.capitalize() for l in labels])
    assert len(labels) == len(display)

    quality = args.quality_table
    print(f"\n=== reading numbers ===")
    print(f"  pose/CLIP: output/<label>_full_humanart/results_official_v2.json")
    print(f"  FID/KID:   {quality}")

    rows = {}
    for lbl in labels:
        d = out_dir_for(args.out_root, lbl)
        rows[lbl] = {**load_pose_clip(d), **load_fid_kid(Path(quality), lbl)}

    # -- plain summary ---------------------------------------------------------
    print(f"\n=== Paper Table 1 numbers (our editor rows) ===")
    header = f"{'method':<22s}  {'AP':>5s}  {'CAP':>6s}  {'PCE':>5s}  {'FID':>6s}  {'KID×100':>7s}  {'CLIP':>5s}"
    print(header); print("-" * len(header))
    for lbl, dn in zip(labels, display):
        r = rows[lbl]
        print(f"{dn:<22s}  {r['AP']:5.2f}  {r['CAP']:6.2f}  {r['PCE']:5.2f}  "
              f"{r['FID']:6.2f}  {r['KID']:7.2f}  {r['CLIP']:5.2f}")

    # -- LaTeX -----------------------------------------------------------------
    print(f"\n=== LaTeX (paste into 'Generative image editors' block) ===")
    for lbl, dn in zip(labels, display):
        print(latex_row(dn, rows[lbl]))


def out_dir_for(root: str, label: str) -> Path:
    p = Path(root) / f"{label}_full_humanart"
    if not p.exists():
        # fallback: SD baseline dir
        p = Path(root) / f"{label}_baseline_humanart"
    return p


if __name__ == "__main__":
    main()
