"""Captioned_ADE20K parquet loader (seg-map -> image generation).

The dataset (https://huggingface.co/datasets/limingcv/Captioned_ADE20K) ships as
parquet shards under ``<root>/data/``:

    <root>/data/validation-00000-of-00003.parquet
    <root>/data/validation-00001-of-00003.parquet
    <root>/data/validation-00002-of-00003.parquet

Relevant columns per row:
    control_seg     : colour-coded segmentation map (the generation *control*)
    image           : the original RGB photo (ground-truth target, for compare)
    detailed_prompt : long caption describing the scene
    prompt          : short caption
    seg_map         : raw label-id grid (unused here)
    image_path      : original ADE20K path

A global ``index`` addresses a row across all val shards in file order.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image


def val_files(root: str | Path) -> list[Path]:
    files = sorted((Path(root) / "data").glob("validation-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no validation parquet shards under {Path(root) / 'data'}"
        )
    return files


def _row_counts(files: list[Path]) -> list[int]:
    import pyarrow.parquet as pq

    return [pq.ParquetFile(f).metadata.num_rows for f in files]


def _to_image(value: Any) -> Image.Image:
    """Decode an HF-parquet image cell (struct ``{bytes, path}``) to RGB."""
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw is not None:
            return Image.open(io.BytesIO(raw)).convert("RGB")
        path = value.get("path")
        if path:
            return Image.open(path).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    raise TypeError(f"unrecognised image cell type: {type(value)!r}")


def _build_sample(
    row: dict[str, Any],
    *,
    seg_col: str,
    image_col: str,
    prompt_col: str,
    shard: int,
    row_in_file: int,
    global_index: int,
    total: int,
    want_image: bool = True,
) -> dict[str, Any]:
    """Turn a decoded parquet row into the task's sample dict."""
    image_path = row.get("image_path")
    return {
        "seg": _to_image(row[seg_col]),
        "image": (
            _to_image(row[image_col])
            if want_image and image_col in row and row[image_col]
            else None
        ),
        "caption": (row.get(prompt_col) or "").strip(),
        "image_path": image_path,
        "uid": Path(image_path).stem if image_path else f"{global_index:08d}",
        "shard": shard,
        "row": row_in_file,
        "global_index": global_index,
        "total": total,
    }


def count(root: str | Path) -> int:
    """Total number of validation rows across all shards."""
    return sum(_row_counts(val_files(root)))


def load(
    root: str | Path,
    index: int,
    *,
    seg_col: str = "control_seg",
    image_col: str = "image",
    prompt_col: str = "detailed_prompt",
) -> dict[str, Any]:
    """Load one validation sample by global ``index``.

    Returns a dict with ``seg`` (PIL control map), ``image`` (PIL target or
    ``None``), ``caption`` (str), ``uid`` (image_path stem), plus
    ``shard`` / ``row`` / ``image_path`` meta.
    """
    import pyarrow.parquet as pq

    files = val_files(root)
    counts = _row_counts(files)
    total = sum(counts)
    if not 0 <= index < total:
        raise IndexError(f"index {index} out of range [0, {total})")

    file_idx, row_in_file = index, 0
    for shard, n in enumerate(counts):
        if file_idx < n:
            row_in_file, target_shard, target_file = file_idx, shard, files[shard]
            break
        file_idx -= n

    cols = [c for c in (seg_col, image_col, prompt_col, "image_path") if c]
    table = pq.read_table(target_file, columns=list(dict.fromkeys(cols)))
    row = table.slice(row_in_file, 1).to_pylist()[0]

    return _build_sample(
        row,
        seg_col=seg_col,
        image_col=image_col,
        prompt_col=prompt_col,
        shard=target_shard,
        row_in_file=row_in_file,
        global_index=index,
        total=total,
    )


def iter_samples(
    root: str | Path,
    *,
    indices: list[int] | None = None,
    seg_col: str = "control_seg",
    image_col: str = "image",
    prompt_col: str = "detailed_prompt",
    want_image: bool = True,
    batch_size: int = 64,
):
    """Stream validation samples in global-index order (memory-light).

    Reads each parquet shard in record batches rather than loading whole tables,
    decoding only the rows requested in ``indices`` (a set of global indices; all
    rows if ``None``). Yields the same sample dicts as :func:`load`. Pass
    ``want_image=False`` to skip decoding the (large) target photo when only the
    control map + caption are needed.
    """
    import pyarrow.parquet as pq

    files = val_files(root)
    counts = _row_counts(files)
    total = sum(counts)
    wanted = None if indices is None else set(indices)

    cols = [c for c in (seg_col, image_col, prompt_col, "image_path") if c]
    cols = list(dict.fromkeys(cols))
    if not want_image and image_col in cols:
        cols.remove(image_col)

    base = 0  # global index of the first row in the current shard
    for shard, f in enumerate(files):
        n = counts[shard]
        # Skip a whole shard if no requested index falls inside it.
        if wanted is not None and not any(base <= g < base + n for g in wanted):
            base += n
            continue
        local = 0  # row offset within this shard
        for rb in pq.ParquetFile(f).iter_batches(batch_size=batch_size, columns=cols):
            rows = rb.to_pylist()
            for j, row in enumerate(rows):
                g = base + local + j
                if wanted is None or g in wanted:
                    yield _build_sample(
                        row,
                        seg_col=seg_col,
                        image_col=image_col,
                        prompt_col=prompt_col,
                        shard=shard,
                        row_in_file=local + j,
                        global_index=g,
                        total=total,
                        want_image=want_image,
                    )
            local += len(rows)
        base += n
