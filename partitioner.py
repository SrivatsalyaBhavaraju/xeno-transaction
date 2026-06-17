"""
partitioner.py - apply a semantic split, then size-cap each group.

Groups rows by MEANING (country / payment / status), then caps each group at
chunk_size rows so every output file stays manageable. Returns the output ZIP
plus a manifest (filename + row count) describing exactly what was produced.
"""
import io
import re
import zipfile

import pandas as pd

INTERNAL_COLS = ["validation_status", "validation_errors"]


def _safe(name: str) -> str:
    """Make a value safe to use in a file name."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip().lower())
    return s.strip("_") or "unknown"


def partition_and_zip(annotated: pd.DataFrame, strategy: str, chunk_size: int, config: dict):
    """
    strategy: 'validation_status' | 'country' | 'payment_mode' | 'size'

    Semantic strategies operate on the cleaned (valid) rows, except
    'validation_status', which separates valid from invalid rows.

    Returns (zip_bytes, manifest) where manifest is a list of
    {"file": filename, "rows": row_count}.
    """
    if chunk_size < 1:
        chunk_size = 1

    cmap = config["column_map"]
    valid = annotated[annotated["validation_status"] == "Valid"].drop(columns=INTERNAL_COLS, errors="ignore")
    invalid = annotated[annotated["validation_status"] == "Invalid"].drop(columns=["validation_status"], errors="ignore")

    # Decide which named groups to write.
    groups = []  # list of (group_name, dataframe)
    if strategy == "validation_status":
        if not valid.empty:
            groups.append(("valid", valid))
        if not invalid.empty:
            groups.append(("invalid", invalid))
    elif strategy in ("country", "payment_mode"):
        role_col = cmap.get(strategy)
        if role_col and role_col in valid.columns:
            for value, group_df in valid.groupby(valid[role_col].astype(str).str.strip()):
                groups.append((value, group_df))
        else:
            groups.append(("chunk", valid))
    else:  # 'size'
        groups.append(("chunk", valid))

    # Write each group, size-capped into part files; record the manifest.
    manifest = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for group_name, group_df in groups:
            n_chunks = max(1, (len(group_df) + chunk_size - 1) // chunk_size)
            for i in range(n_chunks):
                part = group_df.iloc[i * chunk_size:(i + 1) * chunk_size]
                if part.empty:
                    continue
                fname = f"{_safe(group_name)}_part{i + 1:03d}.csv"
                zf.writestr(fname, part.to_csv(index=False))
                manifest.append({"file": fname, "rows": int(len(part))})

    buffer.seek(0)
    return buffer.getvalue(), manifest
