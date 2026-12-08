"""
Data loading: ESC-50 animal clips + taxonomy labels.

STEP BY STEP
1. ESC-50 ships a metadata table (meta/esc50.csv) with one row per 5-second clip:
   filename, fold, numeric target, text category ("dog", "cow", ...).
2. We keep only the rows whose category is in taxonomy.csv (the 10 animal classes,
   plus "crickets" if you ask for it).
3. We join each clip to its taxonomy row, so every clip now knows its
   phylum / class / order / family / genus / species.
4. Audio is loaded on demand and resampled to whatever rate the model expects
   (VGGish 16 kHz, PANNs 32 kHz, CLAP 48 kHz). ESC-50 itself is 44.1 kHz mono.
"""
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

RANKS = ["phylum", "class", "order", "family", "genus", "species"]
ANIMAL_CLASSES = ["dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow"]
MIXED = "MIXED"  # rank is unknown / varies across clips -> never counts as a match


def load_taxonomy(path="taxonomy.csv") -> pd.DataFrame:
    return pd.read_csv(path).set_index("esc50_category")


def load_metadata(esc50_root, taxonomy_path="taxonomy.csv", with_crickets=False, extra_csv=None,
                  exclude_csv=None):
    """Return one row per clip: path, category, fold, + taxonomy columns.

    extra_csv: optional CSV of extra clips (e.g. from collect_freesound.py) with
    columns path,category. Their categories must also exist in taxonomy.csv.
    exclude_csv: optional CSV with a `filename` column (and optionally `include_status`);
    rows whose include_status is "exclude" (or all rows, if that column is missing)
    are dropped. Works with the team's audio_manifest sheet exported to CSV, or with
    the output of screen_clips.py.
    """
    esc50_root = Path(esc50_root)
    tax = load_taxonomy(taxonomy_path)
    keep = ANIMAL_CLASSES + (["crickets"] if with_crickets else [])

    meta = pd.read_csv(esc50_root / "meta" / "esc50.csv")
    meta = meta[meta["category"].isin(keep)].copy()
    meta["path"] = meta["filename"].map(lambda f: str(esc50_root / "audio" / f))
    meta["source"] = "esc50"
    # several ESC-50 clips are cut from the same original Freesound recording
    meta["recording"] = "esc50_" + meta["src_file"].astype(str)
    meta = meta[["path", "category", "fold", "source", "recording"]]

    if extra_csv:
        extra = pd.read_csv(extra_csv)
        extra["fold"] = -1
        extra["source"] = extra.get("source", "extra")
        extra["recording"] = "x_" + (extra["freesound_id"].astype(str) if "freesound_id" in extra
                                     else extra["path"].astype(str))
        missing = set(extra["category"]) - set(tax.index)
        if missing:
            raise ValueError(f"Add these categories to taxonomy.csv first: {missing}")
        meta = pd.concat([meta, extra[["path", "category", "fold", "source", "recording"]]])

    if exclude_csv:
        ex = pd.read_csv(exclude_csv) if str(exclude_csv).endswith(".csv") else \
            pd.read_excel(exclude_csv, sheet_name="audio_manifest")
        if "include_status" in ex:
            ex = ex[ex["include_status"].astype(str).str.lower() == "exclude"]
        drop = set(ex["filename"].astype(str))
        before = len(meta)
        meta = meta[~meta["path"].map(lambda p: Path(p).name).isin(drop)]
        print(f"Excluded {before - len(meta)} clips listed in {exclude_csv}")

    # A recording saved under two different animal labels (e.g. one Freesound sound that
    # matched both "lion" and "tiger", or an ESC-50 source file cut into both rooster and
    # hen clips) would artificially pull those two animals together: drop every copy.
    n_labels = meta.groupby("recording")["category"].nunique()
    cross = set(n_labels[n_labels > 1].index)
    if cross:
        print(f"Dropping {int(meta['recording'].isin(cross).sum())} clips from "
              f"{len(cross)} recordings saved under more than one animal label")
        meta = meta[~meta["recording"].isin(cross)]

    meta = meta.join(tax[RANKS + ["audioset_group"]], on="category")
    return meta.sort_values(["category", "path"]).reset_index(drop=True)


def load_audio(path, target_sr):
    """Load a clip as mono float32 at target_sr."""
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)  # to mono (ESC-50 is already mono; Freesound may not be)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y.astype(np.float32)
