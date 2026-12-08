#!/usr/bin/env python3
"""
End-to-end: load clips -> embed with each model -> evaluate -> save tables + figures.

Examples
  python run_pipeline.py --esc50 ESC-50 --models mfcc vggish panns clap --out results/main
  python run_pipeline.py --esc50 ESC-50 --models panns --with-crickets --out results/crickets
  python run_pipeline.py --esc50 ESC-50 --models clap --exclude-csv results/screening/exclude.csv \
                         --out results/screened
  python run_pipeline.py --esc50 ESC-50 --models clap --extra-csv data/freesound/clips.csv

Embeddings are cached PER CLIP in --cache (default results/embedding_cache/<model>.npz),
so different subsets (crickets, screened, Freesound) never recompute the same clip.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_metadata, load_taxonomy
from src.embed import get_embedder
from src.evaluate import (class_centroids, cosine_distance_matrix, group_distance_matrix,
                          mantel, retrieval_by_rank, taxonomic_distance_matrix)
from src.plots import plot_class_level, plot_retrieval


def get_embeddings(name, paths, cache_dir, device):
    cache_file = Path(cache_dir) / f"{name}.npz"
    cache = {}
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        cache = dict(zip(z["paths"].tolist(), z["X"]))
    todo = [p for p in paths if p not in cache]
    if todo:
        print(f"Embedding {len(todo)} new clips with {name} ...")
        X_new = get_embedder(name, device).embed_files(todo)
        cache.update(zip(todo, X_new))
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        keys = list(cache)
        np.savez(cache_file, paths=np.array(keys), X=np.stack([cache[k] for k in keys]))
    return np.stack([cache[p] for p in paths]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc50", required=True, help="path to the cloned ESC-50 repo")
    ap.add_argument("--models", nargs="+", default=["mfcc", "vggish", "panns", "clap"])
    ap.add_argument("--taxonomy", default="taxonomy.csv")
    ap.add_argument("--with-crickets", action="store_true")
    ap.add_argument("--extra-csv", default=None)
    ap.add_argument("--exclude-csv", default=None,
                    help="CSV/XLSX of clips to drop (screen_clips.py output or team manifest)")
    ap.add_argument("--out", default="results/main")
    ap.add_argument("--cache", default="results/embedding_cache")
    ap.add_argument("--permutations", type=int, default=9999)
    ap.add_argument("--clip-permutations", type=int, default=999)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(args.esc50, args.taxonomy, args.with_crickets, args.extra_csv,
                         args.exclude_csv)
    meta.to_csv(out / "clips.csv", index=False)
    print(f"{len(meta)} clips, {meta['category'].nunique()} categories:",
          meta["category"].value_counts().to_dict())

    tax = load_taxonomy(args.taxonomy)
    summary = []
    for name in args.models:
        X = get_embeddings(name, meta["path"].tolist(), args.cache, args.device)
        np.save(out / f"embeddings_{name}.npy", X)
        print(f"{name}: embeddings {X.shape}")

        # --- clip level ---
        D_emb = cosine_distance_matrix(X)
        D_tax = taxonomic_distance_matrix(meta)
        clip = mantel(D_emb, D_tax, permutations=args.clip_permutations)

        # --- class level (between-category only) ---
        C, cats = class_centroids(X, meta)
        Dc_emb = cosine_distance_matrix(C)
        Dc_tax = taxonomic_distance_matrix(tax.loc[cats])
        np.fill_diagonal(Dc_tax, 0)
        Dc_grp = group_distance_matrix(tax.loc[cats, "audioset_group"])
        cls = mantel(Dc_emb, Dc_tax, permutations=args.permutations)
        cls_partial = mantel(Dc_emb, Dc_tax, D_control=Dc_grp, permutations=args.permutations)
        grp = mantel(Dc_emb, Dc_grp, permutations=args.permutations)

        r_all = retrieval_by_rank(D_emb, meta).assign(model=name, mode="all_neighbours")
        r_x = retrieval_by_rank(D_emb, meta, exclude_same_category=True).assign(
            model=name, mode="other_categories_only")
        pd.concat([r_all, r_x]).to_csv(out / f"retrieval_{name}.csv", index=False)
        pd.DataFrame(Dc_emb, index=cats, columns=cats).round(4).to_csv(
            out / f"class_distances_{name}.csv")

        plot_class_level(Dc_emb, Dc_tax, cats, name, out / f"class_level_{name}.png", cls)
        plot_retrieval(r_x, name, out / f"retrieval_{name}.png")

        summary.append({
            "model": name, "dim": X.shape[1], "n_clips": len(meta), "n_classes": len(cats),
            "clip_mantel_rho": clip["rho"], "clip_mantel_p": clip["p"],
            "class_mantel_rho": cls["rho"], "class_mantel_p": cls["p"],
            "class_partial_rho_ctrl_audioset": cls_partial["rho"],
            "class_partial_p": cls_partial["p"],
            "class_audioset_group_rho": grp["rho"], "class_audioset_group_p": grp["p"],
        })
        print(json.dumps(summary[-1], indent=2, default=float))

    s = pd.DataFrame(summary)
    s.to_csv(out / "summary.csv", index=False)
    print("\n", s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
