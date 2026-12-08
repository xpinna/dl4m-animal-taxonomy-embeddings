#!/usr/bin/env python3
"""
Re-run the evaluation for one results variant WITHOUT re-embedding audio,
optionally dropping clips. Uses the saved clips.csv + embeddings_<model>.npy.

Example (drop Freesound sounds that were saved under two different animal labels):
  python reevaluate.py --variant results/freesound --drop-cross-labelled
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_taxonomy
from src.evaluate import (class_centroids, cosine_distance_matrix, group_distance_matrix,
                          mantel, retrieval_by_rank, taxonomic_distance_matrix)
from src.plots import plot_class_level, plot_retrieval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--taxonomy", default="taxonomy.csv")
    ap.add_argument("--drop-cross-labelled", action="store_true",
                    help="drop every copy of a recording that appears under more than one category")
    ap.add_argument("--permutations", type=int, default=9999)
    ap.add_argument("--clip-permutations", type=int, default=999)
    args = ap.parse_args()

    d = Path(args.variant)
    meta = pd.read_csv(d / "clips.csv")
    keep = np.ones(len(meta), dtype=bool)
    if args.drop_cross_labelled:
        n_labels = meta.groupby("recording")["category"].nunique()
        bad = set(n_labels[n_labels > 1].index)
        keep = ~meta["recording"].isin(bad).to_numpy()
        dropped = meta[~keep]
        print(f"Dropping {len(dropped)} clips ({len(bad)} recordings with >1 label):",
              dropped["category"].value_counts().to_dict())
        dropped.to_csv(d / "dropped_clips.csv", index=False)
    meta = meta[keep].reset_index(drop=True)

    tax = load_taxonomy(args.taxonomy)
    models = pd.read_csv(d / "summary.csv")["model"].tolist()
    summary = []
    for name in models:
        X = np.load(d / f"embeddings_{name}.npy")[keep]
        np.save(d / f"embeddings_{name}.npy", X)
        D_emb = cosine_distance_matrix(X)
        clip = mantel(D_emb, taxonomic_distance_matrix(meta), permutations=args.clip_permutations)
        C, cats = class_centroids(X, meta)
        Dc_emb = cosine_distance_matrix(C)
        Dc_tax = taxonomic_distance_matrix(tax.loc[cats]); np.fill_diagonal(Dc_tax, 0)
        Dc_grp = group_distance_matrix(tax.loc[cats, "audioset_group"])
        cls = mantel(Dc_emb, Dc_tax, permutations=args.permutations)
        part = mantel(Dc_emb, Dc_tax, D_control=Dc_grp, permutations=args.permutations)
        grp = mantel(Dc_emb, Dc_grp, permutations=args.permutations)
        r_all = retrieval_by_rank(D_emb, meta).assign(model=name, mode="all_neighbours")
        r_x = retrieval_by_rank(D_emb, meta, exclude_same_category=True).assign(
            model=name, mode="other_categories_only")
        pd.concat([r_all, r_x]).to_csv(d / f"retrieval_{name}.csv", index=False)
        pd.DataFrame(Dc_emb, index=cats, columns=cats).round(4).to_csv(d / f"class_distances_{name}.csv")
        plot_class_level(Dc_emb, Dc_tax, cats, name, d / f"class_level_{name}.png", cls)
        plot_retrieval(r_x, name, d / f"retrieval_{name}.png")
        summary.append({
            "model": name, "dim": X.shape[1], "n_clips": len(meta), "n_classes": len(cats),
            "clip_mantel_rho": clip["rho"], "clip_mantel_p": clip["p"],
            "class_mantel_rho": cls["rho"], "class_mantel_p": cls["p"],
            "class_partial_rho_ctrl_audioset": part["rho"], "class_partial_p": part["p"],
            "class_audioset_group_rho": grp["rho"], "class_audioset_group_p": grp["p"],
        })
        print(json.dumps(summary[-1], default=float))
    meta.to_csv(d / "clips.csv", index=False)
    pd.DataFrame(summary).to_csv(d / "summary.csv", index=False)


if __name__ == "__main__":
    main()
