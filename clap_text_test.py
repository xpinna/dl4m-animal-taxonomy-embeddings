#!/usr/bin/env python3
"""
Is CLAP's taxonomy signal coming from LANGUAGE?

CLAP was trained to match audio with text captions, so its audio space may inherit how
language organizes animals. We embed only the animal NAMES with CLAP's text encoder
(no audio) and ask:
  1. text_vs_tax            Do the word embeddings alone track taxonomy?
  2. audio_vs_text          How similar is CLAP's audio map to its word map?
  3. audio_vs_tax_given_text  Partial Mantel: does audio still track taxonomy once the
                              word map is removed?

Needs results/<variant>/embeddings_clap.npy from run_pipeline.py.
Writes results/report/clap_text_test.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import ClapModel, ClapProcessor

from src.data import load_taxonomy
from src.evaluate import class_centroids, cosine_distance_matrix, mantel, taxonomic_distance_matrix

PLURAL = {"insects", "crickets"}
TEMPLATES = ["{}", "the sound of {}", "a recording of {}"]  # names only: no call words like "barking"


def main():
    tax = load_taxonomy("taxonomy.csv")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval().to(dev)

    @torch.no_grad()
    def text_vec(cat):
        name = cat if cat in PLURAL else f"a {cat}"
        inp = proc(text=[t.format(name) for t in TEMPLATES], return_tensors="pt", padding=True).to(dev)
        f = clap.get_text_features(**inp)
        f = f if torch.is_tensor(f) else f.pooler_output
        return torch.nn.functional.normalize(f, dim=-1).mean(0).cpu().numpy()

    rows = []
    for variant in ["main", "crickets", "screened", "freesound"]:
        d = Path("results") / variant
        if not (d / "embeddings_clap.npy").exists():
            continue
        meta = pd.read_csv(d / "clips.csv")
        C, cats = class_centroids(np.load(d / "embeddings_clap.npy"), meta)
        D_audio = cosine_distance_matrix(C)
        D_text = cosine_distance_matrix(np.stack([text_vec(c) for c in cats]))
        D_tax = taxonomic_distance_matrix(tax.loc[cats]); np.fill_diagonal(D_tax, 0)
        r = {"variant": variant, "n_animals": len(cats)}
        for key, res in [("audio_vs_tax", mantel(D_audio, D_tax)),
                         ("text_vs_tax", mantel(D_text, D_tax)),
                         ("audio_vs_text", mantel(D_audio, D_text)),
                         ("audio_vs_tax_given_text", mantel(D_audio, D_tax, D_control=D_text))]:
            r[key + "_rho"], r[key + "_p"] = round(res["rho"], 3), res["p"]
        rows.append(r)
    out = Path("results/report"); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "clap_text_test.csv", index=False)
    print(pd.DataFrame(rows).T)


if __name__ == "__main__":
    main()
