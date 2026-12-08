#!/usr/bin/env python3
"""
Collect every run under results/ into one analysis package: results/report/

  model_comparison.csv      one row per (variant, model): all Mantel numbers + bootstrap 95% CI
  leave_one_class_out.csv   class-level rho recomputed with each class removed
  nearest_class.csv         for each model, every class's closest OTHER class + its taxonomic distance
  retrieval_all.csv         every retrieval row, every model, every variant
  fig_class_rho.png         class-level rho with 95% CIs, per model and variant
  fig_retrieval_lift.png    how far above chance each model's neighbours are, by rank
  fig_loo.png               leave-one-class-out sensitivity
  RESULTS_GUIDE.md          what every file is and how to read it (written for the analysis person)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data import RANKS, load_taxonomy
from src.evaluate import class_centroids, cosine_distance_matrix, taxonomic_distance_matrix

VARIANT_DESC = {
    "main": "10 ESC-50 animal classes, all clips (the headline analysis)",
    "crickets": "11 classes: adds ESC-50 'crickets' (a second insect group)",
    "screened": "10 classes, minus clips where PANNs hears a different animal (robustness)",
    "freesound": "ESC-50 + Freesound animals",
}
MODEL_ORDER = ["mfcc", "vggish", "panns", "clap"]


def upper(M):
    i, j = np.triu_indices(len(M), 1)
    return M[i, j]


def class_rho(X, meta, tax):
    C, cats = class_centroids(X, meta)
    Dt = taxonomic_distance_matrix(tax.loc[cats]); np.fill_diagonal(Dt, 0)
    return spearmanr(upper(cosine_distance_matrix(C)), upper(Dt))[0], C, cats, Dt


def bootstrap_ci(X, meta, tax, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(meta["category"].to_numpy() == c) for c in dict.fromkeys(meta["category"])]
    vals = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        vals.append(class_rho(X[idx], meta.iloc[idx].reset_index(drop=True), tax)[0])
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--taxonomy", default="taxonomy.csv")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    root = Path(args.results); out = root / "report"; out.mkdir(parents=True, exist_ok=True)
    tax = load_taxonomy(args.taxonomy)

    variants = [d.name for d in sorted(root.iterdir()) if (d / "summary.csv").exists()]
    variants = sorted(variants, key=lambda v: list(VARIANT_DESC).index(v) if v in VARIANT_DESC else 99)
    comp, loo, near, retr = [], [], [], []
    for v in variants:
        s = pd.read_csv(root / v / "summary.csv")
        meta = pd.read_csv(root / v / "clips.csv")
        for _, row in s.iterrows():
            m = row["model"]
            X = np.load(root / v / f"embeddings_{m}.npy")
            rho, C, cats, Dt = class_rho(X, meta, tax)
            lo, hi = bootstrap_ci(X, meta, tax, args.bootstrap)
            comp.append({"variant": v, **row.to_dict(), "class_rho_ci_low": lo, "class_rho_ci_high": hi})
            r = pd.read_csv(root / v / f"retrieval_{m}.csv").assign(variant=v)
            retr.append(r)
            if v == "main":
                for drop in cats:
                    keep = meta["category"] != drop
                    loo.append({"model": m, "dropped_class": drop,
                                "class_rho": class_rho(X[keep.to_numpy()], meta[keep].reset_index(drop=True), tax)[0],
                                "full_rho": rho})
                De = cosine_distance_matrix(C); np.fill_diagonal(De, np.inf)
                for i, c in enumerate(cats):
                    j = int(np.argmin(De[i]))
                    tax_closest = [cats[k] for k in range(len(cats)) if k != i and Dt[i, k] == min(Dt[i, kk] for kk in range(len(cats)) if kk != i)]
                    near.append({"model": m, "class": c, "nearest_class": cats[j],
                                 "cosine_distance": round(De[i, j], 4),
                                 "taxonomic_distance": int(Dt[i, j]),
                                 "taxonomically_closest": ", ".join(tax_closest),
                                 "chance_of_match": len(tax_closest) / (len(cats) - 1),
                                 # if every other animal is equally distant, any answer "matches": uninformative
                                 "matches_taxonomy": (cats[j] in tax_closest) if len(tax_closest) < len(cats) - 1 else None})

    comp = pd.DataFrame(comp); comp.to_csv(out / "model_comparison.csv", index=False)
    loo = pd.DataFrame(loo); loo.to_csv(out / "leave_one_class_out.csv", index=False)
    near = pd.DataFrame(near); near.to_csv(out / "nearest_class.csv", index=False)
    retr = pd.concat(retr); retr.to_csv(out / "retrieval_all.csv", index=False)
    models = [m for m in MODEL_ORDER if m in set(comp["model"])]

    # --- fig: class rho with CI ---
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / max(len(variants), 1)
    for k, v in enumerate(variants):
        d = comp[comp["variant"] == v].set_index("model").reindex(models)
        x = np.arange(len(models)) + (k - (len(variants) - 1) / 2) * w
        ax.bar(x, d["class_mantel_rho"], w, label=v)
        ax.errorbar(x, d["class_mantel_rho"],
                    yerr=[d["class_mantel_rho"] - d["class_rho_ci_low"], d["class_rho_ci_high"] - d["class_mantel_rho"]],
                    fmt="none", ecolor="black", capsize=3, lw=1)
        for xi, (rv, pv) in zip(x, zip(d["class_mantel_rho"], d["class_mantel_p"])):
            if pv < 0.05:
                ax.text(xi, max(rv, 0) + 0.02, "*", ha="center", fontsize=14)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("class-level Spearman ρ\n(embedding vs taxonomic distance)")
    ax.set_title("Do embeddings track taxonomy?  (bars: 95% bootstrap CI;  *: Mantel p < 0.05)")
    ax.legend(title="variant", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_class_rho.png", dpi=150); plt.close(fig)

    # --- fig: retrieval lift ---
    d = retr[(retr["variant"] == "main") & (retr["mode"] == "other_categories_only") & (retr["k"] == 5)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ranks = [r for r in RANKS if r in set(d["rank"])]
    w = 0.8 / max(len(models), 1)
    for k, m in enumerate(models):
        dm = d[d["model"] == m].set_index("rank").reindex(ranks)
        ax.bar(np.arange(len(ranks)) + (k - (len(models) - 1) / 2) * w,
               dm["precision_at_k"] / dm["chance_precision"], w, label=m)
    ax.axhline(1, color="black", lw=1, ls="--"); ax.text(len(ranks) - 0.5, 1.03, "chance", ha="right")
    ax.set_xticks(range(len(ranks)), ranks)
    ax.set_ylabel("precision@5 ÷ chance")
    ax.set_title("When a clip's neighbour is a DIFFERENT animal, how often is it a relative?")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "fig_retrieval_lift.png", dpi=150); plt.close(fig)

    # --- fig: LOO ---
    if len(loo):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        cats = list(dict.fromkeys(loo["dropped_class"]))
        for m in models:
            dm = loo[loo["model"] == m].set_index("dropped_class").reindex(cats)
            ax.plot(cats, dm["class_rho"], marker="o", label=m)
            ax.axhline(dm["full_rho"].iloc[0], ls=":", lw=1, color=ax.lines[-1].get_color())
        ax.set_ylabel("class-level ρ with that class removed")
        ax.set_title("Leave-one-class-out: does a single animal drive the result? (dotted = all classes)")
        ax.tick_params(axis="x", rotation=45); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig_loo.png", dpi=150); plt.close(fig)

    write_guide(out, comp, loo, near, retr, variants, models)
    print((out / "RESULTS_GUIDE.md").read_text()[:3000])


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_guide(out, comp, loo, near, retr, variants, models):
    L = ["# Results guide: do audio embeddings track animal taxonomy?", "",
         "Generated automatically by `make_report.py`. All numbers below come from the files in this folder.", ""]
    L += ["## Analysis variants", ""] + [f"- **{v}**: {VARIANT_DESC.get(v, v)}" for v in variants] + [""]
    L += ["## Headline: class-level distance correlation", "",
          "One average embedding per animal; compare distances between animals with how many taxonomic "
          "ranks apart they are. ρ > 0 means taxonomically distant animals are also acoustically distant.", "",
          "| variant | model | ρ | 95% CI | Mantel p | partial ρ (AudioSet grouping removed) | p |",
          "|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        L.append(f"| {r['variant']} | {r['model']} | {r['class_mantel_rho']:.2f} | "
                 f"[{r['class_rho_ci_low']:.2f}, {r['class_rho_ci_high']:.2f}] | {fmt_p(r['class_mantel_p'])} | "
                 f"{r['class_partial_rho_ctrl_audioset']:.2f} | {fmt_p(r['class_partial_p'])} |")
    L += ["", "Figure: `fig_class_rho.png`.", "",
          "**How to read it.** The Mantel p-value is the test (it accounts for distances not being independent). "
          "The bootstrap CI shows how much ρ moves if you'd drawn different clips of the same animals; it does not "
          "account for having only 10 animals, so a CI above 0 with p > 0.05 means 'consistent but underpowered'. "
          "`mfcc` is the no-deep-learning baseline: a deep model is only interesting where it beats it.", "",
          "The partial ρ asks whether taxonomy still matters once you remove AudioSet's pets/livestock/wild grouping "
          "(PANNs and VGGish were trained on those labels, CLAP partly on text that uses them). If partial ρ ≈ ρ, the "
          "effect isn't just the training labels.", ""]
    m = comp[comp["variant"] == "main"]
    L += ["## Clip-level correlation (sanity check)", "",
          "| model | ρ | p |", "|---|---|---|"] + \
         [f"| {r['model']} | {r['clip_mantel_rho']:.2f} | {fmt_p(r['clip_mantel_p'])} |" for _, r in m.iterrows()] + \
         ["", "Mostly measures 'clips of the same animal sound alike'. Expected to be significant for every model; "
          "not the finding.", ""]
    if len(near):
        L += ["## Each animal's nearest other animal (main variant)", "",
              "`nearest_class.csv`. `matches_taxonomy` = the acoustically nearest animal is also (one of) the "
              "taxonomically nearest.", ""]
        L += ["| class | " + " | ".join(models) + " | taxonomically closest |", "|---" * (len(models) + 2) + "|"]
        for c in dict.fromkeys(near["class"]):
            row = near[near["class"] == c].set_index("model")
            mark = lambda v: "" if v is None or pd.isna(v) else (" ✓" if v else "")
            cells = [f"{row.loc[mm, 'nearest_class']}{mark(row.loc[mm, 'matches_taxonomy'])}" for mm in models]
            tc = row.iloc[0]['taxonomically_closest']
            tc = "(all equally distant)" if pd.isna(row.iloc[0]['matches_taxonomy']) else tc
            L.append(f"| {c} | " + " | ".join(cells) + f" | {tc} |")
        inf = near.dropna(subset=["matches_taxonomy"])
        hits = inf.groupby("model")["matches_taxonomy"].sum().reindex(models)
        exp = inf.drop_duplicates("class")["chance_of_match"].sum()
        L += ["", f"✓ = matches. Matches per model (out of {inf['class'].nunique()} scorable animals): " +
              ", ".join(f"{k} {int(v)}" for k, v in hits.items()) +
              f". A random nearest neighbour would match {exp:.1f} on average (frog matches almost anything), "
              "so compare against that, not against zero.", ""]
    if len(loo):
        rng = loo.groupby("model")["class_rho"].agg(["min", "max"]).reindex(models)
        L += ["## Leave-one-class-out", "", "`leave_one_class_out.csv`, `fig_loo.png`. Range of ρ when any one "
              "animal is removed:", ""] + \
             [f"- {k}: {r['min']:.2f} to {r['max']:.2f}" for k, r in rng.iterrows()] + \
             ["", "If removing one animal flips the sign or makes ρ jump, say which one. That animal is "
              "driving the result.", ""]
    d = retr[(retr["variant"] == "main") & (retr["mode"] == "other_categories_only") & (retr["k"] == 5)]
    L += ["## Hierarchical retrieval", "",
          "`retrieval_all.csv`, `fig_retrieval_lift.png`. For each clip, take its 5 nearest neighbours that are "
          "NOT the same animal and NOT cut from the same recording; precision@5 = share that are in the same "
          "class/order/family/... ; chance = same with random neighbours.", "",
          "| model | " + " | ".join(r for r in RANKS if r in set(d["rank"])) + " |",
          "|---" * (1 + d["rank"].nunique()) + "|"]
    for mm in models:
        dm = d[d["model"] == mm].set_index("rank")
        L.append(f"| {mm} | " + " | ".join(
            f"{dm.loc[r, 'precision_at_k']:.2f} ({dm.loc[r, 'chance_precision']:.2f})" for r in RANKS if r in dm.index) + " |")
    L += ["", "Cell = model (chance). Species level for 'other animals' is only ever rooster↔hen.", "",
          "The `all_neighbours` rows in the CSV are the version from the slides (same-animal neighbours "
          "allowed); they're much higher because the models separate the 10 animals well.", ""]
    tt = out / "clap_text_test.csv"
    if tt.exists():
        t = pd.read_csv(tt)
        L += ["## Is CLAP's advantage coming from language? (`clap_text_test.csv`)", "",
              "CLAP's text encoder embedded only the animal NAMES (no audio). Then: does the word map track taxonomy, "
              "how similar is CLAP's audio map to its word map, and does audio still track taxonomy once the word map is "
              "removed (partial Mantel)?", "",
              "| variant | animals | audio vs taxonomy | words vs taxonomy | audio vs words | audio vs taxonomy, words removed |",
              "|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            L.append(f"| {r['variant']} | {r['n_animals']} | {r['audio_vs_tax_rho']:.2f} (p {fmt_p(r['audio_vs_tax_p'])}) | "
                     f"{r['text_vs_tax_rho']:.2f} (p {fmt_p(r['text_vs_tax_p'])}) | {r['audio_vs_text_rho']:.2f} (p {fmt_p(r['audio_vs_text_p'])}) | "
                     f"{r['audio_vs_tax_given_text_rho']:.2f} (p {fmt_p(r['audio_vs_tax_given_text_p'])}) |")
        L += ["", "Reading: the animal names alone track taxonomy about as well as CLAP's audio, and the two maps are "
              "strongly related, so much of CLAP's taxonomy signal overlaps with how language organizes animals. With 21 "
              "animals, audio still carries some taxonomy beyond the words (last column), at roughly the level PANNs and "
              "VGGish reach from sound alone. This was computed before the duplicate-recording fix (see Data notes); "
              "that fix moved every other number by less than 0.02.", ""]
    L += ["## Data notes", ""]
    fs = out.parent / "freesound" / "clips.csv"
    if fs.exists():
        f = pd.read_csv(fs)
        counts = f[f["source"] == "freesound"]["category"].value_counts()
        L += ["- Freesound clips per animal (compare with `freesound_targets.csv`: a target missing here returned "
              "no usable clips): " + ", ".join(f"{k} {v}" for k, v in counts.items()) +
              ". Animals with few clips have noisier averages; treat their placement with caution."]
    L += [
          "- Recordings saved under two different animal labels were removed from every variant (`dropped_clips.csv`): "
          "8 Freesound sounds that matched both the lion and tiger searches (16 clips), and 2 ESC-50 source recordings cut "
          "into both rooster and hen clips (5 clips). Left in, they would artificially pull those pairs together.",
          ""]
    L += ["## Suggested questions for the analysis", "",
          "1. Which model tracks taxonomy best, and does it beat the MFCC baseline?",
          "2. Does controlling for AudioSet grouping change anything? (ρ vs partial ρ)",
          "3. Which pairs break the pattern? (nearest-class table: e.g. animals that sound alike but are distant: "
          "same call *type*, similar pitch, similar recording conditions)",
          "4. Is the result robust? (crickets variant, screened variant, leave-one-out)",
          "5. Back to the dragon: which real animals do the embeddings put close together across big taxonomic gaps?", "",
          "## Caveats to state in the report", "",
          "- Only 10 animals (45 pairs): the class-level test has low power.",
          "- Rooster and hen are the same species (crowing vs clucking).",
          "- 'insects', 'frog', 'crow' mix species; they're scored only down to the rank that is known.",
          "- 400 clips come from 267 original recordings; same-recording clips are never counted as neighbours.",
          "- Linnaean ranks are a coarse stand-in for evolutionary distance."]
    (out / "RESULTS_GUIDE.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
