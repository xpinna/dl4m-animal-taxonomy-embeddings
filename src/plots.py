import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform


def plot_class_level(D_emb, D_tax, cats, model, path, mantel_res):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, D, title, cmap in [(axes[0], D_tax, "Taxonomic distance (ranks apart)", "Greys"),
                               (axes[1], D_emb, f"{model}: cosine distance of class centroids", "viridis")]:
        im = ax.imshow(D, cmap=cmap)
        ax.set_xticks(range(len(cats)), cats, rotation=60, ha="right")
        ax.set_yticks(range(len(cats)), cats)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046)
    Z = linkage(squareform(D_emb, checks=False), method="average")
    dendrogram(Z, labels=cats, ax=axes[2], orientation="right", color_threshold=0)
    axes[2].set_title(f"{model}: clustering of classes", fontsize=11)
    fig.suptitle(f"{model} — class-level Mantel ρ = {mantel_res['rho']:.2f}, p = {mantel_res['p']:.3f}",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_retrieval(df, model, path):
    d = df[df["k"] == 5]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - 0.2, d["precision_at_k"], 0.4, label="model")
    ax.bar(x + 0.2, d["chance_precision"], 0.4, label="random neighbours", color="#bbbbbb")
    ax.set_xticks(x, d["rank"])
    ax.set_ylabel("precision@5")
    ax.set_title(f"{model}: neighbours from OTHER categories sharing each rank")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
