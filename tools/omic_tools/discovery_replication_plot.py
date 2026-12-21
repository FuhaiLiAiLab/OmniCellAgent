"""Discovery against replication: each gene's log2 fold change in the two halves.

One point per gene tested in both halves: x is the discovery half's fold change, y the
replication half's. Grey: not a discovery gene; light blue: discovery gene (P.Value < alpha in
the discovery half) that did not replicate; dark blue: replicated (P.Value < alpha in both
halves, same direction; discovery_replication.replicate). The title gives Pearson r over the
discovery genes, the figure's measure of how far the replication half reproduces the discovery
half's effects.

The fold change is limma's estimate (logFC_limma: covariate-adjusted difference in mean
log2(CP10K + 1)), the quantity the p-values test. The reported log2FC elsewhere, the log2 ratio of
group means, is infinite when one group mean is 0 and so cannot enter a correlation.
"""
import os

import numpy as np
import pandas as pd

GREY, LIGHT_BLUE, DARK_BLUE = "#d0d0d0", "#9ecae1", "#0868ac"


def agreement(discovery, replication, table):
    """Per-gene fold changes of both halves and the correlations the figure reports.

    discovery, replication: the halves' limma tables (Gene, logFC_limma, ...); table:
    replicate()'s table. Return (points, stats): points has Gene, discovery, replication,
    discovery_gene and replicated, for genes tested in both halves; stats has Pearson r over the
    discovery genes and over all genes, with their counts.
    """
    d = discovery.set_index("Gene")["logFC_limma"].rename("discovery")
    r = replication.set_index("Gene")["logFC_limma"].rename("replication")
    points = pd.concat([d, r], axis=1, join="inner").dropna().rename_axis("Gene").reset_index()
    flags = table.set_index("Gene")
    points["discovery_gene"] = points["Gene"].isin(flags.index)
    points["replicated"] = points["Gene"].map(flags["replicated"]).eq(True)  # non-discovery genes: False

    def pearson(frame):
        if len(frame) < 3 or frame["discovery"].std() == 0 or frame["replication"].std() == 0:
            return None
        return float(np.corrcoef(frame["discovery"], frame["replication"])[0, 1])

    disc = points.loc[points["discovery_gene"]]
    stats = {
        "pearson_r_discovery_genes": pearson(disc),
        "discovery_genes_plotted": int(len(disc)),
        "pearson_r_all_genes": pearson(points),
        "genes_plotted": int(len(points)),
        "replicated_plotted": int(points["replicated"].sum()),
        "fold_change": "logFC_limma",
    }
    return points, stats


def plot_discovery_vs_replication(points, stats, out_base, alpha=0.05, labels=None):
    """Draw the scatter to <out_base>.png and .pdf; return the two paths.

    labels: optional {"discovery": text, "replication": text} naming each half (e.g. its studies).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = labels or {}
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    layers = [
        (~points["discovery_gene"], GREY, 3, f"other genes ({int((~points['discovery_gene']).sum()):,})"),
        (points["discovery_gene"] & ~points["replicated"], LIGHT_BLUE, 4,
         f"discovery genes, not replicated ({int((points['discovery_gene'] & ~points['replicated']).sum()):,})"),
        (points["replicated"], DARK_BLUE, 5, f"replicated ({int(points['replicated'].sum()):,})"),
    ]
    for mask, color, size, label in layers:
        ax.scatter(points.loc[mask, "discovery"], points.loc[mask, "replication"], s=size, c=color,
                   linewidths=0, alpha=0.8, label=label, rasterized=True)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(0, color="grey", linewidth=0.8)
    r = stats["pearson_r_discovery_genes"]
    ax.set_title(f"Discovery vs replication: r = {r:.2f} (discovery genes)" if r is not None
                 else "Discovery vs replication: too few discovery genes for r", fontsize=12)
    ax.set_xlabel(f"log2FC, discovery half{(' (' + labels['discovery'] + ')') if labels.get('discovery') else ''}")
    ax.set_ylabel(f"log2FC, replication half{(' (' + labels['replication'] + ')') if labels.get('replication') else ''}")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, markerscale=2.5)
    all_r = stats["pearson_r_all_genes"]
    ax.text(0.99, 0.01,
            f"discovery gene: P < {alpha:g} in the discovery half\n"
            f"replicated: P < {alpha:g} in both halves, same direction\n"
            f"limma log2FC; r over all {stats['genes_plotted']:,} genes = "
            + (f"{all_r:.2f}" if all_r is not None else "n/a"),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#555555")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
    paths = [f"{out_base}.png", f"{out_base}.pdf"]
    fig.savefig(paths[0], dpi=200)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths
