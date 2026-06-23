"""
comparison_visualizer.py — Multi-PDB 1-Hop Bridge Comparison Charts
====================================================================

Generates publication-quality multi-panel PNG figures that compare 1-hop
water bridge statistics across two or more PDB structures.

Panels produced by ``draw_comparison_chart``:
    Panel A  — Grouped bar chart of full water classification breakdown
    Panel B  — Focused 1-hop bridge count comparison
    Panel C  — Residue × PDB heatmap showing which protein residues are
               bridged in each structure

A second method ``draw_bridge_detail_chart`` renders a per-bridge detail
table with protein/ligand partners and bond distances.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend — works without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize

from config import (
    CONSERVATION_OUTPUT_DIR,
    FIGURE_DPI,
    BRIDGE_CHART_COLORS,
)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL CONSTANTS (specific to comparison charts)
# ─────────────────────────────────────────────────────────────────────────────

COMPARISON_COLORS = [
    "#FF6B6B", "#4ECDC4", "#FFD93D", "#A06CD5",
    "#6BCB77", "#FF8C42", "#4A90D9", "#E84393",
]

COMPARISON_CHART_SIZE = (18, 14)

HEATMAP_CMAP = "YlOrRd"


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — parse semicolon-separated partner strings
# ─────────────────────────────────────────────────────────────────────────────

def _parse_partners(partner_str) -> list:
    """
    Split a semicolon-separated partner string into a list of labels.

    Handles NaN, None, empty strings, and whitespace gracefully.

    Parameters
    ----------
    partner_str : str or float
        e.g. ``'ASP_121_A;GLU_45_A'`` or ``''`` or ``NaN``.

    Returns
    -------
    list of str
        Individual partner labels with whitespace stripped.
    """
    if partner_str is None:
        return []
    s = str(partner_str).strip()
    if s == "" or s.lower() == "nan":
        return []
    return [p.strip() for p in s.split(";") if p.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS — ComparisonVisualizer
# ─────────────────────────────────────────────────────────────────────────────

class ComparisonVisualizer:
    """
    Generates multi-panel comparison charts for 1-hop water bridges
    across two or more PDB structures.

    Usage
    -----
    >>> viz = ComparisonVisualizer(results_by_pdb)
    >>> viz.draw_comparison_chart()
    >>> viz.draw_bridge_detail_chart()

    Parameters
    ----------
    results_by_pdb : dict
        Keyed by PDB name (str).  Each value is a dict containing:
            ``bridge_info`` : dict from ``BridgeAnalyzer.analyze()``
            ``water_df``    : pd.DataFrame with water coordinates
            ``edges_df``    : pd.DataFrame of all H-bond edges
            ``graph``       : nx.Graph — the PWIN graph
    conservation_result : dict or None
        Output of ``ConservationAnalyzer.analyze()``.  Currently unused
        but reserved for future overlay features.
    """

    def __init__(self, results_by_pdb: dict, conservation_result: dict = None):
        self.results_by_pdb = results_by_pdb
        self.conservation_result = conservation_result
        self.pdb_names = list(results_by_pdb.keys())

    # ── internal: collect bridge stats per PDB ────────────────────────────────

    def _collect_stats(self) -> pd.DataFrame:
        """
        Build a tidy DataFrame of classification counts for every PDB.

        Returns
        -------
        pd.DataFrame
            Columns: ``pdb, exclusive_pw, exclusive_lw, bridge_allhop``
        """
        rows = []
        for pdb in self.pdb_names:
            stats = self.results_by_pdb[pdb]["bridge_info"]["stats"]
            
            bridge_1hop = stats.get("n_1hop_waters", 0)
            bridge_2hop = stats.get("n_2hop_waters", 0)
            bridge_allhop = sum(stats.get("nhop_counts", {}).values())
            if bridge_allhop == 0:
                bridge_allhop = bridge_1hop + bridge_2hop
                
            rows.append({
                "pdb":          pdb,
                "exclusive_pw": stats.get("n_exclusive_pw", 0),
                "exclusive_lw": stats.get("n_exclusive_lw", 0),
                "bridge_allhop": bridge_allhop,
                "protein_ligand": stats.get("n_protein_ligand", 0),
            })
        return pd.DataFrame(rows)

    # ── internal: build residue × PDB heatmap matrix ─────────────────────────

    def _build_heatmap_matrix(self) -> tuple:
        """
        Create the matrix for the protein-residue heatmap.

        For each PDB, inspects the ``df_report`` for rows classified as
        ``'1-Hop Bridge'`` and extracts protein partners.

        Returns
        -------
        tuple of (np.ndarray, list[str], list[str])
            ``(matrix, residue_labels, pdb_labels)`` where *matrix* has
            shape ``(n_residues, n_pdbs)`` and each cell holds the number
            of 1-hop bridges involving that residue in that PDB.
        """
        # Gather all unique protein residues across all PDBs
        residue_counts = {}  # {pdb: {residue: count}}

        for pdb in self.pdb_names:
            bridge_info = self.results_by_pdb[pdb]["bridge_info"]
            df_report = bridge_info.get("df_report", pd.DataFrame())
            counts = {}

            if not df_report.empty and "classification" in df_report.columns:
                hop_rows = df_report[df_report["classification"].astype(str).str.contains("-Hop Bridge")]
                for _, row in hop_rows.iterrows():
                    partners = _parse_partners(row.get("protein_partners", ""))
                    for partner in partners:
                        counts[partner] = counts.get(partner, 0) + 1

            residue_counts[pdb] = counts

        # Collect the full set of unique residues (sorted for determinism)
        all_residues = set()
        for counts in residue_counts.values():
            all_residues.update(counts.keys())
        residue_labels = sorted(all_residues)

        if not residue_labels:
            return np.empty((0, 0)), [], self.pdb_names

        # Build the matrix
        matrix = np.zeros((len(residue_labels), len(self.pdb_names)), dtype=int)
        for j, pdb in enumerate(self.pdb_names):
            for i, res in enumerate(residue_labels):
                matrix[i, j] = residue_counts[pdb].get(res, 0)

        return matrix, residue_labels, self.pdb_names

    # ── internal: Tufte-style axis cleanup ────────────────────────────────────

    @staticmethod
    def _style_axis(ax, ylabel: str = "", xlabel: str = ""):
        """
        Apply Tufte-like academic styling to an axis.

        Removes top/right spines and adds a light y-grid.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
        ylabel : str
        xlabel : str
        """
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=11, fontweight="bold")

    # ── internal: add value labels on bars ────────────────────────────────────

    @staticmethod
    def _annotate_bars(ax, bars, fontsize: int = 10, color: str = "black"):
        """
        Place numeric annotations above each bar.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
        bars : matplotlib.container.BarContainer
        fontsize : int
        color : str
        """
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(
                    f"{int(height)}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=fontsize, fontweight="bold",
                    color=color,
                )

    # ══════════════════════════════════════════════════════════════════════════
    # PUBLIC METHOD 1 — draw_comparison_chart
    # ══════════════════════════════════════════════════════════════════════════

    def draw_comparison_chart(self, output_path: str = None) -> str:
        """
        Generate a single PNG with three panels comparing 1-hop bridges.

        Panels
        ------
        A (top-left)  : Grouped bar chart — full water classification
        B (top-right) : Focused bar chart — 1-hop bridge count only
        C (bottom)    : Residue × PDB heatmap

        Parameters
        ----------
        output_path : str, optional
            Destination path for the PNG.  Defaults to
            ``output/conservation/1hop_comparison.png``.

        Returns
        -------
        str
            Absolute path to the saved PNG file.
        """
        print("\n" + "=" * 60)
        print("  IITG-PWIN | Comparison Chart: N-Hop Bridges")
        print("=" * 60)

        if output_path is None:
            os.makedirs(CONSERVATION_OUTPUT_DIR, exist_ok=True)
            output_path = os.path.join(
                CONSERVATION_OUTPUT_DIR, "nhop_comparison.png"
            )

        stats_df = self._collect_stats()
        matrix, residue_labels, pdb_cols = self._build_heatmap_matrix()

        # ── Figure layout (2 top + 1 bottom spanning full width) ──────────
        fig = plt.figure(figsize=COMPARISON_CHART_SIZE)
        fig.patch.set_facecolor("white")

        gs = fig.add_gridspec(
            2, 2,
            height_ratios=[1, 1.2],
            hspace=0.35, wspace=0.30,
        )

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])

        title_str = " vs ".join(self.pdb_names)
        fig.suptitle(
            f"N-Hop Water Bridge Comparison — {title_str}",
            fontsize=16, fontweight="bold", y=0.97,
        )

        # ─────────────────────────────────────────────────────────────────
        # Panel A — Grouped Bar Chart (full classification breakdown)
        # ─────────────────────────────────────────────────────────────────
        print("[ComparisonVisualizer] Drawing Panel A — Classification breakdown ...")

        categories = ["Excl. P–W", "Excl. L–W", "Bridging\nWaters", "Dir. P-L"]
        cat_keys   = ["exclusive_pw", "exclusive_lw", "bridge_allhop", "protein_ligand"]
        cat_colors = [
            BRIDGE_CHART_COLORS["exclusive_pw"],
            BRIDGE_CHART_COLORS["exclusive_lw"],
            BRIDGE_CHART_COLORS.get("bridge_1hop", "#ff7f0e"),
            BRIDGE_CHART_COLORS["protein_ligand"],
        ]

        n_pdbs = len(self.pdb_names)
        n_cats = len(categories)
        bar_width = 0.8 / n_pdbs
        x_base = np.arange(n_cats)

        for idx, pdb in enumerate(self.pdb_names):
            row = stats_df[stats_df["pdb"] == pdb].iloc[0]
            values = [int(row[k]) for k in cat_keys]
            offsets = x_base + (idx - n_pdbs / 2 + 0.5) * bar_width
            bars = ax_a.bar(
                offsets, values, bar_width,
                color=cat_colors,
                edgecolor="black", linewidth=0.5,
                alpha=0.85, zorder=3,
                label=pdb if idx == 0 else None,  # only first for legend
            )
            self._annotate_bars(ax_a, bars, fontsize=9)

        ax_a.set_xticks(x_base)
        ax_a.set_xticklabels(categories, fontsize=10)
        ax_a.set_title("Water Classification Breakdown", fontsize=13, fontweight="bold", pad=10)
        self._style_axis(ax_a, ylabel="Count")

        # Custom legend showing PDB names with neutral patches
        pdb_patches = []
        for idx, pdb in enumerate(self.pdb_names):
            shade = 0.35 + 0.50 * (idx / max(n_pdbs - 1, 1))
            pdb_patches.append(mpatches.Patch(
                facecolor=str(shade),
                edgecolor="black",
                label=pdb,
            ))
        # Also add category legend
        cat_patches = [
            mpatches.Patch(color=c, label=l)
            for c, l in zip(cat_colors, categories)
        ]
        ax_a.legend(
            handles=cat_patches + pdb_patches,
            loc="upper right", fontsize=8, frameon=True,
            facecolor="white", edgecolor="#CCCCCC",
            ncol=2,
        )

        # ─────────────────────────────────────────────────────────────────
        # Panel B — Focused N-Hop Bar Chart
        # ─────────────────────────────────────────────────────────────────
        print("[ComparisonVisualizer] Drawing Panel B — N-Hop count comparison ...")

        x_pdbs = np.arange(n_pdbs)
        hop_values = [int(stats_df[stats_df["pdb"] == p].iloc[0]["bridge_allhop"]) for p in self.pdb_names]
        bar_colors = [COMPARISON_COLORS[i % len(COMPARISON_COLORS)] for i in range(n_pdbs)]

        bars_b = ax_b.bar(
            x_pdbs, hop_values, 0.55,
            color=bar_colors,
            edgecolor="black", linewidth=0.6,
            zorder=3,
        )
        self._annotate_bars(ax_b, bars_b, fontsize=11, color="black")

        ax_b.set_xticks(x_pdbs)
        ax_b.set_xticklabels(self.pdb_names, fontsize=11, fontweight="bold")
        ax_b.set_title("N-Hop Bridge Count Comparison", fontsize=13, fontweight="bold", pad=10)
        self._style_axis(ax_b, ylabel="Number of Bridging Waters")

        # ─────────────────────────────────────────────────────────────────
        # Panel C — Residue × PDB Heatmap
        # ─────────────────────────────────────────────────────────────────
        print("[ComparisonVisualizer] Drawing Panel C — Residue heatmap ...")

        if matrix.size == 0 or len(residue_labels) == 0:
            # No bridging waters across any PDB — show an informational message
            ax_c.text(
                0.5, 0.5,
                "No N-Hop bridges detected in any structure.\n"
                "Heatmap cannot be generated.",
                ha="center", va="center",
                fontsize=14, color="#555555",
                transform=ax_c.transAxes,
            )
            ax_c.set_title(
                "Protein Residue Involvement in N-Hop Bridges",
                fontsize=13, fontweight="bold", pad=10,
            )
            ax_c.axis("off")
        else:
            # Use imshow for the heatmap
            vmax = max(int(matrix.max()), 1)
            norm = Normalize(vmin=0, vmax=vmax)
            cmap = plt.get_cmap(HEATMAP_CMAP)

            im = ax_c.imshow(
                matrix, aspect="auto", cmap=cmap, norm=norm,
                interpolation="nearest",
            )

            # Annotate every cell
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    val = matrix[i, j]
                    # Choose text colour for readability on the colour scale
                    text_color = "white" if val > vmax * 0.6 else "black"
                    ax_c.text(
                        j, i, str(val),
                        ha="center", va="center",
                        fontsize=10, fontweight="bold",
                        color=text_color,
                    )

            ax_c.set_xticks(np.arange(len(pdb_cols)))
            ax_c.set_xticklabels(pdb_cols, fontsize=11, fontweight="bold")
            ax_c.set_yticks(np.arange(len(residue_labels)))
            ax_c.set_yticklabels(residue_labels, fontsize=9)

            ax_c.set_title(
                "Protein Residue Involvement in N-Hop Bridges",
                fontsize=13, fontweight="bold", pad=10,
            )
            ax_c.set_xlabel("PDB Structure", fontsize=11, fontweight="bold")
            ax_c.set_ylabel("Protein Residue", fontsize=11, fontweight="bold")

            # Colour bar
            cbar = fig.colorbar(im, ax=ax_c, fraction=0.025, pad=0.02)
            cbar.set_label("No. of Bridging Waters", fontsize=10)

        # ── Save ──────────────────────────────────────────────────────────
        plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

        print(f"[ComparisonVisualizer] Comparison chart saved to: {output_path}")
        print("=" * 60 + "\n")
        return output_path

    # ══════════════════════════════════════════════════════════════════════════
    # PUBLIC METHOD 2 — draw_bridge_detail_chart
    # ══════════════════════════════════════════════════════════════════════════

    def draw_bridge_detail_chart(self, output_path: str = None) -> str:
        """
        Generate a detail PNG showing every 1-hop bridge water with its
        protein/ligand partners and representative bond distances.

        Layout
        ------
        One subplot column per PDB.  Each subplot contains a horizontal
        table rendered via ``ax.table`` listing every 1-hop bridge water,
        its protein partners, ligand partners, and mean bond distance.

        Parameters
        ----------
        output_path : str, optional
            Destination path for the PNG.  Defaults to
            ``output/conservation/1hop_bridge_details.png``.

        Returns
        -------
        str
            Absolute path to the saved PNG file.
        """
        print("\n" + "=" * 60)
        print("  IITG-PWIN | Bridge Detail Chart: N-Hop Bridges")
        print("=" * 60)

        if output_path is None:
            os.makedirs(CONSERVATION_OUTPUT_DIR, exist_ok=True)
            output_path = os.path.join(
                CONSERVATION_OUTPUT_DIR, "nhop_bridge_details.png"
            )

        # ── Collect detail rows per PDB ───────────────────────────────────
        detail_tables = {}  # {pdb: list of row-dicts}

        for pdb in self.pdb_names:
            bridge_info = self.results_by_pdb[pdb]["bridge_info"]
            df_report = bridge_info.get("df_report", pd.DataFrame())
            edges_df  = self.results_by_pdb[pdb].get("edges_df", pd.DataFrame())

            rows = []

            if not df_report.empty and "classification" in df_report.columns:
                hop_rows = df_report[df_report["classification"].astype(str).str.contains("-Hop Bridge")]

                for _, row in hop_rows.iterrows():
                    water = row["water_label"]
                    p_partners = _parse_partners(row.get("protein_partners", ""))
                    l_partners = _parse_partners(row.get("ligand_partners", ""))

                    # Compute mean bond distance from edges_df
                    mean_dist = self._mean_distance_for_water(water, edges_df)

                    rows.append({
                        "Water":            water,
                        "Protein Partners": "\n".join(p_partners) if p_partners else "—",
                        "Ligand Partners":  "\n".join(l_partners) if l_partners else "—",
                        "Mean Dist (Å)":    f"{mean_dist:.2f}" if mean_dist is not None else "—",
                    })

            detail_tables[pdb] = rows

        # ── Determine figure height dynamically ──────────────────────────
        max_rows = max((len(r) for r in detail_tables.values()), default=0)
        n_pdbs = len(self.pdb_names)
        fig_height = max(6, 2 + max_rows * 0.65)
        fig_width  = max(10, 5.5 * n_pdbs)

        fig, axes = plt.subplots(
            1, n_pdbs,
            figsize=(fig_width, fig_height),
            squeeze=False,
        )
        fig.patch.set_facecolor("white")

        title_str = " vs ".join(self.pdb_names)
        fig.suptitle(
            f"N-Hop Bridge Details — {title_str}",
            fontsize=15, fontweight="bold", y=0.98,
        )

        for col_idx, pdb in enumerate(self.pdb_names):
            ax = axes[0, col_idx]
            ax.axis("off")

            detail_rows = detail_tables[pdb]
            color = COMPARISON_COLORS[col_idx % len(COMPARISON_COLORS)]

            if not detail_rows:
                ax.text(
                    0.5, 0.5,
                    f"{pdb}\n\nNo N-Hop Bridges",
                    ha="center", va="center",
                    fontsize=13, color="#888888",
                    transform=ax.transAxes,
                )
                ax.set_title(pdb, fontsize=13, fontweight="bold",
                             color=color, pad=12)
                continue

            # Build cell text and colours
            col_labels = ["Water", "Protein Partners", "Ligand Partners", "Mean Dist (Å)"]
            cell_text = [
                [r["Water"], r["Protein Partners"], r["Ligand Partners"], r["Mean Dist (Å)"]]
                for r in detail_rows
            ]

            table = ax.table(
                cellText=cell_text,
                colLabels=col_labels,
                loc="center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1.0, 1.6)

            # Style header row
            for j in range(len(col_labels)):
                cell = table[0, j]
                cell.set_facecolor(color)
                cell.set_text_props(color="white", fontweight="bold")
                cell.set_edgecolor("white")

            # Alternate row shading
            for i in range(1, len(cell_text) + 1):
                for j in range(len(col_labels)):
                    cell = table[i, j]
                    cell.set_edgecolor("#CCCCCC")
                    if i % 2 == 0:
                        cell.set_facecolor("#F5F5F5")
                    else:
                        cell.set_facecolor("white")

            ax.set_title(
                f"{pdb}  ({len(detail_rows)} bridges)",
                fontsize=13, fontweight="bold", color=color, pad=12,
            )

        # ── Save ──────────────────────────────────────────────────────────
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

        print(f"[ComparisonVisualizer] Detail chart saved to: {output_path}")
        print("=" * 60 + "\n")
        return output_path

    # ── internal: compute mean H-bond distance for a water node ──────────────

    @staticmethod
    def _mean_distance_for_water(water_label: str, edges_df: pd.DataFrame):
        """
        Compute the mean bond distance for edges involving *water_label*.

        Parameters
        ----------
        water_label : str
            Node label of the water molecule.
        edges_df : pd.DataFrame
            Must contain columns ``donor_label``, ``acceptor_label``,
            and ``distance_A``.

        Returns
        -------
        float or None
            Mean distance in Ångströms, or ``None`` if no edges found.
        """
        if edges_df.empty:
            return None

        mask = (
            (edges_df["donor_label"] == water_label)
            | (edges_df["acceptor_label"] == water_label)
        )
        relevant = edges_df.loc[mask, "distance_A"]

        if relevant.empty:
            return None
        return float(relevant.mean())
