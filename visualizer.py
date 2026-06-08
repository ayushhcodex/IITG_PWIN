"""
visualizer.py — PWIN Graph Visualizer for IITG-PWIN
====================================================

This module renders the Protein-Water Interaction Network (PWIN) as a
publication-quality figure using Matplotlib and NetworkX drawing functions.

Visual encoding:
    Node color  — blue = protein | cyan = water | red = ligand
    Node size   — protein > ligand > water
    Edge style  — solid for protein-water & ligand-water | dashed for water-water
    Edge color  — grey for protein-water | blue for water-water | orange for ligand-water

The figure is saved to output/pwin_graph.png.
"""

import os
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend — works without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from config import (
    OUTPUT_DIR,
    NODE_COLORS,
    NODE_SIZES,
    EDGE_STYLES,
    FIGURE_SIZE,
    FIGURE_DPI,
)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — project 3-D coordinates to 2-D for a coordinate-based layout
# ─────────────────────────────────────────────────────────────────────────────

def _build_coordinate_layout(G: nx.Graph) -> dict:
    """
    Create a 2-D layout by projecting real 3-D atomic coordinates onto
    the XY plane (ignoring Z).  This preserves the true spatial arrangement
    of residues / waters rather than using a random spring layout.

    If a node has no coordinates stored, it falls back to (0, 0).

    Returns
    -------
    dict : { node_label -> (x_2d, y_2d) }
    """
    pos = {}
    for node, data in G.nodes(data=True):
        x = data.get("x", 0.0)
        y = data.get("y", 0.0)
        pos[node] = (float(x), float(y))
    return pos


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — build per-node color and size lists in the same order as G.nodes()
# ─────────────────────────────────────────────────────────────────────────────

def _get_node_visuals(G: nx.Graph):
    """
    Return two lists (same order as G.nodes()):
        node_color_list : list of hex color strings
        node_size_list  : list of integer sizes
    """
    node_color_list = []
    node_size_list  = []

    for node, data in G.nodes(data=True):
        ntype = data.get("node_type", "protein")
        node_color_list.append(NODE_COLORS.get(ntype, "#AAAAAA"))
        node_size_list.append(NODE_SIZES.get(ntype, 150))

    return node_color_list, node_size_list


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — separate edges by bond_type for styled drawing
# ─────────────────────────────────────────────────────────────────────────────

def _partition_edges(G: nx.Graph) -> dict:
    """
    Group all graph edges by their 'bond_type' attribute.

    Returns
    -------
    dict : { bond_type -> list of (u, v) edge tuples }
    """
    partitions = {btype: [] for btype in EDGE_STYLES}
    partitions["unknown"] = []

    for u, v, data in G.edges(data=True):
        btype = data.get("bond_type", "unknown")
        if btype in partitions:
            partitions[btype].append((u, v))
        else:
            partitions["unknown"].append((u, v))

    return partitions


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS — PWINVisualizer
# ─────────────────────────────────────────────────────────────────────────────

class PWINVisualizer:
    """
    Renders the Protein-Water Interaction Network graph as a figure.

    Usage:
        viz = PWINVisualizer(G)
        viz.draw(title="1AKE — Adenylate Kinase PWIN")
    """

    def __init__(self, G: nx.Graph):
        """
        Parameters
        ----------
        G : nx.Graph — the PWIN graph built by GraphBuilder
        """
        self.G = G

    # ── internal: draw node labels selectively ─────────────────────────────

    def _draw_labels(self, pos: dict, ax: plt.Axes):
        """
        Draw labels only for protein and ligand nodes (skip water to reduce clutter).
        Water nodes are too numerous and small to label individually.
        """
        # Separate nodes by type
        protein_labels = {}
        ligand_labels  = {}

        for node, data in self.G.nodes(data=True):
            ntype = data.get("node_type", "")
            if ntype == "protein":
                # Show only residue name + ID (e.g. "ALA_42") for brevity
                parts = node.split("_")
                short = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else node
                protein_labels[node] = short
            elif ntype == "ligand":
                ligand_labels[node] = node

        # Draw protein labels — small, grey, to avoid overcrowding
        if protein_labels:
            nx.draw_networkx_labels(
                self.G, pos, labels=protein_labels,
                font_size=5, font_color="#333333",
                ax=ax, verticalalignment="bottom",
            )

        # Draw ligand labels — larger, bold, colored
        if ligand_labels:
            nx.draw_networkx_labels(
                self.G, pos, labels=ligand_labels,
                font_size=9, font_color="#8B0000",
                font_weight="bold", ax=ax,
            )

    # ── internal: build the legend ────────────────────────────────────────────

    def _build_legend(self) -> list:
        """
        Create a legend with:
            - Colored circles for node types
            - Styled lines for edge types
        """
        legend_elements = []

        # ── Node type legend ──────────────────────────────────────────────────
        legend_elements.append(mpatches.Patch(
            color=NODE_COLORS["protein"],
            label=f"Protein Residue (n={sum(1 for _,d in self.G.nodes(data=True) if d.get('node_type')=='protein')})"
        ))
        legend_elements.append(mpatches.Patch(
            color=NODE_COLORS["water"],
            label=f"Water Molecule (n={sum(1 for _,d in self.G.nodes(data=True) if d.get('node_type')=='water')})"
        ))
        legend_elements.append(mpatches.Patch(
            color=NODE_COLORS["ligand"],
            label=f"Ligand (n={sum(1 for _,d in self.G.nodes(data=True) if d.get('node_type')=='ligand')})"
        ))

        # ── Edge type legend ──────────────────────────────────────────────────
        for btype, style in EDGE_STYLES.items():
            ls = "solid" if style["style"] == "solid" else (0, (5, 5))
            legend_elements.append(Line2D(
                [0], [0],
                color     = style["color"],
                linewidth = style["width"] * 2,
                linestyle = ls,
                label     = btype.replace("-", "–").title() + " H-bond",
            ))

        return legend_elements

    # ── PUBLIC METHOD — draw and save the graph ───────────────────────────────

    def draw(self, title: str = "Protein-Water Interaction Network (PWIN)",
             output_path: str = None):
        """
        Render the PWIN graph and save it as a PNG file.

        Parameters
        ----------
        title       : str — figure title shown at the top of the image
        output_path : str — custom output path; defaults to output/pwin_graph.png
        """
        print("\n" + "="*60)
        print("  IITG-PWIN | Step 4: Visualizing PWIN Graph")
        print("="*60)

        if output_path is None:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            output_path = os.path.join(OUTPUT_DIR, "pwin_graph.png")

        # ── Set up figure ─────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        fig.patch.set_facecolor("#1A1A2E")   # Dark navy background
        ax.set_facecolor("#1A1A2E")
        ax.set_title(title, color="white", fontsize=16, fontweight="bold", pad=20)

        # ── Compute layout ────────────────────────────────────────────────────
        print("[Visualizer] Computing layout from 3D coordinates...")

        # Try coordinate-based layout (uses real atomic x, y positions)
        pos = _build_coordinate_layout(self.G)

        # Check if all nodes landed at (0,0) — fallback to spring layout
        unique_positions = set(pos.values())
        if len(unique_positions) <= 1:
            print("[Visualizer] No coordinates found — using spring layout")
            pos = nx.spring_layout(self.G, seed=42, k=0.3)

        # ── Draw edges by type ────────────────────────────────────────────────
        edge_partitions = _partition_edges(self.G)

        for btype, edge_list in edge_partitions.items():
            if not edge_list or btype == "unknown":
                continue

            style = EDGE_STYLES[btype]
            ls    = "solid" if style["style"] == "solid" else (0, (5, 5))

            nx.draw_networkx_edges(
                self.G, pos,
                edgelist  = edge_list,
                edge_color= style["color"],
                width     = style["width"],
                style     = ls,
                alpha     = 0.6,
                ax        = ax,
            )

        # Draw any unknown-type edges in a neutral style
        if edge_partitions.get("unknown"):
            nx.draw_networkx_edges(
                self.G, pos,
                edgelist  = edge_partitions["unknown"],
                edge_color= "#CCCCCC",
                width     = 0.5,
                alpha     = 0.4,
                ax        = ax,
            )

        # ── Draw nodes ────────────────────────────────────────────────────────
        node_colors, node_sizes = _get_node_visuals(self.G)

        nx.draw_networkx_nodes(
            self.G, pos,
            node_color = node_colors,
            node_size  = node_sizes,
            alpha      = 0.90,
            linewidths = 0.5,
            edgecolors = "white",
            ax         = ax,
        )

        # ── Draw labels ───────────────────────────────────────────────────────
        self._draw_labels(pos, ax)

        # ── Legend ────────────────────────────────────────────────────────────
        legend_elements = self._build_legend()
        legend = ax.legend(
            handles       = legend_elements,
            loc           = "upper right",
            framealpha    = 0.15,
            facecolor     = "#FFFFFF",
            edgecolor     = "#AAAAAA",
            fontsize      = 9,
            labelcolor    = "black",
        )

        # ── Stats box (bottom-left corner) ────────────────────────────────────
        n_nodes = self.G.number_of_nodes()
        n_edges = self.G.number_of_edges()
        stats_text = (
            f"Nodes : {n_nodes}\n"
            f"Edges : {n_edges}\n"
            f"Components: {nx.number_connected_components(self.G)}"
        )
        ax.text(
            0.01, 0.01, stats_text,
            transform   = ax.transAxes,
            fontsize    = 9,
            color       = "white",
            verticalalignment = "bottom",
            bbox        = dict(boxstyle="round,pad=0.4", facecolor="#333355",
                               alpha=0.7, edgecolor="white"),
        )

        ax.axis("off")

        # ── Save figure ───────────────────────────────────────────────────────
        plt.tight_layout()
        plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

        print(f"[Visualizer] Graph saved to: {output_path}")
        print("="*60 + "\n")

        return output_path
