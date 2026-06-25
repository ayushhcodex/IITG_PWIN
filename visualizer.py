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
    BRIDGE_CHART_COLORS,
    BRIDGE_CHART_SIZE,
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
        
        # Smart Node Sizing: Scale by degree centrality
        base_size = NODE_SIZES.get(ntype, 150)
        degree = G.degree(node)
        final_size = base_size + (degree * 30)
        node_size_list.append(final_size)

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

    def _draw_labels(self, pos: dict, ax: plt.Axes, G_draw: nx.Graph = None):
        """
        Draw labels only for protein and ligand nodes (skip water to reduce clutter).
        Water nodes are too numerous and small to label individually.
        """
        if G_draw is None:
            G_draw = self.G
            
        # Separate nodes by type
        protein_labels = {}
        ligand_labels  = {}

        for node, data in G_draw.nodes(data=True):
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

    def _build_legend(self, bridge_info: dict = None) -> list:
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

        if bridge_info is not None:
            hop_levels = [
                (1, "1-Hop", BRIDGE_CHART_COLORS.get("bridge_1hop", "#ff7f0e")),
                (2, "2-Hop", BRIDGE_CHART_COLORS.get("bridge_2hop", "#2ca02c")),
                (3, "3-Hop", BRIDGE_CHART_COLORS.get("bridge_3hop", "#e377c2")),
                (4, "4-Hop", BRIDGE_CHART_COLORS.get("bridge_4hop", "#8c564b")),
            ]
            for hop_num, hop_label, hop_color in hop_levels:
                nodes = bridge_info.get(f"hop{hop_num}_bridges", set())
                if len(nodes) > 0:
                    legend_elements.append(mpatches.Patch(
                        color=hop_color,
                        label=f"{hop_label} Bridging Water (n={len(nodes)})"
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
             output_path: str = None, bridge_info: dict = None,
             output_dir: str = None):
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
            save_dir = output_dir if output_dir else OUTPUT_DIR
            os.makedirs(save_dir, exist_ok=True)
            output_path = os.path.join(save_dir, "pwin_graph.png")

        # ── Set up figure ─────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        fig.patch.set_facecolor("#FFFFFF")   # White background
        ax.set_facecolor("#FFFFFF")
        ax.set_title(title, color="black", fontsize=16, fontweight="bold", pad=20)

        # ── Prune Network (3-hop radius) ──────────────────────────────────────
        print("[Visualizer] Pruning network to 3-hop radius around ligand...")
        ligand_nodes = [n for n, d in self.G.nodes(data=True) if d.get("node_type") == "ligand"]
        
        if ligand_nodes:
            keep_nodes = set(ligand_nodes)
            current_layer = set(ligand_nodes)
            for _ in range(3):
                next_layer = set()
                for node in current_layer:
                    next_layer.update(self.G.neighbors(node))
                keep_nodes.update(next_layer)
                current_layer = next_layer
                
            G_draw = self.G.subgraph(keep_nodes)
        else:
            # If no ligand, just drop completely disconnected nodes
            keep_nodes = [n for n, d in self.G.degree() if d > 0]
            G_draw = self.G.subgraph(keep_nodes)

        # ── Compute layout ────────────────────────────────────────────────────
        print("[Visualizer] Computing layout from 3D coordinates...")

        # Try coordinate-based layout (uses real atomic x, y positions)
        pos = _build_coordinate_layout(G_draw)

        # Check if all nodes landed at (0,0) — fallback to spring layout
        unique_positions = set(pos.values())
        if len(unique_positions) <= 1:
            print("[Visualizer] No coordinates found — using spring layout")
            pos = nx.spring_layout(G_draw, seed=42, k=0.3)

        # ── Draw edges by type ────────────────────────────────────────────────
        edge_partitions = _partition_edges(G_draw)

        for btype, edge_list in edge_partitions.items():
            if not edge_list or btype == "unknown":
                continue

            style = EDGE_STYLES[btype]
            ls    = "solid" if style["style"] == "solid" else (0, (5, 5))
            
            # Edge Weighting: Thicker for strong/short bonds, thinner for long bonds
            widths = []
            for u, v in edge_list:
                dist = G_draw[u][v].get("distance_A", 3.0)
                w = style["width"]
                if dist < 2.8:
                    w *= 1.5
                elif dist > 3.2:
                    w *= 0.6
                widths.append(w)

            nx.draw_networkx_edges(
                G_draw, pos,
                edgelist  = edge_list,
                edge_color= style["color"],
                width     = widths,
                style     = ls,
                alpha     = 0.6,
                ax        = ax,
            )

        # Draw any unknown-type edges in a neutral style
        if edge_partitions.get("unknown"):
            widths = []
            for u, v in edge_partitions["unknown"]:
                dist = G_draw[u][v].get("distance_A", 3.0)
                w = 0.5
                if dist < 2.8:
                    w *= 1.5
                elif dist > 3.2:
                    w *= 0.6
                widths.append(w)
                
            nx.draw_networkx_edges(
                G_draw, pos,
                edgelist  = edge_partitions["unknown"],
                edge_color= "#CCCCCC",
                width     = widths,
                alpha     = 0.4,
                ax        = ax,
            )

        # ── Draw nodes ────────────────────────────────────────────────────────
        node_colors, node_sizes = _get_node_visuals(G_draw)

        nx.draw_networkx_nodes(
            G_draw, pos,
            node_color = node_colors,
            node_size  = node_sizes,
            alpha      = 0.90,
            linewidths = 0.5,
            edgecolors = "white",
            ax         = ax,
        )

        # ── Highlight Bridging Waters ─────────────────────────────────────────
        if bridge_info is not None:
            hop1 = bridge_info.get("hop1_bridges", set())
            hop2 = bridge_info.get("hop2_bridges", set())
            
            # Only highlight waters that are actually in the pruned graph
            hop1 = hop1.intersection(G_draw.nodes())
            hop2 = hop2.intersection(G_draw.nodes())
            # Highlight N-hop Bridges using Color + Size Scaling
            bridge_sizes = {
                1: {"nodes": bridge_info.get("hop1_bridges", set()), "color": BRIDGE_CHART_COLORS.get("bridge_1hop", "#ff7f0e"), "size": 250},
                2: {"nodes": bridge_info.get("hop2_bridges", set()), "color": BRIDGE_CHART_COLORS.get("bridge_2hop", "#2ca02c"), "size": 180},
                3: {"nodes": bridge_info.get("hop3_bridges", set()), "color": BRIDGE_CHART_COLORS.get("bridge_3hop", "#e377c2"), "size": 120},
                4: {"nodes": bridge_info.get("hop4_bridges", set()), "color": BRIDGE_CHART_COLORS.get("bridge_4hop", "#8c564b"), "size": 80},
            }
            
            # Draw larger nodes (smaller hops) first so they sit underneath smaller ones if they overlap?
            # Actually, closer waters should probably be drawn on top so they are not obscured.
            # So we draw hop 4, 3, 2, 1.
            for hop_level in sorted(bridge_sizes.keys(), reverse=True):
                conf = bridge_sizes[hop_level]
                nodes = conf["nodes"].intersection(G_draw.nodes())
                if nodes:
                    nx.draw_networkx_nodes(
                        G_draw, pos,
                        nodelist=list(nodes),
                        node_color=conf["color"],
                        node_size=conf["size"],
                        edgecolors="white",
                        linewidths=1.0,
                        ax=ax
                    )
            
            # Highlight edges connected to 1-hop waters
            hop1 = bridge_sizes[1]["nodes"].intersection(G_draw.nodes())
            if hop1:
                hop1_edges = [
                    (u, v) for u, v in G_draw.edges()
                    if u in hop1 or v in hop1
                ]
                if hop1_edges:
                    nx.draw_networkx_edges(
                        self.G, pos,
                        edgelist=hop1_edges,
                        edge_color=BRIDGE_CHART_COLORS["bridge_1hop"],
                        width=2.5,
                        alpha=0.9,
                        ax=ax
                    )

        # ── Draw labels ───────────────────────────────────────────────────────
        self._draw_labels(pos, ax, G_draw)

        # ── Legend ────────────────────────────────────────────────────────────
        legend_elements = self._build_legend(bridge_info)
        legend = ax.legend(
            handles       = legend_elements,
            loc           = "lower center",
            bbox_to_anchor= (0.5, -0.05),
            ncol          = 4,
            framealpha    = 0.9,
            facecolor     = "#FFFFFF",
            edgecolor     = "#AAAAAA",
            fontsize      = 10,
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
        
        if bridge_info is not None:
            stats = bridge_info.get("stats", {})
            stats_text += (
                f"\n─────────────────\n"
                f"Exclusive P–W : {stats.get('n_exclusive_pw', 0)}\n"
                f"Exclusive L–W : {stats.get('n_exclusive_lw', 0)}\n"
                f"1-Hop Bridges : {stats.get('n_1hop_waters', 0)}\n"
                f"2-Hop Bridges : {stats.get('n_2hop_waters', 0)}"
            )

        ax.text(
            0.01, 0.01, stats_text,
            transform   = ax.transAxes,
            fontsize    = 9,
            color       = "black",
            verticalalignment = "bottom",
            bbox        = dict(boxstyle="round,pad=0.4", facecolor="#F8F9F9",
                               alpha=0.9, edgecolor="#AAAAAA"),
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

    # ── PUBLIC METHOD — draw bond classification chart ────────────────────────

    def draw_bond_classification_chart(self, bridge_stats: dict, title: str, output_path: str = None, output_dir: str = None):
        """
        Render a publication-ready academic bar chart of water classifications.
        """
        print("[Visualizer] Drawing Bond Classification Bar Chart...")
        
        if output_path is None:
            save_dir = output_dir if output_dir else OUTPUT_DIR
            os.makedirs(save_dir, exist_ok=True)
            output_path = os.path.join(save_dir, "bond_classification.png")

        # Academic style
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=BRIDGE_CHART_SIZE)
        
        # Categories and data
        categories = ["Exclusive\nProtein–Water", "Exclusive\nLigand–Water", "Bridging\nWaters", "Direct\nProtein–Ligand"]
        
        excl_pw = bridge_stats.get("n_exclusive_pw", 0)
        excl_lw = bridge_stats.get("n_exclusive_lw", 0)
        prot_lig = bridge_stats.get("n_protein_ligand", 0)
        nhop_counts = bridge_stats.get("nhop_counts", {})
        
        # Fallback to old keys if nhop_counts is empty (legacy support)
        if not nhop_counts:
            if bridge_stats.get("n_1hop_waters", 0) > 0:
                nhop_counts[1] = bridge_stats["n_1hop_waters"]
            if bridge_stats.get("n_2hop_waters", 0) > 0:
                nhop_counts[2] = bridge_stats["n_2hop_waters"]
        
        # X positions
        x = np.arange(len(categories))
        width = 0.6
        
        # Draw bars
        bars_pw = ax.bar(x[0], excl_pw, width, color=BRIDGE_CHART_COLORS["exclusive_pw"], edgecolor='black', zorder=3)
        bars_lw = ax.bar(x[1], excl_lw, width, color=BRIDGE_CHART_COLORS["exclusive_lw"], edgecolor='black', zorder=3)
        
        # Stack N-hops
        bottom = 0
        hop_bars = []
        total_bridge = 0
        
        import matplotlib.cm as cm
        # We'll use a colormap for hops >= 3
        try:
            cmap = cm.get_cmap("YlOrBr")
        except AttributeError:
            # Fallback for newer matplotlib versions
            cmap = matplotlib.colormaps["YlOrBr"]
            
        max_hop = max(nhop_counts.keys()) if nhop_counts else 1
        
        for hop in sorted(nhop_counts.keys()):
            count = nhop_counts[hop]
            if count == 0: continue
            
            if hop == 1:
                color = BRIDGE_CHART_COLORS.get("bridge_1hop", "#ff7f0e")
            elif hop == 2:
                color = BRIDGE_CHART_COLORS.get("bridge_2hop", "#2ca02c")
            elif hop == 3:
                color = BRIDGE_CHART_COLORS.get("bridge_3hop", "#e377c2")
            elif hop == 4:
                color = BRIDGE_CHART_COLORS.get("bridge_4hop", "#8c564b")
            else:
                # Dynamic color for 5+ hop
                intensity = min(1.0, 0.4 + (hop / (max_hop + 2)) * 0.6)
                color = cmap(intensity)
                
            b = ax.bar(x[2], count, width, bottom=bottom, color=color, edgecolor='black', zorder=3, label=f"{hop}-Hop")
            hop_bars.append(b)
            bottom += count
            total_bridge += count
        
        bar_pl = ax.bar(x[3], prot_lig, width, color=BRIDGE_CHART_COLORS["protein_ligand"], edgecolor='black', zorder=3)

        # Add values on top of bars
        def add_labels(bars, offset=0):
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.annotate(f'{int(height)}',
                                xy=(bar.get_x() + bar.get_width() / 2, bar.get_y() + height / 2 + offset),
                                xytext=(0, 0),  # 0 points vertical offset
                                textcoords="offset points",
                                ha='center', va='center', fontweight='bold', color='white' if height > max(excl_pw, excl_lw)*0.1 else 'black')

        add_labels(bars_pw)
        add_labels(bars_lw)
        for hb in hop_bars:
            add_labels(hb)
        add_labels(bar_pl)
        
        # Add a total label for the stacked bar if there is anything
        if total_bridge > 0:
            ax.annotate(f'Total: {int(total_bridge)}' if len(hop_bars) > 1 else f'{int(total_bridge)}',
                        xy=(x[2], total_bridge),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')


        # Styling
        ax.set_ylabel("Number of Unique Water Molecules", fontsize=12, fontweight='bold')
        ax.set_title("Water-Mediated Bond Classification\n" + title, fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=11)
        
        # Tufte-like academic styling: remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

        if total_bridge > 0:
            ax.legend(loc="upper right", frameon=False)

        plt.tight_layout()
        plt.savefig(output_path, dpi=FIGURE_DPI)
        plt.close(fig)
        
        print(f"[Visualizer] Bar chart saved to: {output_path}")
        return output_path

    # ── PUBLIC METHOD — draw 1-hop subgraph ───────────────────────────────────

    def draw_1hop_subgraph(self, bridge_info: dict, title: str, output_path: str = None, output_dir: str = None):
        """
        Render a focused subgraph containing ONLY 1-hop waters and their 
        direct protein/ligand partners, clearly labeled.
        """
        hop1_waters = bridge_info.get("hop1_bridges", set())
        if not hop1_waters:
            print("[Visualizer] No 1-hop bridges to draw in subgraph.")
            return None
            
        print("[Visualizer] Drawing 1-Hop Subgraph...")
        
        if output_path is None:
            save_dir = output_dir if output_dir else OUTPUT_DIR
            os.makedirs(save_dir, exist_ok=True)
            output_path = os.path.join(save_dir, "1hop_network.png")
            
        # Collect nodes for subgraph
        subgraph_nodes = set(hop1_waters)
        for w in hop1_waters:
            for neighbor in self.G.neighbors(w):
                if self.G.nodes[neighbor].get("node_type") in ["protein", "ligand"]:
                    subgraph_nodes.add(neighbor)
                    
        # Create subgraph
        H = self.G.subgraph(subgraph_nodes)
        
        # Setup plot with a clean white academic background
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        ax.set_title("1-Hop Bridging Network\n" + title, fontsize=14, fontweight="bold", pad=20)
        
        # Use spring layout because coordinate layout might separate distant components too much
        pos = nx.spring_layout(H, seed=42, k=0.8)
        
        # Separate water edges from direct protein-ligand edges
        water_edges = [(u, v) for u, v, d in H.edges(data=True) if d.get("bond_type") != "protein-ligand"]
        pl_edges = [(u, v) for u, v, d in H.edges(data=True) if d.get("bond_type") == "protein-ligand"]
        
        # Draw water edges uniformly thick and orange to highlight the network
        nx.draw_networkx_edges(
            H, pos,
            edgelist=water_edges,
            edge_color=BRIDGE_CHART_COLORS["bridge_1hop"],
            width=2.5,
            alpha=0.8,
            ax=ax
        )
        
        # Draw protein-ligand edges differently (dashed purple)
        if pl_edges:
            nx.draw_networkx_edges(
                H, pos,
                edgelist=pl_edges,
                edge_color=BRIDGE_CHART_COLORS.get("protein_ligand", "#9467bd"),
                width=2.0,
                style="dashed",
                alpha=0.6,
                ax=ax
            )
        
        # Get node visuals but scale them up for the zoomed view
        node_colors, node_sizes = _get_node_visuals(H)
        scaled_sizes = [s * 2.5 for s in node_sizes]
        
        # Color 1-hop waters solid orange
        final_colors = []
        for n, c in zip(H.nodes(), node_colors):
            if n in hop1_waters:
                final_colors.append(BRIDGE_CHART_COLORS["bridge_1hop"])
            else:
                final_colors.append(c)
        
        nx.draw_networkx_nodes(
            H, pos,
            node_color=final_colors,
            node_size=scaled_sizes,
            edgecolors="#333333",
            linewidths=1.0,
            ax=ax
        )
        
        # Generate clean labels for all nodes in the subgraph
        labels = {}
        for node, data in H.nodes(data=True):
            ntype = data.get("node_type", "")
            if ntype == "protein":
                parts = node.split("_")
                labels[node] = f"{parts[0]}_{parts[1]}"
            else:
                labels[node] = node
                
        # Draw labels with high contrast
        nx.draw_networkx_labels(
            H, pos,
            labels=labels,
            font_size=9,
            font_color="black",
            font_weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=0.5),
            ax=ax
        )
        
        # ── Add Legend ────────────────────────────────────────────────────────
        legend_elements = [
            mpatches.Patch(color=NODE_COLORS["protein"], label="Protein Residue"),
            mpatches.Patch(color=BRIDGE_CHART_COLORS["bridge_1hop"], label="1-Hop Bridging Water"),
            mpatches.Patch(color=NODE_COLORS["ligand"], label="Ligand"),
            Line2D([0], [0], color=BRIDGE_CHART_COLORS.get("protein_ligand", "#9467bd"), linestyle="--", linewidth=2.0, label="Direct Protein-Ligand")
        ]
        
        ax.legend(
            handles=legend_elements,
            loc="upper right",
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CCCCCC",
            fontsize=10,
            title="Node Legend",
            title_fontsize=11
        )
        
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        
        print(f"[Visualizer] 1-Hop subgraph saved to: {output_path}")
        return output_path
