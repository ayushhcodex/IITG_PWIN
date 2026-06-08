"""
graph_builder.py — PWIN Graph Constructor for IITG-PWIN
========================================================

This module converts the parsed atomic DataFrames and detected hydrogen-bond
edges into a NetworkX Graph (the Protein-Water Interaction Network — PWIN).

Node types:
    • Protein residues  (one node per residue, not per atom)
    • Water molecules   (one node per water oxygen)
    • Ligand residues   (one node per ligand residue)

Edge type:
    • Hydrogen bonds (with distance, angle, bond_type as edge attributes)

The graph object is returned for further analysis (centrality, clustering,
allosteric site detection in later phases) and for visualization.
"""

import numpy as np
import pandas as pd
import networkx as nx

from config import NODE_COLORS


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — compute the Cα position (or centroid) for each residue
#          This gives each residue node a spatial coordinate for layout
# ─────────────────────────────────────────────────────────────────────────────

def _residue_centroids(protein_df: pd.DataFrame) -> dict:
    """
    Compute the centroid (mean x, y, z) of all heavy atoms in each residue.
    Falls back to CA position if available, otherwise uses the mean of all atoms.

    Returns
    -------
    dict : { node_label -> (x, y, z) }
    """
    centroids = {}

    # Group atoms by their unique residue node label
    for label, group in protein_df.groupby("node_label"):
        # Try to use the alpha-carbon (CA) as a representative point
        ca_atoms = group[group["atom_name"] == "CA"]

        if not ca_atoms.empty:
            row = ca_atoms.iloc[0]
            centroids[label] = (row["x"], row["y"], row["z"])
        else:
            # Use the centroid of all atoms in the residue
            centroids[label] = (
                group["x"].mean(),
                group["y"].mean(),
                group["z"].mean(),
            )

    return centroids


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS — GraphBuilder
# ─────────────────────────────────────────────────────────────────────────────

class GraphBuilder:
    """
    Builds a NetworkX Graph representing the Protein-Water Interaction Network.

    Usage:
        builder = GraphBuilder(protein_df, water_df, ligand_df, edges_df)
        G = builder.build()
    """

    def __init__(
        self,
        protein_df: pd.DataFrame,
        water_df:   pd.DataFrame,
        ligand_df:  pd.DataFrame,
        edges_df:   pd.DataFrame,
    ):
        """
        Parameters
        ----------
        protein_df : DataFrame of protein heavy atoms (from PDBParser)
        water_df   : DataFrame of water oxygens      (from PDBParser)
        ligand_df  : DataFrame of ligand atoms        (from PDBParser)
        edges_df   : DataFrame of detected H-bonds    (from HBondDetector)
        """
        self.protein_df = protein_df
        self.water_df   = water_df
        self.ligand_df  = ligand_df
        self.edges_df   = edges_df

        # The graph will be stored here after calling .build()
        self.G = None

    # ── internal: add protein residue nodes ──────────────────────────────────

    def _add_protein_nodes(self):
        """
        Add one node per unique protein residue.

        Node attributes:
            node_type   : "protein"
            residue_name: 3-letter amino acid code (e.g. "ALA")
            residue_id  : sequence number
            chain_id    : chain identifier
            x, y, z     : Cα or centroid coordinates (for layout)
            color       : from config.NODE_COLORS
        """
        # Compute spatial coordinates for each residue
        centroids = _residue_centroids(self.protein_df)

        # Get one representative row per residue (for metadata)
        residue_meta = (
            self.protein_df
            .drop_duplicates(subset=["node_label"])
            [["node_label", "residue_name", "residue_id", "chain_id"]]
        )

        count = 0
        for _, row in residue_meta.iterrows():
            label = row["node_label"]
            x, y, z = centroids.get(label, (0.0, 0.0, 0.0))

            self.G.add_node(
                label,
                node_type    = "protein",
                residue_name = row["residue_name"],
                residue_id   = int(row["residue_id"]),
                chain_id     = row["chain_id"],
                x=x, y=y, z=z,
                color = NODE_COLORS["protein"],
            )
            count += 1

        print(f"  → {count} protein residue nodes added")

    # ── internal: add water nodes ─────────────────────────────────────────────

    def _add_water_nodes(self):
        """
        Add one node per water molecule (already one row per water in water_df).

        Node attributes:
            node_type   : "water"
            residue_id  : water residue number
            x, y, z     : oxygen coordinates
            color       : cyan (from config)
        """
        count = 0
        for _, row in self.water_df.iterrows():
            label = row["node_label"]

            self.G.add_node(
                label,
                node_type  = "water",
                residue_id = int(row["residue_id"]),
                chain_id   = row["chain_id"],
                x = float(row["x"]),
                y = float(row["y"]),
                z = float(row["z"]),
                color = NODE_COLORS["water"],
            )
            count += 1

        print(f"  → {count} water molecule nodes added")

    # ── internal: add ligand nodes ────────────────────────────────────────────

    def _add_ligand_nodes(self):
        """
        Add one node per unique ligand residue (collapsed from atoms).

        Node attributes:
            node_type   : "ligand"
            residue_name: ligand 3-letter code
            residue_id  : ligand residue number
            x, y, z     : centroid of all ligand atoms
            color       : red/orange (from config)
        """
        if self.ligand_df.empty:
            print("  → No ligand nodes to add")
            return

        # Collapse to one node per unique ligand residue
        lig_grouped = self.ligand_df.groupby("node_label")

        count = 0
        for label, group in lig_grouped:
            # Use centroid of all ligand atoms
            x = float(group["x"].mean())
            y = float(group["y"].mean())
            z = float(group["z"].mean())

            first = group.iloc[0]

            self.G.add_node(
                label,
                node_type    = "ligand",
                residue_name = first["residue_name"],
                residue_id   = int(first["residue_id"]),
                chain_id     = first["chain_id"],
                x=x, y=y, z=z,
                color = NODE_COLORS["ligand"],
            )
            count += 1

        print(f"  → {count} ligand residue nodes added")

    # ── internal: add H-bond edges ────────────────────────────────────────────

    def _add_edges(self):
        """
        Add one edge per detected hydrogen bond (from edges_df).

        Edge attributes:
            distance_A : donor–acceptor distance in Å
            angle_deg  : D–H–A angle in degrees (NaN if not available)
            bond_type  : 'protein-water', 'water-water', or 'ligand-water'
        """
        if self.edges_df.empty:
            print("  → No edges to add (no H-bonds detected)")
            return

        count        = 0
        skipped      = 0

        for _, row in self.edges_df.iterrows():
            donor_lbl    = row["donor_label"]
            acceptor_lbl = row["acceptor_label"]

            # Only add the edge if BOTH nodes exist in the graph
            # (some edge entries may reference atoms filtered earlier)
            if donor_lbl in self.G.nodes and acceptor_lbl in self.G.nodes:
                self.G.add_edge(
                    donor_lbl,
                    acceptor_lbl,
                    distance_A = float(row["distance_A"]),
                    angle_deg  = row["angle_deg"],   # may be NaN
                    bond_type  = row["bond_type"],
                )
                count += 1
            else:
                skipped += 1

        print(f"  → {count} H-bond edges added ({skipped} skipped — missing nodes)")

    # ── PUBLIC METHOD — build the full graph ──────────────────────────────────

    def build(self) -> nx.Graph:
        """
        Construct the full PWIN graph:
            1. Create an empty undirected graph
            2. Add protein residue nodes
            3. Add water molecule nodes
            4. Add ligand nodes
            5. Add hydrogen-bond edges

        Returns
        -------
        nx.Graph : The complete Protein-Water Interaction Network
        """
        print("\n" + "="*60)
        print("  IITG-PWIN | Step 3: Building PWIN Graph")
        print("="*60)

        # Create an empty undirected graph
        # Store the PDB source as a graph-level attribute for provenance
        self.G = nx.Graph(name="PWIN — Protein-Water Interaction Network")

        # Add all three node types
        self._add_protein_nodes()
        self._add_water_nodes()
        self._add_ligand_nodes()

        # Add all H-bond edges
        self._add_edges()

        # ── Print graph summary ───────────────────────────────────────────────
        n_nodes    = self.G.number_of_nodes()
        n_edges    = self.G.number_of_edges()
        n_protein  = sum(1 for _, d in self.G.nodes(data=True) if d.get("node_type") == "protein")
        n_water    = sum(1 for _, d in self.G.nodes(data=True) if d.get("node_type") == "water")
        n_ligand   = sum(1 for _, d in self.G.nodes(data=True) if d.get("node_type") == "ligand")

        # Connected components tells us how well-connected the water network is
        n_components = nx.number_connected_components(self.G)

        print(f"\n[GraphBuilder] PWIN Summary:")
        print(f"  Total nodes : {n_nodes}")
        print(f"    Protein   : {n_protein}")
        print(f"    Water     : {n_water}")
        print(f"    Ligand    : {n_ligand}")
        print(f"  Total edges : {n_edges}")
        print(f"  Connected components : {n_components}")
        print("="*60 + "\n")

        return self.G
