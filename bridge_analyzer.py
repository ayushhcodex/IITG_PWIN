"""
bridge_analyzer.py — Water-Bridging Analysis for IITG-PWIN
===========================================================

Identifies and classifies water-mediated interactions:
    1. Exclusive Protein-Water (no ligand bonds)
    2. Exclusive Ligand-Water (no protein bonds)
    3. 1-Hop Bridges (Protein ↔ Water ↔ Ligand)
    4. 2-Hop Bridges (Protein ↔ Water₁ ↔ Water₂ ↔ Ligand)

Calculates the mutually exclusive count for these categories to prevent
double-counting.
"""

import os
import pandas as pd
import networkx as nx

from config import OUTPUT_DIR


class BridgeAnalyzer:
    def __init__(self, G: nx.Graph):
        """
        Parameters
        ----------
        G : nx.Graph — The built PWIN graph containing all nodes and edges.
        """
        self.G = G

    def analyze(self, output_dir: str = None) -> dict:
        """
        Perform the full bridge analysis to classify water molecules.

        Returns
        -------
        dict : stats and details regarding the water classification.
        """
        print("\n" + "="*60)
        print("  IITG-PWIN | Step 5: Bridge Analysis")
        print("="*60)

        # 1. Gather all waters and their connection types
        water_nodes = [n for n, d in self.G.nodes(data=True) if d.get("node_type") == "water"]
        
        p_bonded_waters = set()
        l_bonded_waters = set()
        
        # Track which protein/ligand each water binds for reporting
        water_to_proteins = {w: set() for w in water_nodes}
        water_to_ligands = {w: set() for w in water_nodes}

        for u, v, data in self.G.edges(data=True):
            type_u = self.G.nodes[u].get("node_type")
            type_v = self.G.nodes[v].get("node_type")
            
            # Check protein-water bonds
            if type_u == "protein" and type_v == "water":
                p_bonded_waters.add(v)
                water_to_proteins[v].add(u)
            elif type_v == "protein" and type_u == "water":
                p_bonded_waters.add(u)
                water_to_proteins[u].add(v)
                
            # Check ligand-water bonds
            if type_u == "ligand" and type_v == "water":
                l_bonded_waters.add(v)
                water_to_ligands[v].add(u)
            elif type_v == "ligand" and type_u == "water":
                l_bonded_waters.add(u)
                water_to_ligands[u].add(v)

        from collections import deque

        # 2. Multi-Source BFS to find shortest water paths from Proteins and Ligands
        protein_nodes = [n for n, d in self.G.nodes(data=True) if d.get("node_type") == "protein"]
        ligand_nodes = [n for n, d in self.G.nodes(data=True) if d.get("node_type") == "ligand"]

        def compute_water_distances(sources):
            dist = {}
            queue = deque()
            for s in sources:
                dist[s] = 0
                queue.append(s)
            while queue:
                u = queue.popleft()
                for v in self.G.neighbors(u):
                    if self.G.nodes[v].get("node_type") == "water" and v not in dist:
                        dist[v] = dist[u] + 1
                        queue.append(v)
            return dist

        dist_P = compute_water_distances(protein_nodes)
        dist_L = compute_water_distances(ligand_nodes)

        # 3. Classify Waters by N-Hop
        water_class = {}
        nhop_counts = {}  # e.g., {1: 10, 2: 5, 3: 2}
        exclusive_pw = set()
        exclusive_lw = set()

        # To keep track of old variables for backward compatibility if needed by exporters
        self.hop_sets = {}  # {1: set(), 2: set(), ...}

        for w in water_nodes:
            d_p = dist_P.get(w)
            d_l = dist_L.get(w)

            if d_p is not None and d_l is not None:
                hop = d_p + d_l - 1
                w_class = f"{hop}-Hop Bridge"
                water_class[w] = w_class
                nhop_counts[hop] = nhop_counts.get(hop, 0) + 1
                if hop not in self.hop_sets:
                    self.hop_sets[hop] = set()
                self.hop_sets[hop].add(w)
            elif d_p is not None:
                w_class = "Exclusive P-W"
                water_class[w] = w_class
                exclusive_pw.add(w)
            elif d_l is not None:
                w_class = "Exclusive L-W"
                water_class[w] = w_class
                exclusive_lw.add(w)
            else:
                if len(list(self.G.neighbors(w))) > 0:
                    w_class = "Bulk Water"
                else:
                    w_class = "Isolated"
                water_class[w] = w_class

        # Fallbacks for backwards compatibility (used by other modules temporarily)
        hop1_bridges = self.hop_sets.get(1, set())
        hop2_bridges = self.hop_sets.get(2, set())
        hop3_bridges = self.hop_sets.get(3, set())
        hop4_bridges = self.hop_sets.get(4, set())

        # 4. Build the summary stats dictionary
        n_protein_ligand = sum(1 for u, v, d in self.G.edges(data=True) if d.get("bond_type") == "protein-ligand")

        stats = {
            "n_exclusive_pw": len(exclusive_pw),
            "n_exclusive_lw": len(exclusive_lw),
            "n_protein_ligand": n_protein_ligand,
            "nhop_counts": nhop_counts,
        }
        # Inject old keys for legacy code compatibility
        stats["n_1hop_waters"] = len(hop1_bridges)
        stats["n_2hop_waters"] = len(hop2_bridges)
        stats["n_3hop_waters"] = len(hop3_bridges)
        stats["n_4hop_waters"] = len(hop4_bridges)
        stats["n_2hop_pairs"] = 0  # Deprecated but kept for safety

        print(f"  → Exclusive Protein-Water    : {stats['n_exclusive_pw']} waters")
        print(f"  → Exclusive Ligand-Water     : {stats['n_exclusive_lw']} waters")
        for hop in sorted(nhop_counts.keys()):
            print(f"  → {hop}-Hop Bridging Waters      : {nhop_counts[hop]} waters")
        print(f"  → Direct Protein-Ligand      : {stats['n_protein_ligand']} bonds")

        # 5. Generate Detailed Report (CSV)
        records = []
        for w in water_nodes:
            c = water_class[w]
            if c in ["Bulk Water", "Isolated"]:
                continue

            records.append({
                "water_label": w,
                "classification": c,
                "protein_partners": ";".join(sorted(list(water_to_proteins[w]))),
                "ligand_partners": ";".join(sorted(list(water_to_ligands[w]))),
                "n_protein_bonds": len(water_to_proteins[w]),
                "n_ligand_bonds": len(water_to_ligands[w])
            })

        df_report = pd.DataFrame(records)
        save_dir = output_dir if output_dir else OUTPUT_DIR
        os.makedirs(save_dir, exist_ok=True)
        report_path = os.path.join(save_dir, "bridge_analysis.csv")
        df_report.to_csv(report_path, index=False)
        print(f"  → Detailed report saved to   : {report_path}")

        # Save stats inside the class to be passed around
        self.stats = stats
        self.df_report = df_report
        self.hop1_bridges = hop1_bridges
        self.hop2_bridges = hop2_bridges
        self.hop3_bridges = hop3_bridges
        self.hop4_bridges = hop4_bridges

        print("="*60 + "\n")
        return {
            "stats": stats,
            "df_report": df_report,
            "hop1_bridges": hop1_bridges,
            "hop2_bridges": hop2_bridges,
            "hop3_bridges": hop3_bridges,
            "hop4_bridges": hop4_bridges,
            "hop_sets": self.hop_sets
        }
