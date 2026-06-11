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

    def analyze(self) -> dict:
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

        # 2. Identify 1-Hop Bridges
        # Waters that have AT LEAST ONE protein bond AND AT LEAST ONE ligand bond
        hop1_bridges = p_bonded_waters & l_bonded_waters

        # 3. Identify Candidate Exclusive Waters
        # Initial candidates: waters with only one type of bond
        candidate_excl_pw = p_bonded_waters - hop1_bridges
        candidate_excl_lw = l_bonded_waters - hop1_bridges

        # 4. Identify 2-Hop Bridges
        # We need to find water-water edges where one water is in candidate_excl_pw
        # and the other is in candidate_excl_lw.
        hop2_bridges = set()
        hop2_bridge_pairs = []

        for u, v, data in self.G.edges(data=True):
            if data.get("bond_type") == "water-water":
                if (u in candidate_excl_pw and v in candidate_excl_lw) or \
                   (v in candidate_excl_pw and u in candidate_excl_lw):
                    hop2_bridges.add(u)
                    hop2_bridges.add(v)
                    hop2_bridge_pairs.append((u, v))

        # 5. Finalize Exclusive Waters
        # Remove waters that participate in a 2-hop bridge from the exclusive lists
        exclusive_pw = candidate_excl_pw - hop2_bridges
        exclusive_lw = candidate_excl_lw - hop2_bridges

        # 6. Build the summary stats dictionary
        # We count the number of UNIQUE water molecules in each category.
        # Note: 2-Hop bridges involve two water molecules per bridge. We can report the count 
        # of water molecules involved in 2-hop bridges, or the number of bridge pairs.
        # Let's count unique water molecules for the chart to maintain consistency.
        stats = {
            "n_exclusive_pw": len(exclusive_pw),
            "n_exclusive_lw": len(exclusive_lw),
            "n_1hop_waters": len(hop1_bridges),
            "n_2hop_waters": len(hop2_bridges),
            "n_2hop_pairs": len(hop2_bridge_pairs),
        }

        print(f"  → Exclusive Protein-Water    : {stats['n_exclusive_pw']} waters")
        print(f"  → Exclusive Ligand-Water     : {stats['n_exclusive_lw']} waters")
        print(f"  → 1-Hop Bridging Waters      : {stats['n_1hop_waters']} waters")
        print(f"  → 2-Hop Bridging Waters      : {stats['n_2hop_waters']} waters ({stats['n_2hop_pairs']} pairs)")

        # 7. Generate Detailed Report (CSV)
        records = []
        for w in water_nodes:
            # Determine classification
            if w in hop1_bridges:
                w_class = "1-Hop Bridge"
            elif w in hop2_bridges:
                w_class = "2-Hop Bridge"
            elif w in exclusive_pw:
                w_class = "Exclusive P-W"
            elif w in exclusive_lw:
                w_class = "Exclusive L-W"
            else:
                # Water has no bonds to protein or ligand, or was purely water-water (solvent bulk)
                if len(list(self.G.neighbors(w))) > 0:
                    w_class = "Bulk Water"
                else:
                    w_class = "Isolated"

            # Only report waters that have at least some relevance (ignore pure bulk/isolated if desired, 
            # but let's include all for completeness)
            if w_class in ["Bulk Water", "Isolated"]:
                continue

            records.append({
                "water_label": w,
                "classification": w_class,
                "protein_partners": ";".join(sorted(list(water_to_proteins[w]))),
                "ligand_partners": ";".join(sorted(list(water_to_ligands[w]))),
                "n_protein_bonds": len(water_to_proteins[w]),
                "n_ligand_bonds": len(water_to_ligands[w])
            })

        df_report = pd.DataFrame(records)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        report_path = os.path.join(OUTPUT_DIR, "bridge_analysis.csv")
        df_report.to_csv(report_path, index=False)
        print(f"  → Detailed report saved to   : {report_path}")

        # Save stats inside the class to be passed around
        self.stats = stats
        self.df_report = df_report
        self.hop1_bridges = hop1_bridges
        self.hop2_bridges = hop2_bridges

        print("="*60 + "\n")
        return {
            "stats": stats,
            "df_report": df_report,
            "hop1_bridges": hop1_bridges,
            "hop2_bridges": hop2_bridges
        }
