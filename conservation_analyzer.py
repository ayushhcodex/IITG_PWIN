"""
conservation_analyzer.py — Water Conservation Analysis for IITG-PWIN
=====================================================================

Compares water positions across structurally aligned PDB structures to
identify conserved water molecules and conserved water-mediated bridges.

Algorithm:
    1. Take water coordinates from the Reference structure.
    2. For each Target structure (already aligned), build a KD-tree of
       its water positions and query against the Reference waters.
    3. A water is "spatially conserved" if there exists a water in the
       Target within CONSERVATION_WATER_CUTOFF Å.
    4. A bridge is "conserved" if the spatially matched water in the
       Target also bridges the same (or equivalent) protein residues
       and/or ligand.

Outputs:
    - bridge_conservation_report.csv  (detailed per-water report)
    - Returns a dict of conserved water info for PyMOL export
"""

import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import CONSERVATION_WATER_CUTOFF, CONSERVATION_OUTPUT_DIR


class ConservationAnalyzer:
    """
    Identifies conserved waters and bridges across multiple aligned structures.

    Usage:
        analyzer = ConservationAnalyzer(results_by_pdb)
        conservation = analyzer.analyze()
    """

    def __init__(self, results_by_pdb: dict):
        """
        Parameters
        ----------
        results_by_pdb : dict
            Keyed by PDB name (str). Each value is a dict with:
                'water_df'    : pd.DataFrame  (water oxygens with x, y, z)
                'bridge_info' : dict from BridgeAnalyzer.analyze()
                'edges_df'    : pd.DataFrame  (all H-bond edges)
                'pdb_path'    : str           (path to the aligned PDB file)
        """
        self.results_by_pdb = results_by_pdb
        self.pdb_names = list(results_by_pdb.keys())
        self.reference = self.pdb_names[0]
        self.targets = self.pdb_names[1:]

    # ── internal: extract water coordinates as a numpy array ─────────────────

    def _water_coords(self, pdb_name: str) -> np.ndarray:
        """Return Nx3 array of water oxygen positions for a given PDB."""
        wdf = self.results_by_pdb[pdb_name]["water_df"]
        if wdf.empty:
            return np.empty((0, 3))
        return wdf[["x", "y", "z"]].values.astype(float)

    def _water_labels(self, pdb_name: str) -> list:
        """Return list of water node_labels for a given PDB."""
        wdf = self.results_by_pdb[pdb_name]["water_df"]
        if wdf.empty:
            return []
        return wdf["node_label"].tolist()

    # ── internal: get bridge classification for a water ──────────────────────

    def _get_classification(self, pdb_name: str, water_label: str) -> str:
        """
        Look up the bridge classification for a specific water in a given PDB.
        Returns one of: '1-Hop Bridge', '2-Hop Bridge', 'Exclusive P-W',
        'Exclusive L-W', or 'None'.
        """
        bridge_info = self.results_by_pdb[pdb_name]["bridge_info"]
        if water_label in bridge_info.get("hop1_bridges", set()):
            return "1-Hop Bridge"
        if water_label in bridge_info.get("hop2_bridges", set()):
            return "2-Hop Bridge"
        # Check from the detailed report
        df_report = bridge_info.get("df_report", pd.DataFrame())
        if not df_report.empty:
            match = df_report[df_report["water_label"] == water_label]
            if not match.empty:
                return match.iloc[0]["classification"]
        return "None"

    # ── internal: get interaction partners for a water ────────────────────────

    def _get_partners(self, pdb_name: str, water_label: str) -> dict:
        """
        Find the protein and ligand partners for a water from the edges DataFrame.

        Returns
        -------
        dict with keys 'protein_partners' and 'ligand_partners' (sets of labels)
        """
        edges_df = self.results_by_pdb[pdb_name]["edges_df"]
        bridge_info = self.results_by_pdb[pdb_name]["bridge_info"]
        df_report = bridge_info.get("df_report", pd.DataFrame())

        protein_partners = set()
        ligand_partners = set()

        if not df_report.empty:
            match = df_report[df_report["water_label"] == water_label]
            if not match.empty:
                row = match.iloc[0]
                pp = str(row.get("protein_partners", ""))
                lp = str(row.get("ligand_partners", ""))
                if pp and pp != "nan":
                    protein_partners = set(pp.split(";"))
                if lp and lp != "nan":
                    ligand_partners = set(lp.split(";"))

        return {
            "protein_partners": protein_partners,
            "ligand_partners": ligand_partners,
        }

    # ── internal: strip chain info for cross-PDB residue comparison ──────────

    @staticmethod
    def _normalize_residue_label(label: str) -> str:
        """
        Normalize a residue label for cross-PDB comparison.
        'ALA_42_A' → 'ALA_42' (drop the chain ID since chains may differ).
        """
        parts = label.split("_")
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
        return label

    # ── PUBLIC METHOD — run conservation analysis ────────────────────────────

    def analyze(self) -> dict:
        """
        Run the full conservation analysis.

        Returns
        -------
        dict with:
            'conserved_waters'   : list of dicts describing each conserved water
            'conservation_df'    : pd.DataFrame (the full report)
            'summary'            : dict of summary stats
        """
        print("\n" + "=" * 60)
        print("  IITG-PWIN | Conservation Analysis")
        print("=" * 60)
        print(f"  Reference structure : {self.reference}")
        print(f"  Target structures   : {', '.join(self.targets)}")
        print(f"  Spatial cutoff      : {CONSERVATION_WATER_CUTOFF} Å")

        ref_coords = self._water_coords(self.reference)
        ref_labels = self._water_labels(self.reference)

        if len(ref_coords) == 0:
            print("  [!] Reference structure has no waters. Aborting.")
            return {"conserved_waters": [], "conservation_df": pd.DataFrame(), "summary": {}}

        # For each reference water, track which targets also have a water nearby
        # conservation_map[ref_idx] -> { target_name: (target_label, distance) }
        conservation_map = {i: {} for i in range(len(ref_labels))}

        for target_name in self.targets:
            tgt_coords = self._water_coords(target_name)
            tgt_labels = self._water_labels(target_name)

            if len(tgt_coords) == 0:
                print(f"  [!] Target '{target_name}' has no waters — skipping.")
                continue

            # Build KD-tree on the target waters
            tree = cKDTree(tgt_coords)

            # Query each reference water against the target
            for i, ref_coord in enumerate(ref_coords):
                distances, indices = tree.query(ref_coord, k=1)
                if distances <= CONSERVATION_WATER_CUTOFF:
                    matched_label = tgt_labels[indices]
                    conservation_map[i][target_name] = (matched_label, float(distances))

        # ── Build the report ──────────────────────────────────────────────────
        records = []
        conserved_waters = []

        n_total = len(self.pdb_names)

        for i, ref_label in enumerate(ref_labels):
            ref_class = self._get_classification(self.reference, ref_label)
            ref_partners = self._get_partners(self.reference, ref_label)

            # Count how many structures this water appears in (including reference)
            found_in = [self.reference]
            matched_labels = {self.reference: ref_label}
            matched_distances = {self.reference: 0.0}

            # Partner conservation tracking
            conserved_protein_partners = set()
            conserved_ligand_partners = set()

            ref_pp_normalized = {self._normalize_residue_label(p) for p in ref_partners["protein_partners"]}
            ref_lp_normalized = {self._normalize_residue_label(p) for p in ref_partners["ligand_partners"]}

            for target_name, (tgt_label, dist) in conservation_map[i].items():
                found_in.append(target_name)
                matched_labels[target_name] = tgt_label
                matched_distances[target_name] = dist

                # Check if the target water has similar partners
                tgt_partners = self._get_partners(target_name, tgt_label)
                tgt_pp_normalized = {self._normalize_residue_label(p) for p in tgt_partners["protein_partners"]}
                tgt_lp_normalized = {self._normalize_residue_label(p) for p in tgt_partners["ligand_partners"]}

                conserved_protein_partners |= ref_pp_normalized & tgt_pp_normalized
                conserved_ligand_partners |= ref_lp_normalized & tgt_lp_normalized

            conservation_score = len(found_in) / n_total
            is_conserved = len(found_in) > 1

            # Determine if the bridge itself is conserved (not just the water position)
            bridge_conserved = (
                is_conserved
                and ref_class in ("1-Hop Bridge", "2-Hop Bridge")
                and (len(conserved_protein_partners) > 0 or len(conserved_ligand_partners) > 0)
            )

            record = {
                "ref_water_label": ref_label,
                "ref_classification": ref_class,
                "ref_x": float(ref_coords[i][0]),
                "ref_y": float(ref_coords[i][1]),
                "ref_z": float(ref_coords[i][2]),
                "conservation_score": round(conservation_score, 2),
                "found_in_n_structures": len(found_in),
                "found_in_pdbs": ";".join(found_in),
                "is_spatially_conserved": is_conserved,
                "is_bridge_conserved": bridge_conserved,
                "ref_protein_partners": ";".join(sorted(ref_partners["protein_partners"])),
                "ref_ligand_partners": ";".join(sorted(ref_partners["ligand_partners"])),
                "conserved_protein_partners": ";".join(sorted(conserved_protein_partners)),
                "conserved_ligand_partners": ";".join(sorted(conserved_ligand_partners)),
            }

            # Add per-target columns
            for tgt in self.targets:
                record[f"match_{tgt}_label"] = matched_labels.get(tgt, "")
                record[f"match_{tgt}_dist_A"] = round(matched_distances.get(tgt, -1.0), 3) if tgt in matched_distances else ""

            records.append(record)

            if is_conserved:
                conserved_waters.append({
                    "ref_label": ref_label,
                    "ref_coords": tuple(ref_coords[i]),
                    "ref_classification": ref_class,
                    "conservation_score": conservation_score,
                    "found_in": found_in,
                    "matched_labels": matched_labels,
                    "bridge_conserved": bridge_conserved,
                    "ref_protein_partners": ref_partners["protein_partners"],
                    "ref_ligand_partners": ref_partners["ligand_partners"],
                    "conserved_protein_partners": conserved_protein_partners,
                    "conserved_ligand_partners": conserved_ligand_partners,
                })

        # ── Build DataFrame and save ──────────────────────────────────────────
        conservation_df = pd.DataFrame(records)
        os.makedirs(CONSERVATION_OUTPUT_DIR, exist_ok=True)
        report_path = os.path.join(CONSERVATION_OUTPUT_DIR, "bridge_conservation_report.csv")
        conservation_df.to_csv(report_path, index=False)

        # ── Summary stats ─────────────────────────────────────────────────────
        n_ref_waters = len(ref_labels)
        n_spatially_conserved = sum(1 for r in records if r["is_spatially_conserved"])
        n_bridge_conserved = sum(1 for r in records if r["is_bridge_conserved"])

        # Fully conserved = present in ALL structures
        n_fully_conserved = sum(1 for r in records if r["found_in_n_structures"] == n_total)

        summary = {
            "n_structures": n_total,
            "n_ref_waters": n_ref_waters,
            "n_spatially_conserved": n_spatially_conserved,
            "n_bridge_conserved": n_bridge_conserved,
            "n_fully_conserved": n_fully_conserved,
            "conservation_cutoff_A": CONSERVATION_WATER_CUTOFF,
        }

        print(f"\n  Results:")
        print(f"    Reference waters          : {n_ref_waters}")
        print(f"    Spatially conserved        : {n_spatially_conserved}")
        print(f"    Bridge-conserved           : {n_bridge_conserved}")
        print(f"    Fully conserved (all PDBs) : {n_fully_conserved}")
        print(f"    Report saved to            : {report_path}")
        print("=" * 60 + "\n")

        return {
            "conserved_waters": conserved_waters,
            "conservation_df": conservation_df,
            "summary": summary,
        }
