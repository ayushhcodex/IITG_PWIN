"""
hbond_detector.py — Hydrogen Bond Detector for IITG-PWIN
=========================================================

This module takes the three DataFrames produced by pdb_parser.py and
detects all hydrogen bonds between:

    1. Protein  ↔  Water
    2. Water    ↔  Water
    3. Ligand   ↔  Water

Detection Rules (geometric criteria):
    ✔  Donor–Acceptor distance ≤ 3.5 Å  (always applied)
    ✔  Donor–H–Acceptor angle  ≥ 120°   (applied only when H/D positions exist)

All detected bonds are stored in a tidy edges.csv file where each row
represents one graph edge.
"""

import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import (
    OUTPUT_DIR,
    HBOND_DISTANCE_CUTOFF,
    HBOND_ANGLE_CUTOFF,
    DONOR_ACCEPTOR_ELEMENTS,
    ENFORCE_STRICT_ANGLES,
)


# HELPER — compute angle at the middle atom (vertex)  A–B–C → angle at B


def _compute_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Calculate the angle (in degrees) formed at point B in the triplet A–B–C.

    This is used to compute the Donor–Hydrogen–Acceptor angle.

    Parameters
    ----------
    a : array of shape (3,) — position of atom A (Donor)
    b : array of shape (3,) — position of atom B (Hydrogen — the vertex)
    c : array of shape (3,) — position of atom C (Acceptor)

    Returns
    -------
    float : angle in degrees, or NaN if vectors are degenerate
    """
    # Vectors from the central atom B to A and C
    vec_ba = a - b
    vec_bc = c - b

    norm_ba = np.linalg.norm(vec_ba)
    norm_bc = np.linalg.norm(vec_bc)

    # Guard against zero-length vectors
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return np.nan

    # Dot product formula:  cos(θ) = (BA · BC) / (|BA| |BC|)
    cos_theta = np.dot(vec_ba, vec_bc) / (norm_ba * norm_bc)

    # Clamp to [-1, 1] to avoid floating-point issues with arccos
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos_theta)))


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — filter a DataFrame to donor/acceptor heavy atoms only
# ─────────────────────────────────────────────────────────────────────────────

def _filter_donor_acceptors(df: pd.DataFrame) -> pd.DataFrame:
    """
    From an atom DataFrame, keep only atoms whose element is N, O, or S
    (the classical hydrogen-bond donor/acceptor elements).

    Returns a filtered copy of the DataFrame.
    """
    if df.empty:
        return df

    # Use the 'element' column; fall back to first character of atom_name
    # if element information is missing
    def _get_element(row):
        elem = str(row.get("element", "")).strip().upper()
        if elem:
            return elem
        # Fallback: strip leading digits from atom name (e.g. "1HB" → "H")
        name = str(row.get("atom_name", "")).strip().lstrip("0123456789")
        return name[0].upper() if name else ""

    df = df.copy()
    df["_elem"] = df.apply(_get_element, axis=1)
    filtered = df[df["_elem"].isin(DONOR_ACCEPTOR_ELEMENTS)].copy()
    filtered.drop(columns=["_elem"], inplace=True)

    return filtered


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS — HBondDetector
# ─────────────────────────────────────────────────────────────────────────────

class HBondDetector:
    """
    Detects hydrogen bonds between protein/water/ligand atoms.

    The detector uses a KD-tree for fast distance-based candidate filtering,
    then checks angular constraints when hydrogen positions exist.

    Usage:
        detector = HBondDetector(protein_df, water_df, ligand_df)
        edges_df = detector.detect()
    """

    def __init__(
        self,
        protein_df: pd.DataFrame,
        water_df:   pd.DataFrame,
        ligand_df:  pd.DataFrame,
    ):
        """
        Parameters
        ----------
        protein_df : DataFrame from PDBParser — all protein heavy atoms
        water_df   : DataFrame from PDBParser — water oxygen atoms
        ligand_df  : DataFrame from PDBParser — ligand heavy atoms
        """
        self.protein_df = protein_df
        self.water_df   = water_df
        self.ligand_df  = ligand_df

        # This will hold all detected H-bond edges
        self.edges_df = None

        # Build a consolidated dataframe of H/D atoms for fast lookup
        dfs_to_concat = [df for df in [self.protein_df, self.water_df, self.ligand_df] if not df.empty]
        if dfs_to_concat:
            all_atoms = pd.concat(dfs_to_concat, ignore_index=True)
            def _get_elem(row):
                elem = str(row.get("element", "")).strip().upper()
                if elem: return elem
                name = str(row.get("atom_name", "")).strip().lstrip("0123456789")
                return name[0].upper() if name else ""

            all_atoms["_elem"] = all_atoms.apply(_get_elem, axis=1)
            self.h_atoms_df = all_atoms[all_atoms["_elem"].isin(["H", "D"])].copy()
        else:
            self.h_atoms_df = pd.DataFrame()

    def _get_bonded_hydrogens(self, row: pd.Series) -> pd.DataFrame:
        """Find H/D atoms belonging to the same residue and within 1.2 A."""
        if self.h_atoms_df.empty:
            return pd.DataFrame()

        # Filter by residue first
        res_h = self.h_atoms_df[
            (self.h_atoms_df["residue_name"] == row["residue_name"]) &
            (self.h_atoms_df["residue_id"] == row["residue_id"]) &
            (self.h_atoms_df["chain_id"] == row["chain_id"])
        ]
        if res_h.empty:
            return pd.DataFrame()

        coords_heavy = np.array([row["x"], row["y"], row["z"]])
        coords_h = res_h[["x", "y", "z"]].values.astype(float)

        dists = np.linalg.norm(coords_h - coords_heavy, axis=1)
        bonded = res_h.iloc[dists < 1.2]
        return bonded

    def _evaluate_hbond_geometry(self, heavy1: pd.Series, heavy2: pd.Series):
        """
        Evaluate which atom is the donor and the D-H-A angle.
        Returns: (actual_donor, actual_acceptor, angle)
        """
        h1s = self._get_bonded_hydrogens(heavy1)
        h2s = self._get_bonded_hydrogens(heavy2)

        best_angle = np.nan
        best_donor = heavy1
        best_acceptor = heavy2

        c1 = np.array([heavy1["x"], heavy1["y"], heavy1["z"]])
        c2 = np.array([heavy2["x"], heavy2["y"], heavy2["z"]])

        # Check heavy1 as donor
        for _, h in h1s.iterrows():
            ch = np.array([h["x"], h["y"], h["z"]])
            ang = _compute_angle(c1, ch, c2)
            if not np.isnan(ang):
                if np.isnan(best_angle) or ang > best_angle:
                    best_angle = ang
                    best_donor = heavy1
                    best_acceptor = heavy2

        # Check heavy2 as donor
        for _, h in h2s.iterrows():
            ch = np.array([h["x"], h["y"], h["z"]])
            ang = _compute_angle(c2, ch, c1)
            if not np.isnan(ang):
                if np.isnan(best_angle) or ang > best_angle:
                    best_angle = ang
                    best_donor = heavy2
                    best_acceptor = heavy1

        return best_donor, best_acceptor, best_angle

    # ── internal: pairwise distance search using KD-tree ─────────────────────

    def _find_pairs_within_cutoff(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        cutoff: float,
    ) -> list:
        """
        Efficiently find all atom pairs (one from df_a, one from df_b)
        whose donor-acceptor distance is ≤ cutoff Å.
        """
        if df_a.empty or df_b.empty:
            return []

        coords_a = df_a[["x", "y", "z"]].values.astype(float)
        coords_b = df_b[["x", "y", "z"]].values.astype(float)

        tree_b = cKDTree(coords_b)
        results = tree_b.query_ball_point(coords_a, r=cutoff)

        pairs = []
        for i, neighbors in enumerate(results):
            for j in neighbors:
                if df_a.iloc[i]["atom_id"] == df_b.iloc[j]["atom_id"]:
                    continue
                dist = float(np.linalg.norm(coords_a[i] - coords_b[j]))
                pairs.append((i, j, dist))

        return pairs

    # ── internal: build an edge record from an atom pair ─────────────────────

    def _make_edge(
        self,
        donor_row:    pd.Series,
        acceptor_row: pd.Series,
        distance:     float,
        bond_type:    str,
        angle:        float = np.nan,
    ) -> dict:
        passes_angle = True
        if not np.isnan(angle):
            passes_angle = angle >= HBOND_ANGLE_CUTOFF

        return {
            "donor_label":    donor_row["node_label"],
            "acceptor_label": acceptor_row["node_label"],
            "donor_resname":  donor_row["residue_name"],
            "acceptor_resname": acceptor_row["residue_name"],
            "donor_resid":    donor_row["residue_id"],
            "acceptor_resid": acceptor_row["residue_id"],
            "donor_atom":     donor_row.get("atom_name", ""),
            "acceptor_atom":  acceptor_row.get("atom_name", ""),
            "donor_x":        donor_row.get("x", np.nan),
            "donor_y":        donor_row.get("y", np.nan),
            "donor_z":        donor_row.get("z", np.nan),
            "acceptor_x":     acceptor_row.get("x", np.nan),
            "acceptor_y":     acceptor_row.get("y", np.nan),
            "acceptor_z":     acceptor_row.get("z", np.nan),
            "distance_A":     round(distance, 3),
            "angle_deg":      round(angle, 2) if not np.isnan(angle) else np.nan,
            "bond_type":      bond_type,
            "passes_angle_criteria": passes_angle,
        }

    # ── detect Protein ↔ Water bonds ─────────────────────────────────────────

    def _detect_protein_water(self) -> list:
        print("[HBondDetector] Detecting Protein ↔ Water H-bonds...")

        prot_da = _filter_donor_acceptors(self.protein_df)
        wat_da = _filter_donor_acceptors(self.water_df)

        if prot_da.empty or wat_da.empty:
            print("  → Skipped (no protein donors/acceptors or no water)")
            return []

        pairs = self._find_pairs_within_cutoff(
            prot_da, wat_da, HBOND_DISTANCE_CUTOFF
        )

        edges = []
        seen  = set()

        for (i_prot, i_wat, dist) in pairs:
            prot_row = prot_da.iloc[i_prot]
            wat_row  = wat_da.iloc[i_wat]

            key = (prot_row["node_label"], wat_row["node_label"])
            if key in seen:
                continue
            seen.add(key)

            donor_row, acceptor_row, angle = self._evaluate_hbond_geometry(prot_row, wat_row)

            edge = self._make_edge(
                donor_row=donor_row,
                acceptor_row=acceptor_row,
                distance=dist,
                bond_type="protein-water",
                angle=angle,
            )
            
            if ENFORCE_STRICT_ANGLES and not edge["passes_angle_criteria"]:
                continue
                
            edges.append(edge)

        print(f"  → {len(edges)} Protein–Water H-bonds detected")
        return edges

    # ── detect Water ↔ Water bonds ────────────────────────────────────────────

    def _detect_water_water(self) -> list:
        print("[HBondDetector] Detecting Water ↔ Water H-bonds...")

        wat_da = _filter_donor_acceptors(self.water_df)

        if len(wat_da) < 2:
            print("  → Skipped (fewer than 2 water molecules)")
            return []

        coords = wat_da[["x", "y", "z"]].values.astype(float)
        tree   = cKDTree(coords)

        edges = []
        seen  = set()

        for i, neighbors in enumerate(tree.query_ball_point(coords, r=HBOND_DISTANCE_CUTOFF)):
            for j in neighbors:
                if j <= i:
                    continue

                wat_i = wat_da.iloc[i]
                wat_j = wat_da.iloc[j]

                key = (wat_i["node_label"], wat_j["node_label"])
                if key in seen:
                    continue
                seen.add(key)

                dist = float(np.linalg.norm(coords[i] - coords[j]))
                donor_row, acceptor_row, angle = self._evaluate_hbond_geometry(wat_i, wat_j)

                edge = self._make_edge(
                    donor_row=donor_row,
                    acceptor_row=acceptor_row,
                    distance=dist,
                    bond_type="water-water",
                    angle=angle,
                )
                
                if ENFORCE_STRICT_ANGLES and not edge["passes_angle_criteria"]:
                    continue

                edges.append(edge)

        print(f"  → {len(edges)} Water–Water H-bonds detected")
        return edges

    # ── detect Ligand ↔ Water bonds ───────────────────────────────────────────

    def _detect_ligand_water(self) -> list:
        print("[HBondDetector] Detecting Ligand ↔ Water H-bonds...")

        # Use ALL ligand heavy atoms (not just N/O/S) so metal ions like
        # ZN, MG, FE etc. can form distance-based coordination bonds
        lig_heavy = self.ligand_df[~self.ligand_df["element"].isin(["H", "D"])].copy() if not self.ligand_df.empty else self.ligand_df
        wat_da = _filter_donor_acceptors(self.water_df)

        if lig_heavy.empty or wat_da.empty:
            print("  → Skipped (no ligand or no water)")
            return []

        pairs = self._find_pairs_within_cutoff(
            lig_heavy, wat_da, HBOND_DISTANCE_CUTOFF
        )

        edges = []
        seen  = set()

        for (i_lig, i_wat, dist) in pairs:
            lig_row = lig_heavy.iloc[i_lig]
            wat_row = wat_da.iloc[i_wat]

            key = (lig_row["node_label"], wat_row["node_label"])
            if key in seen:
                continue
            seen.add(key)

            donor_row, acceptor_row, angle = self._evaluate_hbond_geometry(lig_row, wat_row)

            edge = self._make_edge(
                donor_row=donor_row,
                acceptor_row=acceptor_row,
                distance=dist,
                bond_type="ligand-water",
                angle=angle,
            )
            
            if ENFORCE_STRICT_ANGLES and not edge["passes_angle_criteria"]:
                continue

            edges.append(edge)

        print(f"  → {len(edges)} Ligand–Water H-bonds detected")
        return edges

    # ── detect Protein ↔ Ligand bonds ─────────────────────────────────────────

    def _detect_protein_ligand(self) -> list:
        print("[HBondDetector] Detecting Protein ↔ Ligand H-bonds...")

        prot_da = _filter_donor_acceptors(self.protein_df)
        # Use ALL ligand heavy atoms (not just N/O/S) so metal ions like
        # ZN, MG, FE etc. can form distance-based coordination bonds
        lig_heavy = self.ligand_df[~self.ligand_df["element"].isin(["H", "D"])].copy() if not self.ligand_df.empty else self.ligand_df

        if prot_da.empty or lig_heavy.empty:
            print("  → Skipped (no protein or no ligand)")
            return []

        pairs = self._find_pairs_within_cutoff(
            prot_da, lig_heavy, HBOND_DISTANCE_CUTOFF
        )

        edges = []
        seen  = set()

        for (i_prot, i_lig, dist) in pairs:
            prot_row = prot_da.iloc[i_prot]
            lig_row = lig_heavy.iloc[i_lig]

            key = (prot_row["node_label"], lig_row["node_label"])
            if key in seen or prot_row["node_label"] == lig_row["node_label"]:
                continue
            seen.add(key)

            donor_row, acceptor_row, angle = self._evaluate_hbond_geometry(prot_row, lig_row)

            edge = self._make_edge(
                donor_row=donor_row,
                acceptor_row=acceptor_row,
                distance=dist,
                bond_type="protein-ligand",
                angle=angle,
            )
            
            if ENFORCE_STRICT_ANGLES and not edge["passes_angle_criteria"]:
                continue

            edges.append(edge)

        print(f"  → {len(edges)} Protein–Ligand H-bonds detected")
        return edges

    # ── PUBLIC METHOD — run full detection ────────────────────────────────────

    def detect(self, output_dir: str = None) -> pd.DataFrame:
        print("\n" + "="*60)
        print("  IITG-PWIN | Step 2: Hydrogen Bond Detection")
        print(f"  Cutoff: {HBOND_DISTANCE_CUTOFF} Å | "
              f"Angle: ≥ {HBOND_ANGLE_CUTOFF}°")
        print("="*60)

        all_edges = []

        all_edges.extend(self._detect_protein_water())
        all_edges.extend(self._detect_water_water())
        all_edges.extend(self._detect_ligand_water())
        all_edges.extend(self._detect_protein_ligand())

        if all_edges:
            self.edges_df = pd.DataFrame(all_edges)
        else:
            self.edges_df = pd.DataFrame(columns=[
                "donor_label", "acceptor_label",
                "donor_resname", "acceptor_resname",
                "donor_resid", "acceptor_resid",
                "distance_A", "angle_deg", "bond_type",
                "passes_angle_criteria"
            ])

        save_dir = output_dir if output_dir else OUTPUT_DIR
        os.makedirs(save_dir, exist_ok=True)
        edges_out = os.path.join(save_dir, "edges.csv")
        self.edges_df.to_csv(edges_out, index=False)

        print(f"\n[HBondDetector] Summary:")
        print(f"  Total H-bonds detected : {len(self.edges_df)}")

        if not self.edges_df.empty:
            for btype, grp in self.edges_df.groupby("bond_type"):
                print(f"    {btype:<20}: {len(grp)} bonds")
                if "passes_angle_criteria" in grp:
                    passed = grp["passes_angle_criteria"].sum()
                    print(f"      - {passed} passed strict angle criteria")

        print(f"  Edges saved to: {edges_out}")
        print("="*60 + "\n")

        return self.edges_df
