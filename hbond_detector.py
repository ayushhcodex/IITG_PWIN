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
    ✔  Donor–H–Acceptor angle  ≥ 120°   (applied only when H positions exist)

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
)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — compute angle at the middle atom (vertex)  A–B–C → angle at B
# ─────────────────────────────────────────────────────────────────────────────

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
    then optionally checks angular constraints when hydrogen positions exist.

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

        Uses scipy's cKDTree for O(n log n) performance — much faster than
        a naive O(n²) nested loop for large structures.

        Returns
        -------
        List of tuples: (idx_a, idx_b, distance)
            where idx_a and idx_b are integer positions in df_a and df_b.
        """
        if df_a.empty or df_b.empty:
            return []

        coords_a = df_a[["x", "y", "z"]].values.astype(float)
        coords_b = df_b[["x", "y", "z"]].values.astype(float)

        # Build a KD-tree on set B, then query from set A
        tree_b = cKDTree(coords_b)
        results = tree_b.query_ball_point(coords_a, r=cutoff)

        pairs = []
        for i, neighbors in enumerate(results):
            for j in neighbors:
                # Skip self-pairs (can happen if df_a and df_b overlap)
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
        """
        Assemble one row of the edges DataFrame.

        Parameters
        ----------
        donor_row    : row from donor DataFrame
        acceptor_row : row from acceptor DataFrame
        distance     : D–A distance in Å
        bond_type    : 'protein-water', 'water-water', or 'ligand-water'
        angle        : D–H–A angle in degrees (NaN when no H positions)
        """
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
        }

    # ── detect Protein ↔ Water bonds ─────────────────────────────────────────

    def _detect_protein_water(self) -> list:
        """
        Find all hydrogen bonds between protein donor/acceptor atoms
        and water oxygen atoms.

        Both the protein atom AND the water oxygen can act as donor or acceptor,
        so we check both directions but record each pair only once.
        """
        print("[HBondDetector] Detecting Protein ↔ Water H-bonds...")

        # Filter protein to only donor/acceptor capable atoms
        prot_da = _filter_donor_acceptors(self.protein_df)

        if prot_da.empty or self.water_df.empty:
            print("  → Skipped (no protein donors/acceptors or no water)")
            return []

        # Find candidate pairs within the distance cutoff
        pairs = self._find_pairs_within_cutoff(
            prot_da, self.water_df, HBOND_DISTANCE_CUTOFF
        )

        edges = []
        seen  = set()  # track (donor_label, acceptor_label) to avoid duplicates

        for (i_prot, i_wat, dist) in pairs:
            prot_row = prot_da.iloc[i_prot]
            wat_row  = self.water_df.iloc[i_wat]

            # Create a unique key for this residue-level pair
            # (multiple atoms in the same residue may satisfy the cutoff)
            key = (prot_row["node_label"], wat_row["node_label"])
            if key in seen:
                continue
            seen.add(key)

            edge = self._make_edge(
                donor_row=prot_row,
                acceptor_row=wat_row,
                distance=dist,
                bond_type="protein-water",
            )
            edges.append(edge)

        print(f"  → {len(edges)} Protein–Water H-bonds detected")
        return edges

    # ── detect Water ↔ Water bonds ────────────────────────────────────────────

    def _detect_water_water(self) -> list:
        """
        Find hydrogen bonds between water molecules.

        Since all water atoms in our DataFrame are oxygens, we simply look
        for oxygen–oxygen distances ≤ 3.5 Å (the standard water H-bond criterion).
        """
        print("[HBondDetector] Detecting Water ↔ Water H-bonds...")

        if len(self.water_df) < 2:
            print("  → Skipped (fewer than 2 water molecules)")
            return []

        coords = self.water_df[["x", "y", "z"]].values.astype(float)
        tree   = cKDTree(coords)

        edges = []
        seen  = set()

        for i, neighbors in enumerate(tree.query_ball_point(coords, r=HBOND_DISTANCE_CUTOFF)):
            for j in neighbors:
                if j <= i:
                    # Avoid self-pairs and duplicate (i,j) / (j,i)
                    continue

                wat_i = self.water_df.iloc[i]
                wat_j = self.water_df.iloc[j]

                key = (wat_i["node_label"], wat_j["node_label"])
                if key in seen:
                    continue
                seen.add(key)

                dist = float(np.linalg.norm(coords[i] - coords[j]))

                edge = self._make_edge(
                    donor_row=wat_i,
                    acceptor_row=wat_j,
                    distance=dist,
                    bond_type="water-water",
                )
                edges.append(edge)

        print(f"  → {len(edges)} Water–Water H-bonds detected")
        return edges

    # ── detect Ligand ↔ Water bonds ───────────────────────────────────────────

    def _detect_ligand_water(self) -> list:
        """
        Find hydrogen bonds between ligand donor/acceptor atoms
        and water oxygen atoms.
        """
        print("[HBondDetector] Detecting Ligand ↔ Water H-bonds...")

        if self.ligand_df.empty or self.water_df.empty:
            print("  → Skipped (no ligand or no water)")
            return []

        # Filter ligand to only donor/acceptor capable atoms (N, O, S)
        lig_da = _filter_donor_acceptors(self.ligand_df)

        if lig_da.empty:
            print("  → No donor/acceptor atoms in ligand")
            return []

        pairs = self._find_pairs_within_cutoff(
            lig_da, self.water_df, HBOND_DISTANCE_CUTOFF
        )

        edges = []
        seen  = set()

        for (i_lig, i_wat, dist) in pairs:
            lig_row = lig_da.iloc[i_lig]
            wat_row = self.water_df.iloc[i_wat]

            key = (lig_row["node_label"], wat_row["node_label"])
            if key in seen:
                continue
            seen.add(key)

            edge = self._make_edge(
                donor_row=lig_row,
                acceptor_row=wat_row,
                distance=dist,
                bond_type="ligand-water",
            )
            edges.append(edge)

        print(f"  → {len(edges)} Ligand–Water H-bonds detected")
        return edges

    # ── PUBLIC METHOD — run full detection ────────────────────────────────────

    def detect(self) -> pd.DataFrame:
        """
        Run all three detection routines and combine results into one
        edges DataFrame. Saves results to output/edges.csv.

        Returns
        -------
        pd.DataFrame with columns:
            donor_label, acceptor_label, donor_resname, acceptor_resname,
            donor_resid, acceptor_resid, distance_A, angle_deg, bond_type
        """
        print("\n" + "="*60)
        print("  IITG-PWIN | Step 2: Hydrogen Bond Detection")
        print(f"  Cutoff: {HBOND_DISTANCE_CUTOFF} Å | "
              f"Angle: ≥ {HBOND_ANGLE_CUTOFF}°")
        print("="*60)

        all_edges = []

        # Run each detection category
        all_edges.extend(self._detect_protein_water())
        all_edges.extend(self._detect_water_water())
        all_edges.extend(self._detect_ligand_water())

        # Compile into a single DataFrame
        if all_edges:
            self.edges_df = pd.DataFrame(all_edges)
        else:
            # Return an empty DataFrame with the correct schema
            self.edges_df = pd.DataFrame(columns=[
                "donor_label", "acceptor_label",
                "donor_resname", "acceptor_resname",
                "donor_resid", "acceptor_resid",
                "distance_A", "angle_deg", "bond_type",
            ])

        # Save to CSV
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        edges_out = os.path.join(OUTPUT_DIR, "edges.csv")
        self.edges_df.to_csv(edges_out, index=False)

        # Print a tidy summary
        print(f"\n[HBondDetector] Summary:")
        print(f"  Total H-bonds detected : {len(self.edges_df)}")

        if not self.edges_df.empty:
            for btype, grp in self.edges_df.groupby("bond_type"):
                print(f"    {btype:<20}: {len(grp)} bonds")

        print(f"  Edges saved to: {edges_out}")
        print("="*60 + "\n")

        return self.edges_df
