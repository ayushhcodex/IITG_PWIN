"""
pdb_parser.py — PDB Structure Parser for IITG-PWIN
====================================================

This module reads a PDB file using MDAnalysis and extracts three clean
DataFrames:

    protein_df  — all protein heavy atoms with residue info + coordinates
    water_df    — all crystallographic water oxygen positions
    ligand_df   — ligand atoms (user-specified or auto-detected)

These DataFrames are the foundation for every downstream step (H-bond
detection, graph construction, visualization).
"""

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda

from config import (
    OUTPUT_DIR,
    WATER_RESIDUE_NAMES,
    STANDARD_RESIDUES,
    COMMON_IONS_AND_ARTIFACTS,
)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — build a nice unique node label for a residue or water
# ─────────────────────────────────────────────────────────────────────────────

def make_residue_label(resname: str, resid: int, chain: str) -> str:
    """
    Create a short, human-readable node label.

    Example:
        make_residue_label("ALA", 42, "A")  →  "ALA_42_A"
        make_residue_label("HOH", 301, "A") →  "HOH_301_A"
    """
    return f"{resname}_{resid}_{chain}"


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — detect ligand residues automatically when user doesn't specify one
# ─────────────────────────────────────────────────────────────────────────────

def _auto_detect_ligand_resnames(universe: mda.Universe) -> list:
    """
    Scan the universe for residues that are:
        - NOT standard amino acids
        - NOT water molecules
        - NOT common ions or crystallization artifacts

    Returns a list of residue names that are likely drug-like ligands.
    """
    found_ligands = []

    for residue in universe.residues:
        rname = residue.resname.strip().upper()

        is_protein   = rname in STANDARD_RESIDUES
        is_water     = rname in WATER_RESIDUE_NAMES
        is_artifact  = rname in COMMON_IONS_AND_ARTIFACTS

        if not is_protein and not is_water and not is_artifact:
            if rname not in found_ligands:
                found_ligands.append(rname)

    return found_ligands


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS — PDBParser
# ─────────────────────────────────────────────────────────────────────────────

class PDBParser:
    """
    Parses a PDB file and produces structured DataFrames for downstream use.

    Usage:
        parser = PDBParser("data/1ake.pdb", ligand_name="AP5")
        parser.parse()
        protein_df = parser.protein_df
        water_df   = parser.water_df
        ligand_df  = parser.ligand_df
    """

    def __init__(self, pdb_path: str, ligand_name: str = None):
        """
        Parameters
        ----------
        pdb_path    : str
            Absolute or relative path to the .pdb file.
        ligand_name : str, optional
            3-letter residue code of the ligand (e.g. "ATP", "AP5").
            If None, the parser auto-detects non-protein/non-water residues.
        """
        if not os.path.exists(pdb_path):
            raise FileNotFoundError(f"PDB file not found: {pdb_path}")

        self.pdb_path    = pdb_path
        self.ligand_name = ligand_name.strip().upper() if ligand_name else None

        # These will be populated after calling .parse()
        self.universe   = None
        self.protein_df = None
        self.water_df   = None
        self.ligand_df  = None

        print(f"[PDBParser] Loaded: {pdb_path}")

    # ── internal: extract atoms from an AtomGroup into a DataFrame ───────────

    def _atoms_to_dataframe(self, atom_group: mda.AtomGroup) -> pd.DataFrame:
        """
        Convert an MDAnalysis AtomGroup into a tidy Pandas DataFrame.

        Columns: atom_id, atom_name, residue_name, residue_id,
                 chain_id, x, y, z, element
        """
        records = []
        for atom in atom_group:
            records.append({
                "atom_id":      int(atom.index),
                "atom_name":    atom.name.strip(),
                "residue_name": atom.resname.strip().upper(),
                "residue_id":   int(atom.resid),
                "chain_id":     atom.segid.strip() if atom.segid else "A",
                "x":            float(atom.position[0]),
                "y":            float(atom.position[1]),
                "z":            float(atom.position[2]),
                "element":      atom.element.strip().upper() if atom.element else "",
            })

        return pd.DataFrame(records)

    # ── internal: parse protein atoms ────────────────────────────────────────

    def _parse_protein(self) -> pd.DataFrame:
        """
        Select all protein heavy atoms (no hydrogens) and return as DataFrame.
        We exclude hydrogens because X-ray structures rarely have them, and
        we apply distance-only H-bond criteria in that case.
        """
        print("[PDBParser] Extracting protein atoms...")

        # Select protein atoms that are NOT hydrogen
        protein_atoms = self.universe.select_atoms("protein and not type H")

        if len(protein_atoms) == 0:
            raise ValueError("No protein atoms found in PDB file.")

        df = self._atoms_to_dataframe(protein_atoms)

        # Add a human-readable node label for graph use
        df["node_label"] = df.apply(
            lambda row: make_residue_label(
                row["residue_name"], row["residue_id"], row["chain_id"]
            ),
            axis=1,
        )

        print(f"  → {len(df)} protein heavy atoms | "
              f"{df['residue_id'].nunique()} unique residues")
        return df

    # ── internal: parse water molecules ──────────────────────────────────────

    def _parse_water(self) -> pd.DataFrame:
        """
        Select crystallographic water molecules.
        We take only the oxygen atom (position of the water is its oxygen).
        """
        print("[PDBParser] Extracting water molecules...")

        # Build a selection string from known water residue names
        water_sel = " or ".join([f"resname {w}" for w in WATER_RESIDUE_NAMES])
        water_atoms = self.universe.select_atoms(f"({water_sel}) and name O*")

        if len(water_atoms) == 0:
            print("  → No water molecules found (this is unusual for X-ray PDBs).")
            return pd.DataFrame(columns=[
                "atom_id", "atom_name", "residue_name", "residue_id",
                "chain_id", "x", "y", "z", "element", "node_label"
            ])

        df = self._atoms_to_dataframe(water_atoms)

        # Water nodes: label them as WAT_{resid}_{chain}
        df["node_label"] = df.apply(
            lambda row: make_residue_label(
                "WAT", row["residue_id"], row["chain_id"]
            ),
            axis=1,
        )

        print(f"  → {len(df)} water molecules found")
        return df

    # ── internal: parse ligand atoms ─────────────────────────────────────────

    def _parse_ligand(self) -> pd.DataFrame:
        """
        Select ligand atoms. Uses the user-specified ligand name if provided,
        otherwise auto-detects candidate ligand residues.
        """
        print("[PDBParser] Extracting ligand atoms...")

        if self.ligand_name:
            # User told us exactly what to look for
            ligand_resnames = [self.ligand_name]
        else:
            # Auto-detect: anything that isn't protein / water / ion
            ligand_resnames = _auto_detect_ligand_resnames(self.universe)
            if ligand_resnames:
                print(f"  → Auto-detected ligand residues: {ligand_resnames}")
            else:
                print("  → No ligand residues detected (structure may be apo).")

        if not ligand_resnames:
            return pd.DataFrame(columns=[
                "atom_id", "atom_name", "residue_name", "residue_id",
                "chain_id", "x", "y", "z", "element", "node_label"
            ])

        # Build selection string and select atoms
        lig_sel = " or ".join([f"resname {r}" for r in ligand_resnames])
        ligand_atoms = self.universe.select_atoms(lig_sel)

        if len(ligand_atoms) == 0:
            print(f"  → No atoms matched for ligand(s): {ligand_resnames}")
            return pd.DataFrame(columns=[
                "atom_id", "atom_name", "residue_name", "residue_id",
                "chain_id", "x", "y", "z", "element", "node_label"
            ])

        df = self._atoms_to_dataframe(ligand_atoms)

        # Add node label (ligands treated like residues: NAME_resid_chain)
        df["node_label"] = df.apply(
            lambda row: make_residue_label(
                row["residue_name"], row["residue_id"], row["chain_id"]
            ),
            axis=1,
        )

        print(f"  → {len(df)} ligand atoms | "
              f"residues: {df['residue_name'].unique().tolist()}")
        return df

    # ── PUBLIC METHOD — run the full parse ───────────────────────────────────

    def parse(self):
        """
        Run the full parsing pipeline:
            1. Load the PDB into an MDAnalysis Universe
            2. Extract protein, water, and ligand DataFrames
            3. Save each DataFrame as a CSV to the output directory

        After calling this method, access results via:
            self.protein_df, self.water_df, self.ligand_df
        """
        print("\n" + "="*60)
        print("  IITG-PWIN | Step 1: Parsing PDB Structure")
        print("="*60)

        # ── Step 1: Load with MDAnalysis ─────────────────────────────────────
        self.universe = mda.Universe(self.pdb_path)
        print(f"[PDBParser] Universe loaded: "
              f"{len(self.universe.atoms)} total atoms, "
              f"{len(self.universe.residues)} residues")

        # ── Step 2: Extract each category ────────────────────────────────────
        self.protein_df = self._parse_protein()
        self.water_df   = self._parse_water()
        self.ligand_df  = self._parse_ligand()

        # ── Step 3: Save to CSV ───────────────────────────────────────────────
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        protein_out = os.path.join(OUTPUT_DIR, "protein_df.csv")
        water_out   = os.path.join(OUTPUT_DIR, "water_df.csv")
        ligand_out  = os.path.join(OUTPUT_DIR, "ligand_df.csv")

        self.protein_df.to_csv(protein_out, index=False)
        self.water_df.to_csv(water_out,   index=False)
        self.ligand_df.to_csv(ligand_out,  index=False)

        print(f"\n[PDBParser] Results saved:")
        print(f"  → {protein_out}")
        print(f"  → {water_out}")
        print(f"  → {ligand_out}")
        print("="*60 + "\n")

        return self.protein_df, self.water_df, self.ligand_df
