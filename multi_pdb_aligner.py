"""
multi_pdb_aligner.py — Multi-PDB Conservation Pipeline for IITG-PWIN
======================================================================

Orchestrates the full conservation analysis workflow:
    1. Resolve PDB inputs (download by ID or use local files)
    2. Structurally align all Target structures onto the Reference
    3. Run the PWIN pipeline (parse → detect → build → bridge) on each
    4. Perform spatial conservation analysis across all structures
    5. Generate a PyMOL script for 3D visualization

Usage:
    python multi_pdb_aligner.py --pdbs 1AKE 4AKE --ligand AP5
    python multi_pdb_aligner.py --pdbs data/1ake.pdb data/4ake.pdb
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align as mda_align

# ── Local imports ─────────────────────────────────────────────────────────────
from pdb_parser       import PDBParser
from hbond_detector    import HBondDetector
from graph_builder     import GraphBuilder
from bridge_analyzer   import BridgeAnalyzer
from conservation_analyzer import ConservationAnalyzer
from pymol_exporter    import PyMOLExporter
from config            import CONSERVATION_OUTPUT_DIR, DATA_DIR
from utils             import fetch_pdb


# ─────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        prog="multi_pdb_aligner",
        description=(
            "IITG-PWIN — Multi-PDB Water Bridge Conservation Analysis\n"
            "Structurally aligns multiple PDB structures and identifies\n"
            "conserved water molecules and water-mediated bridges."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python multi_pdb_aligner.py --pdbs 1AKE 4AKE\n"
            "  python multi_pdb_aligner.py --pdbs data/1ake.pdb data/4ake.pdb --ligand AP5\n"
        ),
    )

    parser.add_argument(
        "--pdbs",
        nargs="+",
        required=True,
        help="Two or more PDB file paths or 4-letter PDB IDs. "
             "The FIRST entry is treated as the Reference structure.",
    )
    parser.add_argument(
        "--ligand",
        default=None,
        type=str,
        help="3-letter ligand residue name (applied to all structures).",
    )

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# RESOLVE PDB INPUTS — download by ID or verify file exists
# ─────────────────────────────────────────────────────────────────────────────

def resolve_pdb_inputs(pdb_args: list) -> dict:
    """
    For each input, determine if it's a file path or a 4-letter PDB ID.
    Download if necessary.

    Returns
    -------
    dict : { display_name : absolute_file_path }
    """
    resolved = {}

    for entry in pdb_args:
        if os.path.exists(entry):
            # It's a file path
            name = os.path.splitext(os.path.basename(entry))[0].upper()
            resolved[name] = os.path.abspath(entry)
        elif len(entry) == 4 and entry.isalnum():
            # Looks like a PDB ID — download it
            downloaded = fetch_pdb(entry, download_dir=DATA_DIR)
            if downloaded and os.path.exists(downloaded):
                resolved[entry.upper()] = os.path.abspath(downloaded)
            else:
                print(f"[ERROR] Could not resolve PDB input: {entry}")
                sys.exit(1)
        else:
            print(f"[ERROR] '{entry}' is neither a valid file path nor a 4-letter PDB ID.")
            sys.exit(1)

    return resolved


# ─────────────────────────────────────────────────────────────────────────────
# STRUCTURAL ALIGNMENT — align target structures onto the reference
# ─────────────────────────────────────────────────────────────────────────────

def align_structures(pdb_paths: dict) -> dict:
    """
    Structurally align all Target PDB structures onto the Reference
    using C-alpha backbone superimposition (MDAnalysis).

    The aligned coordinates are written to new PDB files in the
    conservation output directory.

    Parameters
    ----------
    pdb_paths : dict { name : path }
        First entry is the Reference.

    Returns
    -------
    dict : { name : path_to_aligned_pdb }
        The reference path is unchanged; targets are new aligned files.
    """
    names = list(pdb_paths.keys())
    ref_name = names[0]
    ref_path = pdb_paths[ref_name]

    aligned_paths = {ref_name: ref_path}  # Reference stays as-is

    print("\n" + "=" * 60)
    print("  IITG-PWIN | Structural Alignment")
    print("=" * 60)
    print(f"  Reference: {ref_name} ({ref_path})")

    # Load the reference universe
    ref_universe = mda.Universe(ref_path)

    # Select C-alpha atoms in the reference for alignment
    ref_ca = ref_universe.select_atoms("protein and name CA")
    if len(ref_ca) == 0:
        print("  [!] No C-alpha atoms in reference — using all protein atoms.")
        ref_ca = ref_universe.select_atoms("protein")

    os.makedirs(CONSERVATION_OUTPUT_DIR, exist_ok=True)

    for tgt_name in names[1:]:
        tgt_path = pdb_paths[tgt_name]
        print(f"\n  Aligning {tgt_name} → {ref_name}...")

        tgt_universe = mda.Universe(tgt_path)

        # Select C-alpha atoms in target
        tgt_ca = tgt_universe.select_atoms("protein and name CA")
        if len(tgt_ca) == 0:
            print(f"  [!] No C-alpha atoms in {tgt_name} — using all protein atoms.")
            tgt_ca = tgt_universe.select_atoms("protein")

        # Determine the smaller set for alignment (structures may differ in size)
        n_ref = len(ref_ca)
        n_tgt = len(tgt_ca)

        if n_ref != n_tgt:
            # Use the smaller count — align on the first N matching atoms
            n_min = min(n_ref, n_tgt)
            print(f"  [!] Atom count mismatch (ref={n_ref}, tgt={n_tgt}). "
                  f"Aligning on first {n_min} C-alpha atoms.")
            ref_sel_str = f"(protein and name CA) and index 0:{n_min - 1}"
            tgt_sel_str = f"(protein and name CA) and index 0:{n_min - 1}"
        else:
            ref_sel_str = "protein and name CA"
            tgt_sel_str = "protein and name CA"

        # Perform the alignment
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                old_rmsd, new_rmsd = mda_align.alignto(
                    tgt_universe,       # mobile
                    ref_universe,       # reference
                    select=(tgt_sel_str, ref_sel_str),
                )
            print(f"  → RMSD: {old_rmsd:.2f} Å → {new_rmsd:.2f} Å")
        except Exception as e:
            print(f"  [!] Alignment failed for {tgt_name}: {e}")
            print(f"  [!] Using original (unaligned) coordinates.")
            aligned_paths[tgt_name] = tgt_path
            continue

        # Write aligned coordinates to a new PDB file
        aligned_path = os.path.join(
            CONSERVATION_OUTPUT_DIR,
            f"{tgt_name.lower()}_aligned.pdb"
        )
        all_atoms = tgt_universe.select_atoms("all")
        all_atoms.write(aligned_path)
        aligned_paths[tgt_name] = aligned_path
        print(f"  → Aligned PDB saved: {aligned_path}")

    print("=" * 60 + "\n")
    return aligned_paths


# ─────────────────────────────────────────────────────────────────────────────
# RUN PWIN PIPELINE ON A SINGLE STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

def run_single_pipeline(pdb_path: str, pdb_name: str, ligand_name: str = None) -> dict:
    """
    Run the core PWIN steps on one structure and return the results.
    """
    print(f"\n{'─' * 60}")
    print(f"  Processing: {pdb_name} ({pdb_path})")
    print(f"{'─' * 60}")

    # Step 1: Parse
    parser = PDBParser(pdb_path, ligand_name=ligand_name)
    protein_df, water_df, ligand_df = parser.parse()

    # Step 2: Detect H-bonds
    detector = HBondDetector(protein_df, water_df, ligand_df)
    edges_df = detector.detect()

    # Step 3: Build graph
    builder = GraphBuilder(protein_df, water_df, ligand_df, edges_df)
    G = builder.build()

    # Step 4: Bridge analysis
    analyzer = BridgeAnalyzer(G)
    bridge_info = analyzer.analyze()

    return {
        "protein_df": protein_df,
        "water_df": water_df,
        "ligand_df": ligand_df,
        "edges_df": edges_df,
        "graph": G,
        "bridge_info": bridge_info,
        "pdb_path": pdb_path,
    }


# ─────────────────────────────────────────────────────────────────────────────
# BANNER
# ─────────────────────────────────────────────────────────────────────────────

def print_banner():
    print("\n")
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   IITG-PWIN  |  Multi-PDB Conservation Analysis        ║")
    print("║   Protein-Water Interaction Network Builder              ║")
    print("║                IIT Guwahati                              ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run_conservation_pipeline(pdb_inputs: list, ligand_name: str = None) -> dict:
    """
    Run the full multi-PDB conservation pipeline.

    Parameters
    ----------
    pdb_inputs : list of str — PDB file paths or 4-letter PDB IDs
    ligand_name : str, optional — 3-letter ligand code

    Returns
    -------
    dict with all results
    """
    start_time = time.time()

    print_banner()

    if len(pdb_inputs) < 2:
        print("[ERROR] At least 2 PDB structures are required for conservation analysis.")
        sys.exit(1)

    # ── Step 1: Resolve inputs ────────────────────────────────────────────────
    print("[Step 1] Resolving PDB inputs...")
    pdb_paths = resolve_pdb_inputs(pdb_inputs)
    pdb_names = list(pdb_paths.keys())
    print(f"  Resolved {len(pdb_paths)} structures: {', '.join(pdb_names)}")

    # ── Step 2: Structural alignment ──────────────────────────────────────────
    print("\n[Step 2] Structurally aligning structures...")
    aligned_paths = align_structures(pdb_paths)

    # ── Step 3: Run PWIN pipeline on each aligned structure ───────────────────
    print("\n[Step 3] Running PWIN pipeline on each structure...")
    results_by_pdb = {}
    for name in pdb_names:
        path = aligned_paths[name]
        results_by_pdb[name] = run_single_pipeline(path, name, ligand_name)

    # ── Step 4: Conservation analysis ─────────────────────────────────────────
    print("\n[Step 4] Running conservation analysis...")
    conservation_analyzer = ConservationAnalyzer(results_by_pdb)
    conservation_result = conservation_analyzer.analyze()

    # ── Step 5: PyMOL script generation ───────────────────────────────────────
    # Use original (un-aligned) paths for the PyMOL script so that PyMOL
    # performs its own alignment visually
    print("\n[Step 5] Generating PyMOL script...")
    pymol_exporter = PyMOLExporter(
        pdb_paths=pdb_paths,    # original paths
        conservation_result=conservation_result,
        results_by_pdb=results_by_pdb,
    )
    pml_path = pymol_exporter.export()

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    summary = conservation_result.get("summary", {})

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  IITG-PWIN Multi-PDB Conservation — COMPLETE             ║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Structures         : {len(pdb_names):<35} ║")
    print(f"║  Reference          : {pdb_names[0]:<35} ║")
    print(f"║  Targets            : {', '.join(pdb_names[1:]):<35} ║")
    print(f"║  Ligand             : {(ligand_name or 'auto-detect'):<35} ║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Ref. waters         : {summary.get('n_ref_waters', 0):<34} ║")
    print(f"║  Spatially conserved  : {summary.get('n_spatially_conserved', 0):<33} ║")
    print(f"║  Bridge-conserved     : {summary.get('n_bridge_conserved', 0):<33} ║")
    print(f"║  Fully conserved      : {summary.get('n_fully_conserved', 0):<33} ║")
    print("╠" + "═" * 58 + "╣")
    print(f"║  Time taken          : {elapsed:.2f}s{'':<32} ║")
    print(f"║  Output folder       : {CONSERVATION_OUTPUT_DIR:<34} ║")
    print("╚" + "═" * 58 + "╝")
    print()

    return {
        "pdb_paths": pdb_paths,
        "aligned_paths": aligned_paths,
        "results_by_pdb": results_by_pdb,
        "conservation_result": conservation_result,
        "pml_path": pml_path,
    }


if __name__ == "__main__":
    args = parse_args()

    try:
        results = run_conservation_pipeline(
            pdb_inputs=args.pdbs,
            ligand_name=args.ligand,
        )
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}")
        raise
