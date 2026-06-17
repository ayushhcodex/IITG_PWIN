"""
main.py — IITG-PWIN Pipeline Entry Point
=========================================

Run the full Phase 1 pipeline from the command line:

    python main.py --pdb data/1ake.pdb
    python main.py --pdb data/1ake.pdb --ligand AP5
    python main.py --pdb data/1ake.pdb --ligand AP5 --title "1AKE PWIN"

This script orchestrates:
    Step 1 → PDB Parsing      (pdb_parser.py)
    Step 2 → H-Bond Detection (hbond_detector.py)
    Step 3 → Graph Building   (graph_builder.py)
    Step 4 → Visualization    (visualizer.py)

All results (CSVs + graph image) are saved to the output/ folder.
"""

import argparse
import sys
import time
import os

# ── Local module imports ───────────────────────────────────────────────────────
from pdb_parser    import PDBParser
from hbond_detector import HBondDetector
from graph_builder  import GraphBuilder
from visualizer     import PWINVisualizer
from bridge_analyzer import BridgeAnalyzer
from html_exporter import HTMLExporter
from config         import OUTPUT_DIR
from utils          import fetch_pdb
from multi_pdb_aligner import run_conservation_pipeline


# ─────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    """
    Define and parse command-line arguments.

    Returns
    -------
    argparse.Namespace with attributes:
        pdb    : path to the input PDB file
        ligand : optional 3-letter ligand residue name
        title  : optional custom title for the visualization
    """
    parser = argparse.ArgumentParser(
        prog        = "iitg_pwin",
        description = (
            "IITG-PWIN Phase 1 — Protein-Water Interaction Network Builder\n"
            "Converts a PDB structure into a graph of H-bond interactions."
        ),
        formatter_class = argparse.RawDescriptionHelpFormatter,
        epilog = (
            "Examples:\n"
            "  python main.py --pdb data/1ake.pdb\n"
            "  python main.py --pdb data/1ake.pdb --ligand AP5\n"
            "  python main.py --pdb data/1ake.pdb --ligand AP5 --title '1AKE PWIN'\n"
        ),
    )

    parser.add_argument(
        "--pdb",
        required = False,
        default  = None,
        type     = str,
        help     = "Path to the input PDB file (e.g. data/1ake.pdb) OR a 4-letter PDB ID (e.g. 1CRN).",
    )
    parser.add_argument(
        "--ligand",
        required = False,
        default  = None,
        type     = str,
        help     = "3-letter residue name of the ligand (e.g. AP5, ATP). "
                   "If not given, ligands are auto-detected.",
    )
    parser.add_argument(
        "--title",
        required = False,
        default  = None,
        type     = str,
        help     = "Custom title for the PWIN visualization figure.",
    )
    parser.add_argument(
        "--multi-pdb",
        nargs    = "+",
        default  = None,
        metavar  = "PDB",
        help     = "Two or more PDB file paths or 4-letter PDB IDs for "
                   "conservation analysis. The first is the Reference.",
    )

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# BANNER
# ─────────────────────────────────────────────────────────────────────────────

def print_banner():
    """Print a welcome banner when the pipeline starts."""
    print("\n")
    print("╔══════════════════════════════════════════════════════════╗")
    print("║           IITG-PWIN  |  Phase 1 Pipeline                ║")
    print("║      Protein-Water Interaction Network Builder           ║")
    print("║                  IIT Guwahati                           ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(pdb_path: str, ligand_name: str = None, title: str = None):
    """
    Execute the complete IITG-PWIN Phase 1 pipeline.

    Parameters
    ----------
    pdb_path    : str — path to the input PDB file
    ligand_name : str — optional ligand residue name (e.g. "AP5")
    title       : str — optional custom title for the visualization

    Returns
    -------
    dict with keys:
        'graph'      : nx.Graph — the final PWIN graph
        'protein_df' : pd.DataFrame
        'water_df'   : pd.DataFrame
        'ligand_df'  : pd.DataFrame
        'edges_df'   : pd.DataFrame
        'image_path' : str — path to saved visualization
    """
    start_time = time.time()

    print_banner()

    # ── STEP 1: Parse the PDB structure ──────────────────────────────────────
    parser = PDBParser(pdb_path, ligand_name=ligand_name)
    protein_df, water_df, ligand_df = parser.parse()

    # ── STEP 2: Detect hydrogen bonds ────────────────────────────────────────
    detector = HBondDetector(protein_df, water_df, ligand_df)
    edges_df = detector.detect()

    # ── STEP 3: Build the PWIN graph ─────────────────────────────────────────
    builder = GraphBuilder(protein_df, water_df, ligand_df, edges_df)
    G = builder.build()

    # ── STEP 4: Bridge Analysis ──────────────────────────────────────────────
    analyzer = BridgeAnalyzer(G)
    bridge_info = analyzer.analyze()

    # ── STEP 5: Visualize the graph ───────────────────────────────────────────
    # Use the provided title, or generate a default one from the PDB filename
    if title is None:
        pdb_name = os.path.splitext(os.path.basename(pdb_path))[0].upper()
        title = f"PWIN — {pdb_name}"
        if ligand_name:
            title += f" | Ligand: {ligand_name}"

    visualizer = PWINVisualizer(G)
    image_path = visualizer.draw(title=title, bridge_info=bridge_info)
    chart_path = visualizer.draw_bond_classification_chart(bridge_info["stats"], title)
    subgraph_path = visualizer.draw_1hop_subgraph(bridge_info, title)

    # ── STEP 6: Interactive HTML 3D Viewer ────────────────────────────────────
    html_exporter = HTMLExporter(pdb_path, bridge_info["df_report"], edges_df)
    html_path = html_exporter.export()

    # ── FINAL SUMMARY ─────────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    print("\n" + "╔" + "═"*58 + "╗")
    print("║  IITG-PWIN Phase 1 — COMPLETE                            ║")
    print("╠" + "═"*58 + "╣")
    print(f"║  PDB File    : {os.path.basename(pdb_path):<42} ║")
    print(f"║  Ligand      : {(ligand_name or 'auto-detect'):<42} ║")
    print(f"║  Nodes       : {G.number_of_nodes():<42} ║")
    print(f"║  Edges       : {G.number_of_edges():<42} ║")
    print(f"║  Time taken  : {elapsed:.2f}s{'':<38} ║")
    print("╠" + "═"*58 + "╣")
    stats = bridge_info["stats"]
    print(f"║  Bridging waters (1-hop): {stats['n_1hop_waters']:<31} ║")
    print(f"║  Bridging waters (2-hop): {stats['n_2hop_waters']:<31} ║")
    print("╠" + "═"*58 + "╣")
    print(f"║  Output folder: {OUTPUT_DIR:<41} ║")
    print("╚" + "═"*58 + "╝")
    print()

    return {
        "graph":      G,
        "protein_df": protein_df,
        "water_df":   water_df,
        "ligand_df":  ligand_df,
        "edges_df":   edges_df,
        "image_path": image_path,
        "chart_path": chart_path,
        "subgraph_path": subgraph_path,
        "html_path":  html_path,
        "bridge_info": bridge_info,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    # ── Multi-PDB conservation mode ───────────────────────────────────────
    if args.multi_pdb:
        try:
            results = run_conservation_pipeline(
                pdb_inputs  = args.multi_pdb,
                ligand_name = args.ligand,
            )

            # Print paths to the new comparison outputs
            print("\n  📊 Comparison Outputs:")
            if results.get("comparison_chart_path"):
                print(f"     PNG Chart    : {results['comparison_chart_path']}")
            if results.get("comparison_detail_path"):
                print(f"     Detail Chart : {results['comparison_detail_path']}")
            if results.get("comparison_html_path"):
                print(f"     3D HTML      : {results['comparison_html_path']}")
            if results.get("hop1_pml_path"):
                print(f"     1-Hop PyMOL  : {results['hop1_pml_path']}")
            if results.get("pml_path"):
                print(f"     Full PyMOL   : {results['pml_path']}")
            print()

        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            sys.exit(1)
        except Exception as e:
            print(f"\n[ERROR] Conservation pipeline failed: {e}")
            raise
        sys.exit(0)

    # ── Single-PDB mode (original behaviour) ──────────────────────────────
    if not args.pdb:
        print("\n[ERROR] Please provide --pdb <path_or_id> for single-structure mode,")
        print("        or --multi-pdb <pdb1> <pdb2> ... for conservation analysis.")
        sys.exit(1)

    # Check if the user passed a 4-letter PDB ID instead of a file path
    pdb_path = args.pdb
    if not os.path.exists(pdb_path) and len(pdb_path) == 4 and pdb_path.isalnum():
        downloaded_path = fetch_pdb(pdb_path)
        if downloaded_path:
            pdb_path = downloaded_path
        else:
            print(f"\n[ERROR] Could not download PDB ID '{args.pdb}'. Please provide a valid file path.")
            sys.exit(1)

    try:
        results = run_pipeline(
            pdb_path    = pdb_path,
            ligand_name = args.ligand,
            title       = args.title,
        )
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print("Please place your PDB file in the data/ folder and try again.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}")
        raise
