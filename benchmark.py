import os
import time
import pandas as pd
import json

from pdb_parser import PDBParser
from hbond_detector import HBondDetector
from graph_builder import GraphBuilder
from bridge_analyzer import BridgeAnalyzer
from visualizer import PWINVisualizer
from html_exporter import HTMLExporter
from config import OUTPUT_DIR

# Suppress standard print outputs from the modules if possible,
# or we just let them print. For a clean benchmark, we might just collect times.

PDB_FILES = [
    "data/1CRN.pdb",   # Small
    "data/1v9g.pdb",   # Small
    "data/1ake.pdb",   # Medium
    "data/3cmo.pdb",   # Medium-Large
    "data/3kg2.pdb",   # Large
]

def benchmark_pipeline(pdb_path: str):
    print(f"\n--- Benchmarking {pdb_path} ---")
    results = {}
    
    # 1. PDB Parsing
    t0 = time.time()
    parser = PDBParser(pdb_path)
    protein_df, water_df, ligand_df = parser.parse()
    t1 = time.time()
    results['Parse (s)'] = t1 - t0
    
    results['Num Protein Atoms'] = len(protein_df) if protein_df is not None else 0
    results['Num Water Atoms'] = len(water_df) if water_df is not None else 0
    results['Num Ligand Atoms'] = len(ligand_df) if ligand_df is not None else 0
    
    # 2. HBond Detection
    t0 = time.time()
    detector = HBondDetector(protein_df, water_df, ligand_df)
    edges_df = detector.detect()
    t1 = time.time()
    results['HBond Detect (s)'] = t1 - t0
    results['Num Edges Found'] = len(edges_df) if edges_df is not None else 0
    
    # 3. Graph Building
    t0 = time.time()
    builder = GraphBuilder(protein_df, water_df, ligand_df, edges_df)
    G = builder.build()
    t1 = time.time()
    results['Graph Build (s)'] = t1 - t0
    results['Graph Nodes'] = G.number_of_nodes()
    results['Graph Edges'] = G.number_of_edges()
    
    # 4. Bridge Analysis
    t0 = time.time()
    analyzer = BridgeAnalyzer(G)
    bridge_info = analyzer.analyze()
    t1 = time.time()
    results['Bridge Analysis (s)'] = t1 - t0
    
    # 5. Visualization (PWINVisualizer)
    t0 = time.time()
    visualizer = PWINVisualizer(G)
    pdb_name = os.path.splitext(os.path.basename(pdb_path))[0].upper()
    title = f"PWIN - {pdb_name}"
    image_path = visualizer.draw(title=title, bridge_info=bridge_info)
    chart_path = visualizer.draw_bond_classification_chart(bridge_info["stats"], title)
    subgraph_path = visualizer.draw_1hop_subgraph(bridge_info, title)
    t1 = time.time()
    results['Visualization (s)'] = t1 - t0
    
    # 6. HTML Export
    t0 = time.time()
    html_exporter = HTMLExporter(pdb_path, bridge_info["df_report"], edges_df)
    html_path = html_exporter.export()
    t1 = time.time()
    results['HTML Export (s)'] = t1 - t0
    
    results['Total Time (s)'] = sum(
        results[k] for k in ['Parse (s)', 'HBond Detect (s)', 'Graph Build (s)', 
                             'Bridge Analysis (s)', 'Visualization (s)', 'HTML Export (s)']
    )
    
    return results

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results = []
    
    for pdb in PDB_FILES:
        if not os.path.exists(pdb):
            print(f"Skipping {pdb} - File not found.")
            continue
        try:
            res = benchmark_pipeline(pdb)
            res['PDB'] = os.path.basename(pdb)
            all_results.append(res)
        except Exception as e:
            print(f"Error benchmarking {pdb}: {e}")
            
    # Reorder columns
    cols = ['PDB', 'Num Protein Atoms', 'Num Water Atoms', 'Num Ligand Atoms', 'Num Edges Found', 'Graph Nodes', 'Graph Edges',
            'Parse (s)', 'HBond Detect (s)', 'Graph Build (s)', 'Bridge Analysis (s)', 'Visualization (s)', 'HTML Export (s)', 'Total Time (s)']
    
    df = pd.DataFrame(all_results)
    # Ensure all columns exist before reordering
    cols = [c for c in cols if c in df.columns]
    df = df[cols]
    
    print("\n\n=== BENCHMARK RESULTS ===")
    print(df.to_string(index=False))
    
    df.to_csv(os.path.join(OUTPUT_DIR, "benchmark_results.csv"), index=False)
    print(f"\nResults saved to {os.path.join(OUTPUT_DIR, 'benchmark_results.csv')}")

if __name__ == "__main__":
    main()
