# IITG-PWIN — Protein-Water Interaction Network Builder
### Phase 1 | IIT Guwahati

> A computational framework for analyzing protein-water interaction networks through graph-based modeling, supporting hidden allosteric site identification and rational drug design.

---

## What This Does

```
PDB File
   │
   ▼
[Step 1] pdb_parser.py      →  protein_df.csv | water_df.csv | ligand_df.csv
   │
   ▼
[Step 2] hbond_detector.py  →  edges.csv  (H-bonds: distance ≤ 3.5 Å)
   │
   ▼
[Step 3] graph_builder.py   →  NetworkX Graph (G)
   │
   ▼
[Step 4] visualizer.py      →  pwin_graph.png
```

---

## Project Structure

```
IITG_PWIN TOOL/
├── main.py              # Entry point — run this
├── config.py            # All thresholds and settings
├── pdb_parser.py        # Step 1: Parse PDB → DataFrames
├── hbond_detector.py    # Step 2: Detect H-bonds → edges.csv
├── graph_builder.py     # Step 3: Build NetworkX graph
├── visualizer.py        # Step 4: Render the graph
├── requirements.txt     # Python dependencies
├── data/                # Place your .pdb files here
└── output/              # All results saved here
```

---

## Installation

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# Basic usage (auto-detect ligands)
python main.py --pdb data/1ake.pdb

# Specify a ligand by its 3-letter residue name
python main.py --pdb data/1ake.pdb --ligand AP5

# Add a custom title to the visualization
python main.py --pdb data/1ake.pdb --ligand AP5 --title "Adenylate Kinase PWIN"
```

---

## Outputs

| File                    | Description                                  |
|-------------------------|----------------------------------------------|
| `output/protein_df.csv` | All protein heavy atoms with coordinates     |
| `output/water_df.csv`   | All crystallographic water molecules          |
| `output/ligand_df.csv`  | Ligand atoms (if present)                    |
| `output/edges.csv`      | All detected H-bond interactions             |
| `output/pwin_graph.png` | PWIN graph visualization                     |

---

## H-Bond Detection Criteria

| Criterion                  | Value     |
|----------------------------|-----------|
| Max donor–acceptor distance | ≤ 3.5 Å  |
| Min D–H–A angle            | ≥ 120°   |
| Donor/acceptor elements    | N, O, S   |

> **Note:** The angular criterion requires hydrogen positions.
> Most X-ray PDB structures do not include hydrogens, so distance-only
> mode is used by default.

---

## Graph Legend

| Color       | Meaning             |
|-------------|---------------------|
| 🔵 Blue     | Protein residue     |
| 🩵 Cyan     | Water molecule      |
| 🔴 Red      | Ligand              |

| Edge Style  | Meaning             |
|-------------|---------------------|
| Solid grey  | Protein–Water       |
| Dashed blue | Water–Water         |
| Solid orange| Ligand–Water        |

---

## Dependencies

- **MDAnalysis** — PDB parsing and atom selection
- **Biopython** — supplementary structural biology utilities
- **NetworkX** — graph construction and analysis
- **NumPy** — vector math for distance/angle calculations
- **Pandas** — structured DataFrames for atom data
- **SciPy** — KD-tree for fast pairwise distance search
- **Matplotlib** — graph visualization

---

## Sample PDB

Download from RCSB PDB: https://www.rcsb.org/

Recommended test structures:
- `1AKE` — Adenylate Kinase with AP5A ligand (well-resolved water network)
- `4HHB` — Hemoglobin (large structure, good for network analysis)
- `1HSG` — HIV Protease with indinavir (classic drug-target complex)

```bash
# Download using wget or curl
wget https://files.rcsb.org/download/1AKE.pdb -O data/1ake.pdb
```

---

## Keywords

Protein Structure · Protein-Water Interaction · Drug Design · Graph-Based Modeling · Network Analysis · Complex Networks · Graph Theory · Allosteric Regulation · MDAnalysis · NetworkX
