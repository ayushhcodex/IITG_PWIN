"""
config.py — Centralized Configuration for IITG-PWIN
====================================================

All tunable parameters (distance cutoffs, angle thresholds, file paths,
atom types) live here so they are easy to find and change in one place.
"""

import os

# ─────────────────────────────────────────────
# 1. FILE PATHS
# ─────────────────────────────────────────────

# Root directory of the project (wherever this config file lives)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Default folders for input PDB files and output results
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.environ.get("PWIN_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "output"))

# ─────────────────────────────────────────────
# 2. HYDROGEN BOND CRITERIA
# ─────────────────────────────────────────────

# Maximum donor–acceptor distance (in Ångströms) to consider an H-bond
HBOND_DISTANCE_CUTOFF = 3.5  # Å

# Minimum Donor–Hydrogen–Acceptor angle (in degrees)
# Only checked when hydrogen positions are available in the PDB
HBOND_ANGLE_CUTOFF = 120.0  # degrees

# Whether to strictly drop bonds that fail the angle criteria
# If False, bonds are kept but tagged with passes_angle_criteria
ENFORCE_STRICT_ANGLES = False

# ─────────────────────────────────────────────
# 3. ATOM SELECTION
# ─────────────────────────────────────────────

# Elements that can act as hydrogen-bond donors or acceptors
DONOR_ACCEPTOR_ELEMENTS = {"N", "O", "S"}

# Residue names that represent water molecules in PDB files
WATER_RESIDUE_NAMES = {"HOH", "WAT", "TIP3", "TIP4", "SPC", "DOD"}

# Common ions and small molecules to EXCLUDE when auto-detecting ligands
# (these are not "drug-like" ligands, just crystallization artifacts)
COMMON_IONS_AND_ARTIFACTS = {
    "NA", "CL", "MG", "ZN", "CA", "FE", "MN", "CO", "NI", "CU",
    "K",  "BR", "IOD", "SO4", "PO4", "GOL", "EDO", "ACE", "NME",
    "NH2", "DMS", "BME", "MPD", "PEG", "PGE",
}

# Standard amino acid 3-letter codes (used to distinguish protein from ligand)
STANDARD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY",
    "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL",
    # Less common but still standard
    "MSE", "SEC", "PYL",
    # Common modified amino acids often listed as HETATM
    "PTR", "SEP", "TPO", "TYS", "CSO", "CME", "KCX", "LLP", "PCA", "HYP"
}

# Standard nucleic acid codes (for DNA/RNA support)
STANDARD_NUCLEIC_ACIDS = {
    "DA", "DC", "DG", "DT", "DI",  # DNA
    "A", "C", "G", "U", "I"        # RNA
}

# ─────────────────────────────────────────────
# 4. VISUALIZATION SETTINGS
# ─────────────────────────────────────────────

# Colors for different node types in the PWIN graph
NODE_COLORS = {
    "protein": "#3498DB",   # Professional flat blue
    "water":   "#00BCD4",   # Clear cyan
    "ligand":  "#E74C3C",   # Strong flat red
}

# Node sizes for different types (protein residues are larger)
NODE_SIZES = {
    "protein": 300,
    "water":   100,
    "ligand":  400,
}

# Edge styles for different bond types
EDGE_STYLES = {
    "protein-water": {"color": "#95A5A6", "style": "solid",  "width": 1.0}, # Neutral grey
    "water-water":   {"color": "#3498DB", "style": "dashed", "width": 1.2}, # Blue dashed
    "ligand-water":  {"color": "#E67E22", "style": "solid",  "width": 1.5}, # Orange solid
}

# Figure size for the output graph image (width, height in inches)
FIGURE_SIZE = (16, 12)

# DPI for the saved graph image
FIGURE_DPI = 150

# ─────────────────────────────────────────────
# 5. BRIDGE CHART SETTINGS
# ─────────────────────────────────────────────

# Colors for the academic bridge classification chart
BRIDGE_CHART_COLORS = {
    "exclusive_pw": "#1f77b4",  # Muted Blue
    "exclusive_lw": "#d62728",  # Brick Red
    "bridge_1hop":  "#ff7f0e",  # Safety Orange
    "bridge_2hop":  "#2ca02c",  # Cooked Asparagus Green
    "bridge_3hop":  "#e377c2",  # Raspberry Pink
    "bridge_4hop":  "#8c564b",  # Chestnut Brown
    "protein_ligand": "#9467bd", # Purple
}

BRIDGE_CHART_SIZE = (8, 6)

# ─────────────────────────────────────────────
# 6. CONSERVATION ANALYSIS SETTINGS
# ─────────────────────────────────────────────

# Maximum distance (Å) between two water oxygens in aligned structures
# to consider them as "the same conserved water"
CONSERVATION_WATER_CUTOFF = 1.5  # Å

# Output subdirectory for multi-PDB conservation results
CONSERVATION_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "conservation")

# PyMOL color names for conserved water visualization
PYMOL_COLORS = {
    "conserved_water":  "magenta",
    "unique_water":     "grey50",
    "protein_cartoon":  "slate",
    "ligand":           "salmon",
    "hbond_dash":       "yellow",
}

# ─────────────────────────────────────────────
# 7. MULTI-PDB COMPARISON SETTINGS
# ─────────────────────────────────────────────

# Color palette for distinguishing up to 8 structures in comparison charts
COMPARISON_COLORS = [
    "#FF6B6B",  # Coral
    "#4ECDC4",  # Teal
    "#FFD93D",  # Gold
    "#A06CD5",  # Violet
    "#6BCB77",  # Mint Green
    "#FF8C42",  # Tangerine
    "#4A90D9",  # Steel Blue
    "#E84393",  # Pink
]

# Figure size for the multi-panel comparison chart (width, height in inches)
COMPARISON_CHART_SIZE = (18, 14)

# Colormap for the residue-pair conservation heatmap
HEATMAP_CMAP = "YlOrRd"

# PyMOL colors for per-structure 1-hop bridge highlighting
PYMOL_STRUCTURE_COLORS = [
    "salmon",       # Structure 1
    "palegreen",    # Structure 2
    "lightorange",  # Structure 3
    "lightblue",    # Structure 4
    "wheat",        # Structure 5
    "palecyan",     # Structure 6
    "lightpink",    # Structure 7
    "paleyellow",   # Structure 8
]
