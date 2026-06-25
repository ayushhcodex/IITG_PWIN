import networkx as nx
from config import DATA_DIR
import os

from pdb_parser import PDBParser
from hbond_detector import HBondDetector
from graph_builder import GraphBuilder

# Parse
parser = PDBParser('data/3C2I.pdb')
protein_df, water_df, ligand_df = parser.parse()

# Detect Hbonds
detector = HBondDetector(protein_df, water_df, ligand_df)
edges_df = detector.detect()

# Build Graph
builder = GraphBuilder(protein_df, water_df, ligand_df, edges_df)
G = builder.build()

# OLD LOGIC
water_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "water"]
p_bonded_waters = set()
l_bonded_waters = set()
for u, v, data in G.edges(data=True):
    type_u = G.nodes[u].get("node_type")
    type_v = G.nodes[v].get("node_type")
    if type_u == "protein" and type_v == "water": p_bonded_waters.add(v)
    elif type_v == "protein" and type_u == "water": p_bonded_waters.add(u)
    if type_u == "ligand" and type_v == "water": l_bonded_waters.add(v)
    elif type_v == "ligand" and type_u == "water": l_bonded_waters.add(u)

hop1_old = p_bonded_waters & l_bonded_waters
candidate_excl_pw = p_bonded_waters - hop1_old
candidate_excl_lw = l_bonded_waters - hop1_old

hop2_old = set()
for u, v, data in G.edges(data=True):
    if data.get("bond_type") == "water-water":
        if (u in candidate_excl_pw and v in candidate_excl_lw) or \
           (v in candidate_excl_pw and u in candidate_excl_lw):
            hop2_old.add(u)
            hop2_old.add(v)

excl_pw_old = candidate_excl_pw - hop2_old
excl_lw_old = candidate_excl_lw - hop2_old

print("--- OLD LOGIC ---")
print("1-hop:", len(hop1_old))
print("2-hop:", len(hop2_old))
print("Excl PW:", len(excl_pw_old))
print("Excl LW:", len(excl_lw_old))

# NEW LOGIC (BFS)
from collections import deque
protein_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "protein"]
ligand_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "ligand"]

def compute_water_distances(sources):
    dist = {}
    queue = deque()
    for s in sources:
        dist[s] = 0
        queue.append(s)
    while queue:
        u = queue.popleft()
        for v in G.neighbors(u):
            if G.nodes[v].get("node_type") == "water" and v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist

dist_P = compute_water_distances(protein_nodes)
dist_L = compute_water_distances(ligand_nodes)

hop_counts = {}
excl_pw_new = set()
excl_lw_new = set()

for w in water_nodes:
    d_p = dist_P.get(w)
    d_l = dist_L.get(w)
    if d_p is not None and d_l is not None:
        hop = d_p + d_l - 1
        hop_counts[hop] = hop_counts.get(hop, 0) + 1
    elif d_p is not None:
        excl_pw_new.add(w)
    elif d_l is not None:
        excl_lw_new.add(w)

print("\n--- NEW LOGIC ---")
for h in sorted(hop_counts.keys()):
    print(f"{h}-hop:", hop_counts[h])
print("Excl PW:", len(excl_pw_new))
print("Excl LW:", len(excl_lw_new))

