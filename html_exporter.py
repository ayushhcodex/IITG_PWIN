import os
import pandas as pd
import json

from config import OUTPUT_DIR, BRIDGE_CHART_COLORS

class HTMLExporter:
    def __init__(self, pdb_path: str, bridge_df: pd.DataFrame, edges_df: pd.DataFrame):
        self.pdb_path = pdb_path
        self.bridge_df = bridge_df
        self.edges_df = edges_df

    def _parse_label(self, label: str):
        """
        Parses a node label into a dictionary with resn, resid, chain.
        Example: ASP_121_A -> {'resn': 'ASP', 'resi': 121, 'chain': 'A', 'label': 'ASP_121_A'}
        """
        parts = label.split("_")
        if len(parts) >= 3:
            return {"resn": parts[0], "resi": int(parts[1]), "chain": parts[2], "label": label}
        return None

    def export(self, output_path: str = None) -> str:
        """
        Generates a self-contained HTML file containing a 3Dmol.js viewer.
        """
        if output_path is None:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            output_path = os.path.join(OUTPUT_DIR, "bridge_network.html")
            
        print("\n" + "="*60)
        print("  IITG-PWIN | Step 6: Exporting HTML 3D Viewer")
        print("="*60)
        
        # 1. Read raw PDB contents
        with open(self.pdb_path, 'r') as f:
            pdb_str = f.read()
            
        # Escape special JS template literal characters
        pdb_str = pdb_str.replace('`', '\\`').replace('$', '\\$')
        
        # 2. Identify relevant nodes from the bridge classification (any N-Hop)
        
        # Check if bridge_df is empty or missing classification
        if "classification" not in self.bridge_df.columns:
            print("  → No classification data available for 3D viewer.")
            return None
            
        mask = self.bridge_df["classification"].astype(str).str.contains("-Hop Bridge")
        relevant_bridges = self.bridge_df[mask]
        
        if relevant_bridges.empty:
            print("  → No bridges found to visualize in 3D.")
            return None
            
        water_nodes = []
        protein_nodes = []
        ligand_nodes = []
        
        for _, row in relevant_bridges.iterrows():
            # Add bridging water
            w_label = str(row["water_label"]).strip()
            w_class = str(row["classification"]).strip()
            w_node = self._parse_label(w_label)
            if w_node:
                w_node["hop_class"] = w_class
                water_nodes.append(w_node)
            
            # Add protein partners
            p_parts = str(row.get("protein_partners", "")).split(";")
            for p in p_parts:
                p = p.strip()
                if p:
                    protein_nodes.append(self._parse_label(p))
                    
            # Add ligand/DNA partners
            l_parts = str(row.get("ligand_partners", "")).split(";")
            for l in l_parts:
                l = l.strip()
                if l:
                    ligand_nodes.append(self._parse_label(l))
                    
        # Remove Nones and get unique node dictionaries by label
        unique_nodes = {}
        for n in water_nodes + protein_nodes + ligand_nodes:
            if n and n["label"] not in unique_nodes:
                unique_nodes[n["label"]] = n
            elif n and "hop_class" in n and "hop_class" not in unique_nodes[n["label"]]:
                unique_nodes[n["label"]]["hop_class"] = n["hop_class"]
                
        # Split back into categories for visualization coloring
        final_water_nodes = [n for n in unique_nodes.values() if n["resn"] in ["HOH", "WAT"]]
        final_protein_nodes = [n for n in unique_nodes.values() if n["resn"] not in ["HOH", "WAT"] and n in protein_nodes]
        final_ligand_nodes = [n for n in unique_nodes.values() if n["resn"] not in ["HOH", "WAT"] and n not in protein_nodes]
        
        all_relevant_labels = set(unique_nodes.keys())
        
        # 3. Identify relevant edges for drawing precise H-bond dashes
        mask = self.edges_df["donor_label"].isin(all_relevant_labels) & self.edges_df["acceptor_label"].isin(all_relevant_labels)
        relevant_edges = self.edges_df[mask]
        
        # 4. Generate the Javascript configuration strings
        js_styles = ""
        js_labels = ""
        
        # Color palettes matching our PNG output
        COLOR_PROTEIN = "#4A90D9"  # Blue
        COLOR_WATER   = "#ff7f0e"  # Orange
        COLOR_LIGAND  = "#FF6B6B"  # Red
        COLOR_HBOND   = "#f1c40f"  # Yellow

        # Protein nodes
        for n in final_protein_nodes:
            js_styles += f"            viewer.setStyle({{resi: [{n['resi']}], chain: '{n['chain']}'}}, {{stick: {{color: '{COLOR_PROTEIN}', radius: 0.2}}}});\n"
            js_labels += f"            addResLabel({n['resi']}, '{n['resn']}', '{n['chain']}');\n"

        # Ligand / DNA nodes
        for n in final_ligand_nodes:
            js_styles += f"            viewer.setStyle({{resi: [{n['resi']}], chain: '{n['chain']}'}}, {{stick: {{color: '{COLOR_LIGAND}', radius: 0.25}}}});\n"
            js_labels += f"            addResLabel({n['resi']}, '{n['resn']}', '{n['chain']}');\n"

        # Water nodes
        for n in final_water_nodes:
            hop_class = n.get("hop_class", "")
            if "1-Hop" in hop_class:
                w_color, w_rad, hop_num = "#ff7f0e", 1.2, 1
            elif "2-Hop" in hop_class:
                w_color, w_rad, hop_num = "#2ca02c", 0.9, 2
            elif "3-Hop" in hop_class:
                w_color, w_rad, hop_num = "#e377c2", 0.7, 3
            elif "4-Hop" in hop_class:
                w_color, w_rad, hop_num = "#8c564b", 0.5, 4
            else:
                w_color, w_rad, hop_num = "#7f7f7f", 0.4, 5
                
            js_styles += f"            if (window.hopVisible[{hop_num}]) {{\n"
            js_styles += f"                viewer.setStyle({{resi: [{n['resi']}], chain: '{n['chain']}'}}, {{sphere: {{color: '{w_color}', radius: {w_rad}}}}});\n"
            js_styles += f"            }}\n"
            
            js_labels += f"            if (window.hopVisible[{hop_num}]) {{\n"
            js_labels += f"                addResLabel({n['resi']}, 'WAT', '{n['chain']}');\n"
            js_labels += f"            }}\n"

        # H-Bond Dashes
        js_bonds = "\n            // Add precise H-bond dashes\n"
        for _, edge in relevant_edges.iterrows():
            dx, dy, dz = edge.get("donor_x"), edge.get("donor_y"), edge.get("donor_z")
            ax, ay, az = edge.get("acceptor_x"), edge.get("acceptor_y"), edge.get("acceptor_z")
            
            # Check if coordinates exist (they will after our hbond_detector upgrade)
            if pd.notna(dx) and pd.notna(ax):
                # Determine max hop level for this edge so we can hide it if the water is hidden
                edge_hops = []
                for lbl in [str(edge.get("donor_label", "")), str(edge.get("acceptor_label", ""))]:
                    if lbl in unique_nodes and "hop_class" in unique_nodes[lbl]:
                        hc = unique_nodes[lbl]["hop_class"]
                        if "1-Hop" in hc: edge_hops.append(1)
                        elif "2-Hop" in hc: edge_hops.append(2)
                        elif "3-Hop" in hc: edge_hops.append(3)
                        elif "4-Hop" in hc: edge_hops.append(4)
                        elif "Exclusive" not in hc and "Direct" not in hc: edge_hops.append(5)
                
                max_hop = max(edge_hops) if edge_hops else 1
                js_bonds += f"            if (window.hopVisible[{max_hop}]) {{\n"
                js_bonds += f"                viewer.addCylinder({{start: {{x:{dx}, y:{dy}, z:{dz}}}, end: {{x:{ax}, y:{ay}, z:{az}}}, radius: 0.06, dashed: true, color: '{COLOR_HBOND}'}});\n"
                js_bonds += f"            }}\n"

        # List of all resis to zoom to
        zoom_resis = ",".join([str(n['resi']) for n in unique_nodes.values()])

        # 5. Build full HTML file
        html_template = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>IITG-PWIN | 3D Bridge Network Viewer</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/jquery/3.6.0/jquery.min.js"></script>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <style>
        body {{ margin: 0; padding: 0; background-color: #f8f9fa; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; overflow: hidden; display: flex; flex-direction: column; height: 100vh; }}
        #info-panel {{ 
            width: 100%;
            background: #ffffff; 
            padding: 10px 20px; 
            box-shadow: 0 2px 10px rgba(0,0,0,0.05); 
            z-index: 10; border-bottom: 1px solid #eee;
            display: flex;
            flex-direction: row;
            flex-wrap: wrap;
            align-items: center;
            gap: 20px;
            box-sizing: border-box;
        }}
        #container {{ flex-grow: 1; width: 100%; position: relative; }}
        .header-group {{ display: flex; flex-direction: column; }}
        h2 {{ margin: 0 0 2px 0; font-size: 18px; color: #2c3e50; }}
        p.subtitle {{ margin: 0; font-size: 12px; color: #7f8c8d; }}
        .legend-item {{ display: flex; align-items: center; font-size: 13px; color: #34495e; font-weight: 500; }}
        .color-box {{ width: 16px; height: 16px; border-radius: 4px; margin-right: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.2);}}
        .filter-group {{ display: flex; gap: 12px; margin-left: auto; padding-right: 20px; align-items: center; border-left: 1px solid #eee; padding-left: 15px; }}
        .filter-group label {{ font-size: 13px; font-weight: 500; color: #2c3e50; cursor: pointer; display: flex; align-items: center; gap: 4px; }}
        .controls-hint {{ padding-left: 15px; border-left: 1px solid #eee; font-size: 11px; color: #95a5a6; display: flex; gap: 10px; }}
    </style>
</head>
<body>
    <div id="info-panel">
        <div class="header-group">
            <h2>PWIN Bridge Network</h2>
            <p class="subtitle">Interactive 3D Visualization</p>
        </div>
        
        <div class="legend-item">
            <div class="color-box" style="background:{COLOR_PROTEIN};"></div>
            Protein
        </div>
        <div class="legend-item">
            <div class="color-box" style="background:{COLOR_WATER}; border-radius:50%;"></div>
            Bridging Water
        </div>
        <div class="legend-item">
            <div class="color-box" style="background:{COLOR_LIGAND};"></div>
            Ligand/DNA
        </div>
        <div class="legend-item">
            <div class="color-box" style="background:{COLOR_HBOND}; height:4px; border-radius:2px;"></div>
            H-Bond
        </div>
        
        <div class="filter-group">
            <label><input type="checkbox" checked onchange="toggleHop(1, this.checked)"> 1-Hop</label>
            <label><input type="checkbox" checked onchange="toggleHop(2, this.checked)"> 2-Hop</label>
            <label><input type="checkbox" checked onchange="toggleHop(3, this.checked)"> 3-Hop</label>
            <label><input type="checkbox" checked onchange="toggleHop(4, this.checked)"> 4-Hop</label>
        </div>
        
        <div class="controls-hint">
            <span><strong>Left Click:</strong> Rotate</span>
            <span><strong>Scroll:</strong> Zoom</span>
            <span><strong>Right Click:</strong> Pan</span>
        </div>
    </div>
    
    <div id="container"></div>

    <script>
        window.hopVisible = {{1: true, 2: true, 3: true, 4: true, 5: true}};
        
        $(document).ready(function() {{
            // 1. Initialize viewer
            window.viewer = $3Dmol.createViewer("container", {{ backgroundColor: "white" }});
            
            // 2. Load embedded PDB data
            let pdbData = `{pdb_str}`;
            viewer.addModel(pdbData, "pdb");
            
            // Helper function for nice labels
            window.addResLabel = function(resi, resn, chain) {{
                viewer.addResLabels({{resi: [resi], chain: chain}}, {{
                    fontColor: '#2c3e50',
                    font: 'sans-serif',
                    fontSize: 12,
                    showBackground: true,
                    backgroundColor: 'white',
                    backgroundOpacity: 0.9,
                    borderThickness: 1,
                    borderColor: '#bdc3c7',
                    inFront: true
                }});
            }};

            window.rebuildStyles = function() {{
                // 3. Hide everything
                viewer.setStyle({{}}, {{ cross: {{ hidden: true }} }});
                viewer.removeAllLabels();
                viewer.removeAllShapes();
                
                // 4. Apply Styles
{js_styles}
                // 5. Add Labels
{js_labels}
{js_bonds}
                viewer.render();
            }};
            
            window.toggleHop = function(hopNum, isChecked) {{
                window.hopVisible[hopNum] = isChecked;
                rebuildStyles();
            }};
            
            rebuildStyles();
            
            // 6. Zoom to Network
            viewer.zoomTo({{resi: [{zoom_resis}]}});
            viewer.render();
        }});
    </script>
</body>
</html>
"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_template)
            
        print(f"  → Interactive HTML Viewer saved to: {output_path}")
        return output_path
