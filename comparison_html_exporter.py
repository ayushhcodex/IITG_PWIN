"""
comparison_html_exporter.py — Multi-PDB 3Dmol.js Comparison Viewer
===================================================================

Generates a self-contained HTML file that overlays multiple aligned PDB
structures in a single 3Dmol.js viewer and highlights N-hop water bridges
for each structure with distinct colours.

Part of the IITG-PWIN conservation analysis pipeline.
"""

import os
import pandas as pd

from config import CONSERVATION_OUTPUT_DIR

# Palette assigned to successive structures (up to 4)
_STRUCTURE_COLORS = [
    "#FF6B6B",  # coral
    "#4ECDC4",  # teal
    "#FFD93D",  # gold
    "#A06CD5",  # violet
]

COLOR_HBOND = "#f1c40f"  # yellow dashes for H-bonds


class ComparisonHTMLExporter:
    """Creates an interactive multi-PDB 3Dmol.js comparison viewer."""

    def __init__(self, pdb_paths: dict, results_by_pdb: dict):
        """
        Parameters
        ----------
        pdb_paths : dict
            {pdb_name: absolute_path_to_aligned_pdb_file}
        results_by_pdb : dict
            Each key is a PDB name.  Each value has:
              - bridge_info : dict with 'hop_sets' (dict of N-hop sets)
              - edges_df    : DataFrame with donor_label, acceptor_label,
                donor_x, donor_y, donor_z, acceptor_x, acceptor_y,
                acceptor_z, distance_A
        """
        self.pdb_paths = pdb_paths
        self.results_by_pdb = results_by_pdb

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_water_label(label: str):
        """
        Parses a water label like 'WAT_301_A' into (resid, chain).
        Returns None on failure.
        """
        parts = label.split("_")
        if len(parts) >= 3:
            try:
                return {"resi": int(parts[1]), "chain": parts[2]}
            except ValueError:
                return None
        return None

    @staticmethod
    def _escape_for_js(pdb_str: str) -> str:
        """Escape backticks and dollar signs for JS template literals."""
        return pdb_str.replace('`', '\\`').replace('$', '\\$')

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def export(self, output_path: str = None) -> str:
        """
        Generates a self-contained HTML file with a 3Dmol.js comparison viewer.

        Parameters
        ----------
        output_path : str, optional
            Where to write the file.  Defaults to
            ``output/conservation/nhop_comparison_3d.html``.

        Returns
        -------
        str
            Absolute path to the written HTML file.
        """
        if output_path is None:
            os.makedirs(CONSERVATION_OUTPUT_DIR, exist_ok=True)
            output_path = os.path.join(
                CONSERVATION_OUTPUT_DIR, "nhop_comparison_3d.html"
            )

        print("\n" + "=" * 60)
        print("  IITG-PWIN | Exporting Comparison HTML 3D Viewer")
        print("=" * 60)

        pdb_names = list(self.pdb_paths.keys())

        # --- 1. Read PDB file contents & build per-model metadata ---------
        pdb_blocks_js = ""          # JS array entries (template literals)
        toggle_buttons_html = ""    # header buttons
        legend_items_html = ""      # info-panel legend rows
        bridge_counts_html = ""     # info-panel counts
        js_styles = ""              # viewer.setStyle calls
        js_bonds = ""               # viewer.addCylinder calls

        for idx, pdb_name in enumerate(pdb_names):
            color = _STRUCTURE_COLORS[idx % len(_STRUCTURE_COLORS)]
            pdb_file = self.pdb_paths[pdb_name]

            # Read & escape PDB text
            with open(pdb_file, "r") as fh:
                raw = fh.read()
            escaped = self._escape_for_js(raw)
            pdb_blocks_js += f"            `{escaped}`,\n"

            # Retrieve N-hop bridge sets and edges
            info = self.results_by_pdb[pdb_name]
            hop_sets = info["bridge_info"].get("hop_sets", {})
            all_bridges = set()
            for h, bset in hop_sets.items():
                all_bridges.update(bset)
                
            edges_df = info.get("edges_df", pd.DataFrame())

            n_bridges = len(all_bridges)

            # ---- Toggle button ----
            active_class = " active" if idx == 0 else ""
            toggle_buttons_html += (
                f'        <button class="toggle-btn{active_class}" '
                f'data-idx="{idx}" '
                f'style="--btn-color:{color};" '
                f'onclick="toggleModel({idx}, this)">'
                f'{pdb_name}</button>\n'
            )

            # ---- Legend item ----
            legend_items_html += (
                f'        <div class="legend-item">'
                f'<div class="color-box" style="background:{color};"></div>'
                f'{pdb_name}</div>\n'
            )

            # ---- Bridge count ----
            bridge_counts_html += (
                f'        <div class="bridge-count">'
                f'<span class="count-dot" style="background:{color};"></span>'
                f'{pdb_name}: <strong>{n_bridges}</strong> bridge'
                f'{"s" if n_bridges != 1 else ""}</div>\n'
            )

            # Note: We removed js_styles generation here. It is handled entirely by rebuildStyles() now.

            # ---- H-bond dashes for edges touching bridge waters -----------
            if not edges_df.empty and len(all_bridges) > 0:
                for _, edge in edges_df.iterrows():
                    donor_lbl = str(edge.get("donor_label", ""))
                    acceptor_lbl = str(edge.get("acceptor_label", ""))

                    # At least one end must be a bridge water
                    if donor_lbl not in all_bridges and acceptor_lbl not in all_bridges:
                        continue

                    dx = edge.get("donor_x")
                    dy = edge.get("donor_y")
                    dz = edge.get("donor_z")
                    ax = edge.get("acceptor_x")
                    ay = edge.get("acceptor_y")
                    az = edge.get("acceptor_z")

                    # Skip if coordinates are missing
                    if pd.isna(dx) or pd.isna(ax):
                        continue

                    js_bonds += (
                        f"            cylinders.push(viewer.addCylinder("
                        f"{{start: {{x:{dx}, y:{dy}, z:{dz}}}, "
                        f"end: {{x:{ax}, y:{ay}, z:{az}}}, "
                        f"radius: 0.06, dashed: true, "
                        f"hidden: (modelVisible[{idx}] === false), "
                        f"color: '{COLOR_HBOND}', "
                        f"fromCap: 0, toCap: 0}}));\n"
                        f"            cylinderModel.push({idx});\n"
                    )

        # --- 2. Assemble the full HTML -----------------------------------
        html = f"""\
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>IITG-PWIN | N-Hop Bridge Comparison</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/jquery/3.6.0/jquery.min.js"></script>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            overflow: hidden;
            background: #ffffff;
        }}

        /* ---- header bar ---- */
        #header {{
            height: 56px;
            background: #f8f9fa;
            display: flex;
            align-items: center;
            padding: 0 24px;
            gap: 12px;
            z-index: 20;
            position: relative;
            box-shadow: 0 2px 12px rgba(0,0,0,0.1);
        }}
        #header .title {{
            color: #1e293b;
            font-size: 15px;
            font-weight: 600;
            margin-right: 20px;
            white-space: nowrap;
        }}

        /* ---- toggle buttons ---- */
        .toggle-btn {{
            padding: 6px 18px;
            border: 2px solid var(--btn-color);
            border-radius: 20px;
            background: transparent;
            color: var(--btn-color);
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.25s ease;
            outline: none;
        }}
        .toggle-btn.active {{
            background: var(--btn-color);
            color: #fff;
            box-shadow: 0 0 12px color-mix(in srgb, var(--btn-color) 50%, transparent);
        }}
        .toggle-btn:hover {{
            opacity: 0.85;
        }}

        /* ---- viewer layout ---- */
        #main-content {{
            display: flex;
            flex-direction: column;
            height: calc(100vh - 56px);
            width: 100vw;
        }}

        #viewer-container {{
            flex-grow: 1;
            width: 100vw;
            position: relative;
        }}

        /* ---- info panel ---- */
        #info-panel {{
            width: 100vw;
            background: #f8f9fa;
            border-bottom: 1px solid rgba(0,0,0,0.1);
            padding: 10px 20px;
            z-index: 15;
            color: #334155;
            display: flex;
            flex-direction: row;
            flex-wrap: wrap;
            align-items: center;
            gap: 15px;
            box-sizing: border-box;
        }}
        .header-group {{ display: flex; flex-direction: column; margin-right: 5px; }}
        #info-panel h2 {{
            font-size: 16px;
            margin-bottom: 2px;
            color: #0f172a;
        }}
        #info-panel .subtitle {{
            font-size: 11px;
            color: #64748b;
            margin-bottom: 0;
        }}
        .legend-group {{
            display: flex; flex-direction: row; align-items: center; gap: 12px;
            border-left: 1px solid rgba(0,0,0,0.1); padding-left: 15px;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            font-size: 12px;
            font-weight: 500;
        }}
        .color-box {{
            width: 14px;
            height: 14px;
            border-radius: 4px;
            margin-right: 6px;
            flex-shrink: 0;
        }}
        .bridge-count {{
            display: flex;
            align-items: center;
            font-size: 12px;
        }}
        .count-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 6px;
            flex-shrink: 0;
        }}
        .section-label {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #8e8ea0;
            margin-right: 8px;
        }}
        .controls-hint {{
            padding-left: 15px;
            border-left: 1px solid rgba(0,0,0,0.1);
            font-size: 11px;
            color: #6c6c80;
            display: flex;
            gap: 10px;
        }}
    </style>
</head>
<body>
    <!-- ---- Header bar with toggles ---- -->
    <div id="header">
        <span class="title">PWIN Comparison</span>
{toggle_buttons_html}
    </div>

    <div id="main-content">
        <!-- ---- Info panel ---- -->
        <div id="info-panel">
            <div class="header-group">
                <h2>PWIN N-Hop Bridge Comparison</h2>
                <p class="subtitle">Multi-structure overlay</p>
            </div>
    
            <div class="legend-group">
                <span class="section-label">Structures:</span>
    {legend_items_html}
            </div>
            
            <div class="legend-group">
                <span class="section-label">Bridging Waters:</span>
    {bridge_counts_html}
            </div>
            
            <div class="controls-hint">
                <span><strong>Left Click:</strong> Rotate</span>
                <span><strong>Scroll:</strong> Zoom</span>
                <span><strong>Right Click:</strong> Pan</span>
            </div>
        </div>
    
        <!-- ---- 3Dmol viewer ---- -->
        <div id="viewer-container"></div>
    </div>

    <script>
        // ---- Global state ----
        var modelVisible = [];   // boolean per model
        var cylinders = [];      // cylinder shape references
        var cylinderModel = [];  // which model index each cylinder belongs to
        var viewer;
        var numModels = {len(pdb_names)};

        $(document).ready(function() {{
            // 1. Initialise viewer
            viewer = $3Dmol.createViewer("viewer-container", {{
                backgroundColor: "white"
            }});

            // 2. Embed PDB data
            var pdbTexts = [
{pdb_blocks_js}
            ];

            for (var i = 0; i < pdbTexts.length; i++) {{
                viewer.addModel(pdbTexts[i], "pdb");
                modelVisible.push(i === 0);
            }}

            // 3. Hide everything first
            viewer.setStyle({{}}, {{cross: {{hidden: true}}}});

            // 4. Add H-bond dashes (they will respect modelVisible)
{js_bonds}
            // 5. Apply per-model styles for the initially visible models
            rebuildStyles();

            // Hover labels to show residue information
            viewer.setHoverable({{}}, true, 
                function(atom, viewer, event, container) {{
                    if (!atom.label) {{
                        var text = atom.resn + " " + atom.resi + (atom.chain ? ":" + atom.chain : "");
                        atom.label = viewer.addLabel(text, {{
                            position: atom, 
                            backgroundColor: 'rgba(0,0,0,0.8)', 
                            fontColor: 'white', 
                            fontSize: 14, 
                            backgroundOpacity: 0.8
                        }});
                    }}
                }},
                function(atom, viewer) {{
                    if (atom.label) {{
                        viewer.removeLabel(atom.label);
                        delete atom.label;
                    }}
                }}
            );

            // 6. Render
            viewer.zoomTo();
            viewer.render();
        }});

        // ---- Toggle logic ----
        function toggleModel(idx, btn) {{
            modelVisible[idx] = !modelVisible[idx];

            if (modelVisible[idx]) {{
                btn.classList.add("active");
            }} else {{
                btn.classList.remove("active");
            }}

            // Re-apply styles: hide or show atoms in this model
            if (!modelVisible[idx]) {{
                viewer.setStyle({{model: idx}}, {{cross: {{hidden: true}}}});
            }} else {{
                // Re-trigger full style rebuild for this model.
                // We call the same style-setting code via a helper.
                rebuildStyles();
            }}

            // Toggle cylinder visibility
            for (var c = 0; c < cylinders.length; c++) {{
                if (cylinderModel[c] === idx) {{
                    cylinders[c].updateStyle({{hidden: !modelVisible[idx]}});
                }}
            }}

            viewer.render();
        }}

        function rebuildStyles() {{
            // Reset hidden models
            for (var i = 0; i < numModels; i++) {{
                if (!modelVisible[i]) {{
                    viewer.setStyle({{model: i}}, {{cross: {{hidden: true}}}});
                }}
            }}
            // Re-apply visible model styles (inline from generation)
            applyVisibleStyles();
        }}

        function applyVisibleStyles() {{
            /* Re-applies the generated setStyle calls, but only for
               models whose visibility flag is true.  We regenerate
               the exact same calls that were emitted at build time. */
{_build_reapply_js(pdb_names, self.results_by_pdb)}
        }}
    </script>
</body>
</html>
"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)

        print(f"  → Comparison HTML Viewer saved to: {output_path}")
        return output_path


# ------------------------------------------------------------------
# Module-level helper used *inside* the f-string above.
# It is called at HTML-generation time and returns a JS snippet.
# ------------------------------------------------------------------

def _build_reapply_js(pdb_names, results_by_pdb) -> str:
    """Return JS lines that re-apply cartoon + sphere styles for visible models."""
    lines = []
    for idx, pdb_name in enumerate(pdb_names):
        color = _STRUCTURE_COLORS[idx % len(_STRUCTURE_COLORS)]
        info = results_by_pdb[pdb_name]
        hop_sets = info["bridge_info"].get("hop_sets", {})
        all_bridges = set()
        for h, bset in hop_sets.items():
            all_bridges.update(bset)

        guard_open = f"            if (modelVisible[{idx}]) {{"
        guard_close = "            }"

        lines.append(guard_open)

        # Cartoon (lower opacity to reduce visual noise)
        lines.append(
            f"                viewer.setStyle({{model: {idx}}}, "
            f"{{cartoon: {{color: '{color}', opacity: 0.6}}}});"
        )

        # Hide all waters initially
        lines.append(
            f"                viewer.setStyle("
            f"{{model: {idx}, resn: ['HOH','WAT','TIP3','TIP4','SPC']}}, "
            f"{{cross: {{hidden: true}}}});"
        )

        # Show bridge waters with size scaling based on Hop depth
        for h, bset in hop_sets.items():
            radius = 1.2 if h == 1 else 0.9 if h == 2 else 0.7 if h == 3 else 0.5 if h == 4 else 0.4
            for wlabel in sorted(bset):
                parsed = ComparisonHTMLExporter._parse_water_label(wlabel)
                if parsed is None:
                    continue
                resi = parsed["resi"]
                chain = parsed["chain"]
                lines.append(
                    f"                viewer.setStyle("
                    f"{{model: {idx}, resi: {resi}, chain: '{chain}', "
                    f"resn: ['HOH','WAT','TIP3','TIP4','SPC']}}, "
                    f"{{sphere: {{color: '{color}', radius: {radius}}}}});"
                )

        lines.append(guard_close)

    return "\n".join(lines)
