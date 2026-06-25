"""
pymol_exporter.py — PyMOL Script Generator for IITG-PWIN Conservation
======================================================================

Generates a PyMOL `.pml` script that:
    1. Loads all input PDB structures
    2. Aligns them to the reference structure
    3. Highlights conserved water molecules (magenta spheres)
    4. Shows their interacting protein residues and ligands
    5. Draws hydrogen-bond dashes for conserved bridges

Usage:
    exporter = PyMOLExporter(pdb_paths, conservation_result, results_by_pdb)
    exporter.export()

The generated .pml script can be opened in PyMOL with:
    pymol conserved_bridges.pml
"""

import os

from config import (
    CONSERVATION_OUTPUT_DIR,
    PYMOL_COLORS,
    HBOND_DISTANCE_CUTOFF,
    PYMOL_STRUCTURE_COLORS,
)


class PyMOLExporter:
    """
    Generates a PyMOL .pml script for visualizing conserved bridges.

    Usage:
        exporter = PyMOLExporter(pdb_paths, conservation_result, results_by_pdb)
        script_path = exporter.export()
    """

    def __init__(
        self,
        pdb_paths: dict,
        conservation_result: dict,
        results_by_pdb: dict,
        reference_name: str = None,
    ):
        """
        Parameters
        ----------
        pdb_paths : dict
            { pdb_name : absolute_path_to_pdb_file }
        conservation_result : dict
            Output from ConservationAnalyzer.analyze()
        results_by_pdb : dict
            { pdb_name : { 'edges_df': ..., 'bridge_info': ..., ... } }
        reference_name : str, optional
            Name of the reference PDB. Defaults to the first key.
        """
        self.pdb_paths = pdb_paths
        self.conservation_result = conservation_result
        self.results_by_pdb = results_by_pdb
        self.pdb_names = list(pdb_paths.keys())
        self.reference = reference_name or self.pdb_names[0]
        self.targets = [n for n in self.pdb_names if n != self.reference]

    # ── internal: generate a safe PyMOL object name from a PDB name ──────────

    @staticmethod
    def _safe_name(pdb_name: str) -> str:
        """Make a PDB name safe for PyMOL object naming."""
        return pdb_name.replace("-", "_").replace(".", "_").replace(" ", "_")

    # ── internal: parse water residue ID from label ──────────────────────────

    @staticmethod
    def _parse_water_resid(water_label: str) -> int:
        """Extract residue ID from a water label like 'WAT_301_A'."""
        parts = water_label.split("_")
        if len(parts) >= 2:
            try:
                return int(parts[1])
            except ValueError:
                pass
        return -1

    @staticmethod
    def _parse_chain(label: str) -> str:
        """Extract chain ID from a label like 'WAT_301_A' or 'ALA_42_A'."""
        parts = label.split("_")
        if len(parts) >= 3:
            return parts[2]
        return "A"

    @staticmethod
    def _parse_resname(label: str) -> str:
        """Extract residue name from a label like 'ALA_42_A'."""
        parts = label.split("_")
        if parts:
            return parts[0]
        return ""

    @staticmethod
    def _parse_resid(label: str) -> int:
        """Extract residue ID from a label like 'ALA_42_A'."""
        parts = label.split("_")
        if len(parts) >= 2:
            try:
                return int(parts[1])
            except ValueError:
                pass
        return -1

    # ── PUBLIC METHOD — export the PyMOL script ──────────────────────────────

    def export(self, output_path: str = None) -> str:
        """
        Generate and write the PyMOL .pml script.

        Parameters
        ----------
        output_path : str, optional
            Where to save the .pml file. Defaults to
            output/conservation/conserved_bridges.pml

        Returns
        -------
        str : path to the generated .pml file
        """
        print("\n" + "=" * 60)
        print("  IITG-PWIN | PyMOL Script Generation")
        print("=" * 60)

        if output_path is None:
            os.makedirs(CONSERVATION_OUTPUT_DIR, exist_ok=True)
            output_path = os.path.join(CONSERVATION_OUTPUT_DIR, "conserved_bridges.pml")

        conserved_waters = self.conservation_result.get("conserved_waters", [])
        summary = self.conservation_result.get("summary", {})

        lines = []
        lines.append("# " + "=" * 58)
        lines.append("# IITG-PWIN — Conserved Water Bridge Visualization")
        lines.append(f"# Reference: {self.reference}")
        lines.append(f"# Targets  : {', '.join(self.targets)}")
        lines.append(f"# Conserved waters: {len(conserved_waters)}")
        lines.append("# " + "=" * 58)
        lines.append("")

        # ── 1. Load all structures ────────────────────────────────────────────
        lines.append("# ── Load Structures ──")
        for pdb_name, pdb_path in self.pdb_paths.items():
            safe = self._safe_name(pdb_name)
            abs_path = os.path.abspath(pdb_path)
            lines.append(f"load {abs_path}, {safe}")
        lines.append("")

        # ── 2. Align targets to reference ─────────────────────────────────────
        lines.append("# ── Align Targets to Reference ──")
        ref_safe = self._safe_name(self.reference)
        for target in self.targets:
            tgt_safe = self._safe_name(target)
            lines.append(f"align {tgt_safe}, {ref_safe}")
        lines.append("")

        # ── 3. Base styling ───────────────────────────────────────────────────
        lines.append("# ── Base Styling ──")
        lines.append("bg_color white")
        lines.append("set ray_shadow, 0")
        lines.append("set cartoon_fancy_helices, 1")
        lines.append("set cartoon_smooth_loops, 1")
        lines.append("")

        # Show cartoon for all, hide everything else
        lines.append("hide everything, all")
        for i, pdb_name in enumerate(self.pdb_names):
            safe = self._safe_name(pdb_name)
            lines.append(f"show cartoon, {safe} and polymer")
            if i == 0:
                lines.append(f"color {PYMOL_COLORS['protein_cartoon']}, {safe} and polymer")
            else:
                # Use a slightly different color for each target to distinguish them
                alt_colors = ["palegreen", "lightorange", "lightblue", "wheat", "palecyan"]
                color = alt_colors[i % len(alt_colors)]
                lines.append(f"color {color}, {safe} and polymer")
            lines.append(f"set cartoon_transparency, 0.5, {safe}")
        lines.append("")

        # ── 4. Show ligands ───────────────────────────────────────────────────
        lines.append("# ── Show Ligands ──")
        for pdb_name in self.pdb_names:
            safe = self._safe_name(pdb_name)
            lines.append(f"show sticks, {safe} and hetatm and not resn HOH")
            lines.append(f"color {PYMOL_COLORS['ligand']}, {safe} and hetatm and not resn HOH")
        lines.append("")

        # ── 5. Hide all waters first, then selectively show conserved ones ───
        lines.append("# ── Hide All Waters ──")
        lines.append("hide everything, resn HOH")
        lines.append("")

        # ── 6. Create selections and show conserved waters ────────────────────
        if conserved_waters:
            lines.append("# ── Conserved Waters ──")
            lines.append(f"# {len(conserved_waters)} conserved water(s) found")
            lines.append("")

            all_conserved_selection_parts = []

            for idx, cw in enumerate(conserved_waters):
                ref_label = cw["ref_label"]
                ref_resid = self._parse_water_resid(ref_label)
                ref_chain = self._parse_chain(ref_label)
                score = cw["conservation_score"]
                bridge_tag = " [BRIDGE-CONSERVED]" if cw["bridge_conserved"] else ""

                lines.append(f"# Water {idx + 1}: {ref_label} | score={score:.0%}{bridge_tag}")

                # Show the reference water
                ref_safe = self._safe_name(self.reference)
                sel_name = f"cw_{idx + 1}"
                ref_sel = f"{ref_safe} and resn HOH and resi {ref_resid}"
                lines.append(f"select {sel_name}_ref, {ref_sel}")
                lines.append(f"show spheres, {sel_name}_ref")
                lines.append(f"color {PYMOL_COLORS['conserved_water']}, {sel_name}_ref")
                lines.append(f"set sphere_scale, 0.4, {sel_name}_ref")
                all_conserved_selection_parts.append(f"{sel_name}_ref")

                # Show matched waters in targets
                matched_labels = cw.get("matched_labels", {})
                for tgt_name in self.targets:
                    tgt_label = matched_labels.get(tgt_name, "")
                    if tgt_label:
                        tgt_resid = self._parse_water_resid(tgt_label)
                        tgt_safe = self._safe_name(tgt_name)
                        tgt_sel = f"{tgt_safe} and resn HOH and resi {tgt_resid}"
                        tgt_sel_name = f"{sel_name}_{self._safe_name(tgt_name)}"
                        lines.append(f"select {tgt_sel_name}, {tgt_sel}")
                        lines.append(f"show spheres, {tgt_sel_name}")
                        lines.append(f"color {PYMOL_COLORS['conserved_water']}, {tgt_sel_name}")
                        lines.append(f"set sphere_scale, 0.35, {tgt_sel_name}")
                        all_conserved_selection_parts.append(tgt_sel_name)

                # Show interacting protein residues as sticks
                protein_partners = cw.get("ref_protein_partners", set())
                if protein_partners:
                    for pp in protein_partners:
                        pp_resid = self._parse_resid(pp)
                        pp_chain = self._parse_chain(pp)
                        if pp_resid > 0:
                            pp_sel = f"{ref_safe} and resi {pp_resid}"
                            lines.append(f"show sticks, {pp_sel}")
                            lines.append(f"color {PYMOL_COLORS['protein_cartoon']}, {pp_sel} and elem C")

                # Show interacting ligand residues
                ligand_partners = cw.get("ref_ligand_partners", set())
                if ligand_partners:
                    for lp in ligand_partners:
                        lp_resid = self._parse_resid(lp)
                        if lp_resid > 0:
                            lp_sel = f"{ref_safe} and resi {lp_resid}"
                            lines.append(f"show sticks, {lp_sel}")

                # Draw H-bond dashes from the reference water to its partners
                if protein_partners or ligand_partners:
                    all_partner_resids = []
                    for p in (protein_partners | ligand_partners):
                        rid = self._parse_resid(p)
                        if rid > 0:
                            all_partner_resids.append(str(rid))

                    if all_partner_resids:
                        partner_sel = f"{ref_safe} and resi {'+'.join(all_partner_resids)} and (elem N or elem O)"
                        water_sel = f"{sel_name}_ref and elem O"
                        dash_name = f"hb_{idx + 1}"
                        lines.append(
                            f"distance {dash_name}, {water_sel}, {partner_sel}, "
                            f"cutoff={HBOND_DISTANCE_CUTOFF}, mode=2"
                        )
                        lines.append(f"color {PYMOL_COLORS['hbond_dash']}, {dash_name}")
                        lines.append(f"hide labels, {dash_name}")

                lines.append("")

            # Create a combined selection of all conserved waters
            if all_conserved_selection_parts:
                combined = " or ".join(all_conserved_selection_parts)
                lines.append(f"select all_conserved_waters, {combined}")
                lines.append("deselect")
                lines.append("")

        else:
            lines.append("# No conserved waters found between these structures.")
            lines.append("")

        # ── 7. Final camera and display settings ──────────────────────────────
        lines.append("# ── Final View ──")
        lines.append("deselect")
        lines.append("zoom all")
        lines.append("set label_size, -0.3")
        lines.append("set dash_width, 2.0")
        lines.append("set dash_gap, 0.2")
        lines.append("set dash_length, 0.15")
        lines.append("set transparency, 0.4")
        lines.append("")

        # ── 8. Print summary to PyMOL console ─────────────────────────────────
        lines.append("# ── Summary ──")
        lines.append(f'print "IITG-PWIN Conservation Analysis"')
        lines.append(f'print "Reference   : {self.reference}"')
        lines.append(f'print "Targets     : {", ".join(self.targets)}"')
        lines.append(f'print "Conserved   : {len(conserved_waters)} waters"')
        n_bridge = sum(1 for cw in conserved_waters if cw.get("bridge_conserved"))
        lines.append(f'print "Bridge-cons.: {n_bridge} waters"')
        lines.append("")

        # ── Write the script ──────────────────────────────────────────────────
        script_content = "\n".join(lines)

        with open(output_path, "w") as f:
            f.write(script_content)

        print(f"  → PyMOL script saved to: {output_path}")
        print(f"  → Open with: pymol {output_path}")
        print("=" * 60 + "\n")

        return output_path

    def export_nhop_comparison(self, output_path: str = None) -> str:
        """
        Generate a PyMOL .pml script focused exclusively on N-hop bridge
        waters across all structures.

        Each structure's 1-hop waters are shown as spheres in a distinct
        color, with H-bond dashes to their protein/ligand partners.

        Parameters
        ----------
        output_path : str, optional
            Where to save the .pml file. Defaults to
            output/conservation/nhop_bridges_comparison.pml

        Returns
        -------
        str : path to the generated .pml file
        """
        print("\n" + "=" * 60)
        print("  IITG-PWIN | PyMOL N-Hop Bridge Comparison Script")
        print("=" * 60)

        if output_path is None:
            os.makedirs(CONSERVATION_OUTPUT_DIR, exist_ok=True)
            output_path = os.path.join(
                CONSERVATION_OUTPUT_DIR, "nhop_bridges_comparison.pml"
            )

        lines = []
        lines.append("# " + "=" * 58)
        lines.append("# IITG-PWIN — N-Hop Water Bridge Comparison")
        lines.append(f"# Structures: {', '.join(self.pdb_names)}")
        lines.append("# " + "=" * 58)
        lines.append("")

        # ── 1. Load all structures ────────────────────────────────────────────
        lines.append("# ── Load Structures ──")
        for pdb_name, pdb_path in self.pdb_paths.items():
            safe = self._safe_name(pdb_name)
            abs_path = os.path.abspath(pdb_path)
            lines.append(f"load {abs_path}, {safe}")
        lines.append("")

        # ── 2. Align targets to reference ─────────────────────────────────────
        lines.append("# ── Align Targets to Reference ──")
        ref_safe = self._safe_name(self.reference)
        for target in self.targets:
            tgt_safe = self._safe_name(target)
            lines.append(f"align {tgt_safe}, {ref_safe}")
        lines.append("")

        # ── 3. Base styling ───────────────────────────────────────────────────
        lines.append("# ── Base Styling ──")
        lines.append("bg_color white")
        lines.append("set ray_shadow, 0")
        lines.append("set cartoon_fancy_helices, 1")
        lines.append("set cartoon_smooth_loops, 1")
        lines.append("")
        lines.append("hide everything, all")

        for i, pdb_name in enumerate(self.pdb_names):
            safe = self._safe_name(pdb_name)
            color = PYMOL_STRUCTURE_COLORS[i % len(PYMOL_STRUCTURE_COLORS)]
            lines.append(f"show cartoon, {safe} and polymer")
            lines.append(f"color {color}, {safe} and polymer")
            lines.append(f"set cartoon_transparency, 0.5, {safe}")
        lines.append("")

        # ── 4. Show ligands ───────────────────────────────────────────────────
        lines.append("# ── Show Ligands ──")
        for pdb_name in self.pdb_names:
            safe = self._safe_name(pdb_name)
            lines.append(f"show sticks, {safe} and hetatm and not resn HOH")
            lines.append(
                f"color {PYMOL_COLORS['ligand']}, "
                f"{safe} and hetatm and not resn HOH"
            )
        lines.append("")

        # ── 5. Hide all waters ────────────────────────────────────────────────
        lines.append("# ── Hide All Waters (will selectively show N-hop) ──")
        lines.append("hide everything, resn HOH")
        lines.append("")

        # ── 6. Per-structure N-hop bridge waters ──────────────────────────────
        # Color map for N-hop waters per structure (brighter than cartoons)
        hop_pymol_colors = [
            "tv_red", "tv_green", "tv_yellow", "tv_blue",
            "marine", "violet", "orange", "cyan",
        ]

        all_hop_selections = []
        total_hop = 0

        for i, pdb_name in enumerate(self.pdb_names):
            safe = self._safe_name(pdb_name)
            bridge_info = self.results_by_pdb[pdb_name].get("bridge_info", {})
            hop_sets = bridge_info.get("hop_sets", {})
            
            all_bridges = set()
            for h, bset in hop_sets.items():
                all_bridges.update(bset)

            df_report = bridge_info.get("df_report", None)

            if not all_bridges:
                lines.append(f"# {pdb_name}: No bridges found")
                lines.append("")
                continue

            hop_color = hop_pymol_colors[i % len(hop_pymol_colors)]
            total_hop += len(all_bridges)

            lines.append(f"# ── {pdb_name}: {len(all_bridges)} bridge(s) ──")

            # Collect residue IDs for the selection
            water_resids = []
            for water_label in all_bridges:
                resid = self._parse_water_resid(water_label)
                if resid > 0:
                    water_resids.append(str(resid))

            if water_resids:
                resid_str = "+".join(water_resids)
                sel_name = f"bridges_{safe}"
                sel_expr = f"{safe} and resn HOH and resi {resid_str}"
                lines.append(f"select {sel_name}, {sel_expr}")
                lines.append(f"show spheres, {sel_name}")
                lines.append(f"color {hop_color}, {sel_name}")
                lines.append(f"set sphere_scale, 0.45, {sel_name}")
                all_hop_selections.append(sel_name)

                # Show interacting protein/ligand residues as sticks
                if df_report is not None and not df_report.empty:
                    hop_df = df_report[
                        df_report["classification"].astype(str).str.contains("-Hop Bridge")
                    ]
                    partner_resids = set()

                    for _, row in hop_df.iterrows():
                        # Protein partners
                        pp = str(row.get("protein_partners", ""))
                        for p in pp.split(";"):
                            p = p.strip()
                            if p:
                                rid = self._parse_resid(p)
                                if rid > 0:
                                    partner_resids.add(str(rid))
                        # Ligand partners
                        lp = str(row.get("ligand_partners", ""))
                        for l in lp.split(";"):
                            l = l.strip()
                            if l:
                                rid = self._parse_resid(l)
                                if rid > 0:
                                    partner_resids.add(str(rid))

                    if partner_resids:
                        partner_str = "+".join(partner_resids)
                        lines.append(
                            f"show sticks, {safe} and resi {partner_str}"
                        )

                # H-bond dashes
                partner_sel = (
                    f"{safe} and resi {resid_str} and elem O"
                    if water_resids
                    else ""
                )
                if partner_resids and partner_sel:
                    all_partner_sel = (
                        f"{safe} and resi {'+'.join(partner_resids)} "
                        f"and (elem N or elem O)"
                    )
                    dash_name = f"hb_bridges_{safe}"
                    lines.append(
                        f"distance {dash_name}, {partner_sel}, "
                        f"{all_partner_sel}, "
                        f"cutoff={HBOND_DISTANCE_CUTOFF}, mode=2"
                    )
                    lines.append(
                        f"color {PYMOL_COLORS['hbond_dash']}, {dash_name}"
                    )
                    lines.append(f"hide labels, {dash_name}")

            lines.append("")

        # ── 7. Combined selection ─────────────────────────────────────────────
        if all_hop_selections:
            combined = " or ".join(all_hop_selections)
            lines.append(f"select all_bridges, {combined}")
            lines.append("deselect")
            lines.append("")

        # ── 8. Final view ─────────────────────────────────────────────────────
        lines.append("# ── Final View ──")
        lines.append("deselect")
        if all_hop_selections:
            lines.append(f"zoom all_bridges, 10")
        else:
            lines.append("zoom all")
        lines.append("set label_size, -0.3")
        lines.append("set dash_width, 2.0")
        lines.append("set dash_gap, 0.2")
        lines.append("set dash_length, 0.15")
        lines.append("set transparency, 0.4")
        lines.append("")

        # ── 9. Summary ────────────────────────────────────────────────────────
        lines.append("# ── Summary ──")
        lines.append(f'print "IITG-PWIN N-Hop Bridge Comparison"')
        lines.append(f'print "Structures: {", ".join(self.pdb_names)}"')
        for pdb_name in self.pdb_names:
            binfo = self.results_by_pdb[pdb_name].get("bridge_info", {})
            hop_sets = binfo.get("hop_sets", {})
            n = sum(len(bset) for h, bset in hop_sets.items())
            lines.append(f'print "  {pdb_name}: {n} bridges"')
        lines.append(f'print "Total: {total_hop} bridge waters"')
        lines.append("")

        # ── Write the script ──────────────────────────────────────────────────
        script_content = "\n".join(lines)
        with open(output_path, "w") as f:
            f.write(script_content)

        print(f"  → N-Hop comparison script saved to: {output_path}")
        print(f"  → Open with: pymol {output_path}")
        print("=" * 60 + "\n")

        return output_path
