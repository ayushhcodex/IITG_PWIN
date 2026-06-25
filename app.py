import streamlit as st
import streamlit.components.v1 as components
import tempfile
import subprocess
import os
import sys
import shutil
import pandas as pd
from zipfile import ZipFile

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IITG-PWIN | Protein-Water Interaction Networks",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="auto"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS (PREMIUM DESIGN)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Main background */
    .stApp {
        background-color: #F8FAFC;
    }

    /* Reduce top padding to remove blank space */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
    }

    /* Scientific Header */
    .main-header {
        color: #0F172A;
        font-size: 2.75rem;
        font-weight: 700;
        margin-top: 0px;
        margin-bottom: 0px;
        text-align: center;
        letter-spacing: -0.025em;
    }
    
    .sub-header {
        text-align: center;
        color: #475569;
        font-size: 1.15rem;
        font-weight: 400;
        margin-bottom: 0.5rem;
    }

    /* Professional Cards */
    .metric-card {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 24px 20px;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0EA5E9;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: all 0.2s ease-in-out;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.875rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.5rem;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    
    /* St Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0 0;
        gap: 1rem;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        color: #0EA5E9 !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(pdb_file_path, ligand_name, temp_dir):
    """Runs the main.py pipeline as a subprocess, injecting the temp_dir via env var."""
    env = os.environ.copy()
    env["PWIN_OUTPUT_DIR"] = temp_dir
    
    cmd = [sys.executable, "main.py", "--pdb", pdb_file_path]
    if ligand_name:
        cmd.extend(["--ligand", ligand_name.strip()])
        
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        return True, result.stdout
    except subprocess.CalledProcessError as e:
        return False, e.stdout + "\\n" + e.stderr

def run_multi_pipeline(pdb_paths, ligand_name, temp_dir):
    """Runs the main.py pipeline for multiple pdbs."""
    env = os.environ.copy()
    env["PWIN_OUTPUT_DIR"] = temp_dir
    
    cmd = [sys.executable, "main.py", "--multi-pdb"] + pdb_paths
    if ligand_name:
        cmd.extend(["--ligand", ligand_name.strip()])
        
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        return True, result.stdout
    except subprocess.CalledProcessError as e:
        return False, e.stdout + "\\n" + e.stderr

def create_zip_archive(target_dir, prefix="iitg_pwin_results"):
    """Zips all files in the target directory and returns the path to the zip file."""
    zip_path = os.path.join(target_dir, f"{prefix}.zip")
    with ZipFile(zip_path, 'w') as zipf:
        for root, _, files in os.walk(target_dir):
            for file in files:
                if file.endswith('.zip'): continue # Skip the zip itself
                file_path = os.path.join(root, file)
                arcname = file # Store flatly in the zip
                zipf.write(file_path, arcname)
    return zip_path

# ─────────────────────────────────────────────────────────────────────────────
# UI LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

# SIDEBAR
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <div style="background: linear-gradient(135deg, #0EA5E9, #3B82F6); padding: 15px; border-radius: 50%; display: inline-block; width: 70px; height: 70px; box-shadow: 0 4px 10px rgba(14, 165, 233, 0.3);">
                <span style="font-size: 35px; line-height: 40px;">💧</span>
            </div>
            <h2 style="margin-top: 15px; color: #0F172A; font-size: 1.4rem; font-weight: 700; margin-bottom: 0;">IITG PWIN</h2>
        </div>
    """, unsafe_allow_html=True)
    
    st.title("Analysis Mode")
    mode = st.radio("Choose Mode:", ("Single Structure Analysis", "Multi-PDB Conservation"))
    
    st.markdown("---")
    st.title("Input Parameters")
    
    if mode == "Single Structure Analysis":
        st.markdown("### 1. Structure Input")
        input_method = st.radio("Choose Input Method:", ("Upload PDB File", "Fetch by PDB ID"))
        
        uploaded_file = None
        pdb_id = ""
        
        if input_method == "Upload PDB File":
            uploaded_file = st.file_uploader("Upload your .pdb or .cif file", type=["pdb", "cif"], help="Upload your structure in standard PDB or mmCIF format.")
        else:
            pdb_id = st.text_input("Enter 4-letter PDB ID", value="1AKE", max_chars=4, help="Fetch directly from the RCSB Protein Data Bank.")
            
    else:
        st.markdown("### 1. Multi-Structure Input")
        input_method = st.radio("Choose Input Method:", ("Upload PDB Files", "Fetch by PDB IDs"))
        
        uploaded_files = []
        pdb_ids_input = ""
        
        if input_method == "Upload PDB Files":
            uploaded_files = st.file_uploader("Upload multiple .pdb or .cif files (First is Reference)", type=["pdb", "cif"], accept_multiple_files=True, help="The first uploaded file will act as the reference for structural alignment.")
        else:
            pdb_ids_input = st.text_input("Enter comma-separated PDB IDs (First is Reference)", value="1AKE, 4AKE", help="e.g. 1AKE, 4AKE. The first ID is the reference.")
        
    st.markdown("### 2. Ligand Selection")
    ligand_input = st.text_input("Ligand ID (Optional)", placeholder="e.g. AP5, ATP", help="3-letter code for the ligand. If left blank, the pipeline will auto-detect the largest drug-like molecule.")
    
    st.markdown("---")
    run_button = st.button("🚀 Run Analysis", use_container_width=True, type="primary")

# MAIN WORKSPACE
if run_button:
    if mode == "Single Structure Analysis":
        # Validation for Single
        if input_method == "Upload PDB File" and not uploaded_file:
            st.error("Please upload a PDB file.")
            st.stop()
        if input_method == "Fetch by PDB ID" and not pdb_id:
            st.error("Please enter a valid PDB ID.")
            st.stop()
            
        with tempfile.TemporaryDirectory() as temp_dir:
            with st.status("🚀 Running Pipeline...", expanded=True) as status:
                st.write("Initializing working directory...")
                if input_method == "Upload PDB File":
                    pdb_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(pdb_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                else:
                    pdb_path = pdb_id.strip().upper()
                    
                st.write(f"Analyzing {pdb_path}...")
                success, logs = run_pipeline(pdb_path, ligand_input, temp_dir)
                
                if not success:
                    status.update(label="Pipeline Failed!", state="error", expanded=True)
                else:
                    status.update(label="Analysis Complete!", state="complete", expanded=False)
            
            if not success:
                st.error("Pipeline Failed. Please check the logs below.")
                st.code(logs)
            else:
                if input_method == "Upload PDB File":
                    title_name = uploaded_file.name
                else:
                    title_name = pdb_id.strip().upper()
                st.markdown(f"<h3 style='text-align: center; color: #0F172A; margin-top: 0; margin-bottom: 1rem;'>Analysis Results: {title_name}</h3>", unsafe_allow_html=True)
                
                csv_path = os.path.join(temp_dir, "bridge_analysis.csv")
                html_path = os.path.join(temp_dir, "bridge_network.html")
                png_graph = os.path.join(temp_dir, "pwin_graph.png")
                png_chart = os.path.join(temp_dir, "bond_classification.png")
                png_subgraph = os.path.join(temp_dir, "1hop_network.png")
                
                if os.path.exists(csv_path):
                    df = pd.read_csv(csv_path)
                    hop1 = len(df[df["classification"] == "1-Hop Bridge"])
                    hop2 = len(df[df["classification"] == "2-Hop Bridge"])
                    hop3 = len(df[df["classification"] == "3-Hop Bridge"])
                    hop4 = len(df[df["classification"] == "4-Hop Bridge"])
                    ex_pw = len(df[df["classification"] == "Exclusive P-W"])
                    ex_lw = len(df[df["classification"] == "Exclusive L-W"])
                    
                    metrics = [
                        (hop1, "1-Hop Bridges"),
                        (hop2, "2-Hop Bridges"),
                    ]
                    if hop3 > 0: metrics.append((hop3, "3-Hop Bridges"))
                    if hop4 > 0: metrics.append((hop4, "4-Hop Bridges"))
                    metrics.extend([
                        (ex_pw, "Exclusive P-W"),
                        (ex_lw, "Exclusive L-W")
                    ])
                    
                    import math
                    cols_per_row = min(len(metrics), 4)
                    rows = math.ceil(len(metrics) / cols_per_row)
                    
                    for r in range(rows):
                        row_metrics = metrics[r*cols_per_row : (r+1)*cols_per_row]
                        cols = st.columns(len(row_metrics))
                        for i, (val, label) in enumerate(row_metrics):
                            with cols[i]:
                                st.markdown(f'<div class="metric-card" style="margin-bottom: 1rem;"><div class="metric-value">{val}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)
                
                tab1, tab2, tab3, tab4, tab5 = st.tabs(["🌐 3D Interactive Viewer", "📊 Full Network Graph", "📊 1-Hop Subgraph", "📈 Bridge Statistics", "📥 Downloads"])
                
                with tab1:
                    if os.path.exists(html_path):
                        with open(html_path, "r", encoding="utf-8") as f:
                            html_content = f.read()
                        components.html(html_content, height=700, scrolling=True)
                    else:
                        st.warning("3D HTML Viewer not found.")
                
                with tab2:
                    if os.path.exists(png_graph):
                        st.image(png_graph, caption="Full Protein-Water-Ligand Interaction Network", use_container_width=True)
                        
                with tab3:
                    if os.path.exists(png_subgraph):
                        st.image(png_subgraph, caption="1-Hop Bridging Subgraph", use_container_width=True)

                with tab4:
                    if os.path.exists(png_chart):
                        st.image(png_chart, caption="Water Classification Distribution", use_container_width=True)
                        
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    if os.path.exists(csv_path):
                        st.markdown("### Detailed Water Table")
                        st.dataframe(df, use_container_width=True, height=400)

                with tab5:
                    st.markdown("### Download All Results")
                    zip_file_path = create_zip_archive(temp_dir)
                    with open(zip_file_path, "rb") as f:
                        st.download_button("📦 Download Complete Output Package (ZIP)", data=f, file_name="IITG_PWIN_Results.zip", mime="application/zip", type="primary")
                    with st.expander("Show Console Logs"):
                        st.code(logs)

    else:
        # Multi-PDB Mode
        if input_method == "Upload PDB Files" and len(uploaded_files) < 2:
            st.error("Please upload at least 2 PDB files for comparison.")
            st.stop()
        if input_method == "Fetch by PDB IDs":
            pdb_ids = [pid.strip() for pid in pdb_ids_input.split(",") if pid.strip()]
            if len(pdb_ids) < 2:
                st.error("Please enter at least 2 valid PDB IDs separated by commas.")
                st.stop()
                
        with tempfile.TemporaryDirectory() as temp_dir:
            with st.status("🚀 Running Conservation Pipeline...", expanded=True) as status:
                st.write("Initializing working directory...")
                pdb_paths = []
                if input_method == "Upload PDB Files":
                    for uf in uploaded_files:
                        path = os.path.join(temp_dir, uf.name)
                        with open(path, "wb") as f:
                            f.write(uf.getbuffer())
                        pdb_paths.append(path)
                else:
                    pdb_paths = pdb_ids
                    
                st.write("Aligning structures and analyzing conservation...")
                success, logs = run_multi_pipeline(pdb_paths, ligand_input, temp_dir)
                
                if not success:
                    status.update(label="Pipeline Failed!", state="error", expanded=True)
                else:
                    status.update(label="Conservation Analysis Complete!", state="complete", expanded=False)
            
            if not success:
                st.error("Conservation Pipeline Failed. Please check the logs below.")
                st.code(logs)
            else:
                if input_method == "Upload PDB Files":
                    names = [f.name for f in uploaded_files]
                else:
                    names = [pid.strip().upper() for pid in pdb_ids_input.split(",") if pid.strip()]
                
                if len(names) > 3:
                    title_name = f"{names[0]} vs {len(names)-1} Structures"
                else:
                    title_name = " vs ".join(names)
                    
                st.markdown(f"<h3 style='text-align: center; color: #0F172A; margin-top: 0; margin-bottom: 1rem;'>Conservation Results: {title_name}</h3>", unsafe_allow_html=True)
                
                conservation_dir = os.path.join(temp_dir, "conservation")
                html_path = os.path.join(conservation_dir, "nhop_comparison_3d.html")
                png_comp = os.path.join(conservation_dir, "nhop_comparison.png")
                png_detail = os.path.join(conservation_dir, "nhop_bridge_details.png")
                
                tab1, tab2, tab3, tab4 = st.tabs(["🌐 3D Comparison Viewer", "📊 Conservation Network", "📈 Bridge Details", "📥 Downloads"])
                
                with tab1:
                    if os.path.exists(html_path):
                        with open(html_path, "r", encoding="utf-8") as f:
                            html_content = f.read()
                        components.html(html_content, height=800, scrolling=True)
                    else:
                        st.warning("3D Comparison Viewer not found.")
                        
                with tab2:
                    if os.path.exists(png_comp):
                        st.image(png_comp, caption="Multi-PDB Water Conservation Summary", use_container_width=True)
                        
                with tab3:
                    if os.path.exists(png_detail):
                        st.image(png_detail, caption="Detailed Bridge Conservation per Residue", use_container_width=True)

                with tab4:
                    st.markdown("### Download Comparison Results")
                    st.markdown("Get a ZIP file containing the PyMOL alignment scripts, 3D HTML, charts, and aligned PDBs.")
                    
                    if os.path.exists(conservation_dir):
                        zip_file_path = create_zip_archive(conservation_dir, prefix="iitg_pwin_conservation")
                        with open(zip_file_path, "rb") as f:
                            st.download_button("📦 Download Conservation Package (ZIP)", data=f, file_name="IITG_PWIN_Conservation.zip", mime="application/zip", type="primary")
                    
                    with st.expander("Show Console Logs"):
                        st.code(logs)

else:
    # Premium Landing Page Dashboard
    st.markdown("""
        <div style='background-color: #E0F2FE; border-left: 4px solid #0EA5E9; padding: 20px; border-radius: 8px; margin-bottom: 2rem;'>
            <h3 style='color: #0369A1; margin-top: 0;'>Welcome to IITG-PWIN</h3>
            <p style='color: #0C4A6E; margin-bottom: 0;'>Select an analysis mode and configure your input parameters in the sidebar to begin analyzing protein-water-ligand interaction networks.</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div style='background: white; padding: 30px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); height: 100%;'>
                <div style='background: #F0F9FF; width: 60px; height: 60px; border-radius: 12px; display: flex; align-items: center; justify-content: center; margin-bottom: 20px;'>
                    <span style='font-size: 30px;'>🔬</span>
                </div>
                <h3 style='color: #0F172A; margin-top: 0;'>Single Structure Analysis</h3>
                <p style='color: #64748B;'>Analyze a single PDB structure to detect and map its hydration network.</p>
                <ul style='color: #475569; padding-left: 20px; margin-top: 15px;'>
                    <li style='margin-bottom: 8px;'><strong>Hydrogen Bond Detection:</strong> Accurately maps protein-water-ligand interfaces.</li>
                    <li style='margin-bottom: 8px;'><strong>Bridge Classification:</strong> Separates waters into 1-Hop, 2-Hop, and exclusive bridges.</li>
                    <li><strong>Interactive 3D Visualization:</strong> Explore the complete interaction network in your browser.</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
            <div style='background: white; padding: 30px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); height: 100%;'>
                <div style='background: #F0FDF4; width: 60px; height: 60px; border-radius: 12px; display: flex; align-items: center; justify-content: center; margin-bottom: 20px;'>
                    <span style='font-size: 30px;'>🧬</span>
                </div>
                <h3 style='color: #0F172A; margin-top: 0;'>Multi-PDB Conservation</h3>
                <p style='color: #64748B;'>Compare multiple structures to identify structurally conserved hydration sites.</p>
                <ul style='color: #475569; padding-left: 20px; margin-top: 15px;'>
                    <li style='margin-bottom: 8px;'><strong>Structural Alignment:</strong> Align multiple PDBs against a reference sequence.</li>
                    <li style='margin-bottom: 8px;'><strong>Water Conservation:</strong> Find spatially conserved and bridge-conserved waters.</li>
                    <li><strong>Comparative 3D Viewer:</strong> Visually compare conserved networks across states.</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
        
    st.markdown("""
        <div style='text-align: center; margin-top: 3rem; color: #94A3B8; font-size: 0.9rem; font-weight: 500; letter-spacing: 0.05em;'>
            DEVELOPED BY HS LAB, IIT GUWAHATI
        </div>
    """, unsafe_allow_html=True)
