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
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS (PREMIUM DESIGN)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main gradient background */
    .stApp {
        background: linear-gradient(135deg, #fdfbfb 0%, #ebedee 100%);
    }

    /* Premium Header */
    .main-header {
        background: linear-gradient(90deg, #1A2980 0%, #26D0CE 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0px;
        text-align: center;
    }
    
    .sub-header {
        text-align: center;
        color: #555;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }

    /* Card-like containers */
    .metric-card {
        background-color: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        text-align: center;
        border-top: 4px solid #26D0CE;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 15px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1A2980;
    }
    .metric-label {
        font-size: 1rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #ffffff;
        border-right: 1px solid #e0e0e0;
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
        # Run the command and capture output
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        return True, result.stdout
    except subprocess.CalledProcessError as e:
        return False, e.stdout + "\\n" + e.stderr

def create_zip_archive(target_dir):
    """Zips all files in the target directory and returns the path to the zip file."""
    zip_path = os.path.join(target_dir, "iitg_pwin_results.zip")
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
st.markdown('<h1 class="main-header">IITG-PWIN Viewer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Protein-Water Interaction Network Analyzer</p>', unsafe_allow_html=True)

# SIDEBAR
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/thumb/1/12/IIT_Guwahati_Logo.svg/1200px-IIT_Guwahati_Logo.svg.png", width=100)
    st.title("Input Parameters")
    
    st.markdown("### 1. Structure Input")
    input_method = st.radio("Choose Input Method:", ("Upload PDB File", "Fetch by PDB ID"))
    
    uploaded_file = None
    pdb_id = ""
    
    if input_method == "Upload PDB File":
        uploaded_file = st.file_uploader("Upload your .pdb or .cif file", type=["pdb", "cif"])
    else:
        pdb_id = st.text_input("Enter 4-letter PDB ID", value="1AKE", max_chars=4)
        
    st.markdown("### 2. Ligand Selection")
    ligand_input = st.text_input("Ligand ID (Optional)", placeholder="e.g. AP5, ATP")
    st.caption("Leave blank to auto-detect drug-like molecules.")
    
    st.markdown("---")
    run_button = st.button("🚀 Run Analysis", use_container_width=True, type="primary")

# MAIN WORKSPACE
if run_button:
    # Validation
    if input_method == "Upload PDB File" and not uploaded_file:
        st.error("Please upload a PDB file.")
        st.stop()
    if input_method == "Fetch by PDB ID" and not pdb_id:
        st.error("Please enter a valid PDB ID.")
        st.stop()
        
    with st.spinner("Analyzing water bridges... Please wait..."):
        # Create a unique temporary directory for this run
        with tempfile.TemporaryDirectory() as temp_dir:
            
            # Prepare input file path
            if input_method == "Upload PDB File":
                pdb_path = os.path.join(temp_dir, uploaded_file.name)
                with open(pdb_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            else:
                pdb_path = pdb_id.strip().upper()
                
            # Run the CLI pipeline
            success, logs = run_pipeline(pdb_path, ligand_input, temp_dir)
            
            if not success:
                st.error("Pipeline Failed. Please check the logs below.")
                with st.expander("Show Detailed Error Logs"):
                    st.code(logs)
            else:
                st.success("Analysis complete!")
                
                # Verify outputs exist
                csv_path = os.path.join(temp_dir, "bridge_analysis.csv")
                html_path = os.path.join(temp_dir, "bridge_network.html")
                png_graph = os.path.join(temp_dir, "pwin_graph.png")
                png_chart = os.path.join(temp_dir, "bond_classification.png")
                png_subgraph = os.path.join(temp_dir, "1hop_network.png")
                
                # ── METRICS DASHBOARD ──
                if os.path.exists(csv_path):
                    df = pd.read_csv(csv_path)
                    hop1 = len(df[df["classification"] == "1-Hop Bridge"])
                    hop2 = len(df[df["classification"] == "2-Hop Bridge"])
                    ex_pw = len(df[df["classification"] == "Exclusive P-W"])
                    ex_lw = len(df[df["classification"] == "Exclusive L-W"])
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    cols = st.columns(4)
                    with cols[0]:
                        st.markdown(f'<div class="metric-card"><div class="metric-value">{hop1}</div><div class="metric-label">1-Hop Bridges</div></div>', unsafe_allow_html=True)
                    with cols[1]:
                        st.markdown(f'<div class="metric-card"><div class="metric-value">{hop2}</div><div class="metric-label">2-Hop Bridges</div></div>', unsafe_allow_html=True)
                    with cols[2]:
                        st.markdown(f'<div class="metric-card"><div class="metric-value">{ex_pw}</div><div class="metric-label">Exclusive P-W</div></div>', unsafe_allow_html=True)
                    with cols[3]:
                        st.markdown(f'<div class="metric-card"><div class="metric-value">{ex_lw}</div><div class="metric-label">Exclusive L-W</div></div>', unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                
                # ── TABS FOR VISUALIZATION ──
                tab1, tab2, tab3, tab4 = st.tabs(["🌐 3D Interactive Viewer", "📊 2D Network Graph", "📈 Bridge Statistics", "📥 Downloads"])
                
                with tab1:
                    if os.path.exists(html_path):
                        with open(html_path, "r", encoding="utf-8") as f:
                            html_content = f.read()
                        components.html(html_content, height=700, scrolling=True)
                    else:
                        st.warning("3D HTML Viewer not found.")
                
                with tab2:
                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        if os.path.exists(png_graph):
                            st.image(png_graph, caption="Full Protein-Water-Ligand Interaction Network", use_container_width=True)
                    with col_b:
                        if os.path.exists(png_subgraph):
                            st.image(png_subgraph, caption="1-Hop Bridging Subgraph", use_container_width=True)

                with tab3:
                    col_c, col_d = st.columns([1, 1])
                    with col_c:
                        if os.path.exists(png_chart):
                            st.image(png_chart, caption="Water Classification Distribution", use_container_width=True)
                    with col_d:
                        if os.path.exists(csv_path):
                            st.markdown("### Detailed Water Table")
                            st.dataframe(df, use_container_width=True, height=400)

                with tab4:
                    st.markdown("### Download All Results")
                    st.markdown("Get a ZIP file containing the 3D PyMOL script, interactive HTML viewer, high-res network images, and raw CSV data.")
                    
                    zip_file_path = create_zip_archive(temp_dir)
                    with open(zip_file_path, "rb") as f:
                        st.download_button(
                            label="📦 Download Complete Output Package (ZIP)",
                            data=f,
                            file_name=f"IITG_PWIN_Results.zip",
                            mime="application/zip",
                            type="primary"
                        )
                    
                    st.markdown("---")
                    with st.expander("Show Console Logs"):
                        st.code(logs)
else:
    # Empty State Dashboard
    st.info("👈 Please select a PDB file or enter an ID in the sidebar to begin analysis.")
    st.markdown("""
        ### Features:
        - **Automatic Hydrogen Bond Detection**: Accurately maps protein-water-ligand interfaces.
        - **Bridge Classification**: Separates water molecules into 1-Hop bridges, 2-Hop bridges, and exclusive networks.
        - **Interactive 3D Visualization**: Renders an interactive 3D scene of the bridging network directly in your browser.
        - **PyMOL Integration**: Generates ready-to-run `.pml` scripts for publication-quality rendering.
    """)
