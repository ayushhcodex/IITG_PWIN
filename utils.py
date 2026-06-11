import os
import urllib.request
import ssl
import shutil

def fetch_pdb(pdb_id: str, download_dir: str = "data") -> str:
    """
    Downloads a PDB file from the RCSB website if it doesn't already exist.
    """
    pdb_id = pdb_id.strip().lower()
    os.makedirs(download_dir, exist_ok=True)
    out_path = os.path.join(download_dir, f"{pdb_id}.pdb")
    
    if os.path.exists(out_path):
        print(f"[*] {pdb_id.upper()} already exists at {out_path}")
        return out_path
        
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    print(f"[*] Downloading {pdb_id.upper()} from RCSB PDB...")
    
    try:
        # Create unverified SSL context to bypass macOS certificate verification issues
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=context) as response, open(out_path, 'wb') as out_file:
            shutil.copyfileobj(response, out_file)
        print(f"[*] Successfully downloaded to {out_path}")
        return out_path
    except Exception as e:
        print(f"[!] Failed to download {pdb_id.upper()}: {e}")
        return None
