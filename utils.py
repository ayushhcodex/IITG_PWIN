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
    out_path_pdb = os.path.join(download_dir, f"{pdb_id}.pdb")
    out_path_cif = os.path.join(download_dir, f"{pdb_id}.cif")
    
    if os.path.exists(out_path_pdb):
        print(f"[*] {pdb_id.upper()} already exists at {out_path_pdb}")
        return out_path_pdb
    if os.path.exists(out_path_cif):
        print(f"[*] {pdb_id.upper()} already exists at {out_path_cif}")
        return out_path_cif
        
    url_pdb = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    url_cif = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif"
    
    context = ssl._create_unverified_context()
    
    # Try fetching PDB first
    try:
        print(f"[*] Downloading {pdb_id.upper()} (.pdb) from RCSB...")
        with urllib.request.urlopen(url_pdb, context=context) as response, open(out_path_pdb, 'wb') as out_file:
            shutil.copyfileobj(response, out_file)
        print(f"[*] Successfully downloaded to {out_path_pdb}")
        return out_path_pdb
    except urllib.error.HTTPError:
        # Fallback to mmCIF if PDB format is not available (e.g. large structures)
        out_path_cif = os.path.join(download_dir, f"{pdb_id}.cif")
        print(f"[*] PDB format not available. Trying mmCIF format (.cif)...")
        try:
            with urllib.request.urlopen(url_cif, context=context) as response, open(out_path_cif, 'wb') as out_file:
                shutil.copyfileobj(response, out_file)
            print(f"[*] Successfully downloaded to {out_path_cif}")
            return out_path_cif
        except Exception as e:
            print(f"[!] Failed to download {pdb_id.upper()} in both formats: {e}")
            return None
    except Exception as e:
        print(f"[!] Failed to download {pdb_id.upper()}: {e}")
        return None
         
