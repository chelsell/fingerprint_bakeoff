#!/usr/bin/env python3
import os, time, json, argparse
import pandas as pd
from urllib import request, parse
from fingerprint_bakeoff import run_bakeoff

# ----- Groups -----
GROUPS = {
    "nmda_dissociatives": ["Ketamine","Esketamine","Norketamine","Tiletamine","Dextromethorphan"],
    "fentanyls": ["Fentanyl","Acetylfentanyl","Alfentanil","Remifentanil","Carfentanil"],
    "morphinans": ["Morphine","Codeine","Hydrocodone","Oxycodone","Oxymorphone"],
    "benzodiazepines": ["Diazepam","Lorazepam","Oxazepam","Temazepam","Clonazepam"],
    "stimulants": ["Amphetamine","Methamphetamine","MDA","MDMA","MDEA"],
}

# ----- Resolver helpers -----
ALIASES = {
    "R-Norketamine": "Norketamine",
    "S-Norketamine": "Norketamine",
    "Acetyl fentanyl": "Acetylfentanyl",
    "acetyl-fentanyl": "Acetylfentanyl",
    "N-(1-phenethylpiperidin-4-yl)-N-phenylacetamide": "Acetylfentanyl",
    "N-phenyl-N-[1-(phenethyl)piperidin-4-yl]acetamide": "Acetylfentanyl",
    "MDA": "3,4-methylenedioxyamphetamine",
    "MDMA": "3,4-methylenedioxymethamphetamine",
    "MDEA": "3,4-methylenedioxy-N-ethylamphetamine",
}

# Optional hard overrides (fill in any you want to lock)
OVERRIDES = {
    "Acetylfentanyl": "CC(=O)N(c1ccccc1)C2CCN(CC2)CCc3ccccc3",
}

UA = {"User-Agent": "isobind-bakeoff/1.0"}

def _http_get(url, timeout=12):
    req = request.Request(url, headers=UA)
    with request.urlopen(req, timeout=timeout) as r:
        return r.read()

def fetch_pubchem_smiles(name, timeout=12, retries=2, wait=0.6):
    """Try PUG REST; accept IsomericSMILES or CanonicalSMILES."""
    nm = parse.quote(name)
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{nm}/property/IsomericSMILES,CanonicalSMILES/JSON"
    for _ in range(retries + 1):
        try:
            data = json.loads(_http_get(url, timeout=timeout))
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props:
                p0 = props[0]
                return p0.get("IsomericSMILES") or p0.get("CanonicalSMILES")
        except Exception:
            time.sleep(wait)
    return None

def fetch_cir_smiles(name, timeout=12):
    """NCI Cactus CIR fallback."""
    nm = parse.quote(name)
    url = f"https://cactus.nci.nih.gov/chemical/structure/{nm}/smiles"
    try:
        raw = _http_get(url, timeout=timeout).decode("utf-8").strip()
        if raw and "<" not in raw:
            return raw
    except Exception:
        pass
    return None

def resolve(names):
    rows = []
    for n in names:
        q = ALIASES.get(n, n)
        smi = OVERRIDES.get(n)
        if not smi:
            smi = fetch_pubchem_smiles(q)
        if not smi:
            smi = fetch_cir_smiles(q)
        rows.append({"name": n, "smiles": smi})
    return pd.DataFrame(rows)

# ----- Main runner -----
def main(outdir="runs", **kwargs):
    os.makedirs(outdir, exist_ok=True)
    for g, names in GROUPS.items():
        df = resolve(names)
        missing = df[df["smiles"].isna()]
        if not missing.empty:
            print(f"[{g}] missing SMILES; fill OVERRIDES or fix aliases:\n{missing}\n")
            continue
        # Use all names as queries so we get full pair coverage
        run_bakeoff(df, outdir=os.path.join(outdir, g), queries=names, **kwargs)
        print(f"[ok] wrote {os.path.join(outdir, g, 'leaderboard.csv')}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--with-map4", action="store_true")
    ap.add_argument("--with-mhfp", action="store_true")
    ap.add_argument("--nbits", type=int, default=2048)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--no-chirality", action="store_true")
    ap.add_argument("--write-mats", action="store_true")
    args = ap.parse_args()

    main(
        outdir=args.outdir,
        with_map4=args.with_map4,
        with_mhfp=args.with_mhfp,
        nbits=args.nbits,
        radius=args.radius,
        chirality=not args.no_chirality,
        write_mats=args.write_mats,
    )
