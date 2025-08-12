#!/usr/bin/env python3
# run_groups.py — resolves names→SMILES and runs the bakeoff per family
import argparse, os, json, time, pandas as pd
from urllib import request, parse
from fingerprint_bakeoff import run_bakeoff

UA = {"User-Agent": "isobind-nmr-proxy/1.0"}

ALIASES = {
    "R-Norketamine": "Norketamine", "S-Norketamine": "Norketamine",
    "Acetyl fentanyl": "Acetylfentanyl", "acetyl-fentanyl": "Acetylfentanyl",
    "MDA": "3,4-methylenedioxyamphetamine",
    "MDMA": "3,4-methylenedioxymethamphetamine",
    "MDEA": "3,4-methylenedioxy-N-ethylamphetamine",
}

OVERRIDES = {
    "Ketamine": "CNC1(CCCCC1=O)c2ccccc2Cl",
    "Norketamine": "NC1(CCCCC1=O)c2ccccc2Cl",
    "Esketamine": "CNC1(CCCCC1=O)c2ccccc2Cl",
    "Dextromethorphan": "COc1ccc2c(c1)C[C@]34C=CCN(C3)C[C@@H]4Oc5ccc(OC)cc5",
    "Tiletamine": "CCN(C(=O)C1(NC)CCCCC1=O)C2=NC(Cl)=NC(Cl)=N2",
    "Acetylfentanyl": "CC(=O)N(c1ccccc1)C2CCN(CC2)CCc3ccccc3",
    "Fentanyl": "CCC(=O)N(c1ccccc1)C2CCN(CC2)CCc3ccccc3",
}

def _http_get(url, timeout=12):
    req = request.Request(url, headers=UA)
    with request.urlopen(req, timeout=timeout) as r:
        return r.read()

def fetch_pubchem_smiles(name, timeout=12, retries=2, wait=0.6):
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
    nm = parse.quote(name)
    url = f"https://cactus.nci.nih.gov/chemical/structure/{nm}/smiles"
    try:
        raw = _http_get(url, timeout=timeout).decode("utf-8").strip()
        if raw and "<" not in raw:
            return raw
    except Exception:
        pass
    return None

def resolve_names(names):
    rows = []
    for n in names:
        q = ALIASES.get(n, n)
        smi = OVERRIDES.get(n) or fetch_pubchem_smiles(q) or fetch_cir_smiles(q)
        rows.append({"name": n, "smiles": smi})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--nbits", type=int, default=2048)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--no-chirality", action="store_true")
    ap.add_argument("--with-map4", action="store_true")
    ap.add_argument("--with-mhfp", action="store_true")
    ap.add_argument("--with-nmrproxy", action="store_true")
    ap.add_argument("--nmr-confs", type=int, default=20)
    ap.add_argument("--nmr-sim", choices=["cos","cos01","ang"], default="ang")
    # simulated spectra flags
    ap.add_argument("--with-sim1h", action="store_true")
    ap.add_argument("--with-sim13c", action="store_true")
    ap.add_argument("--freq-1h", type=float, default=400.0)
    ap.add_argument("--lw-1h", type=float, default=1.0)
    ap.add_argument("--ppm-1h", type=str, default="0,10")
    ap.add_argument("--freq-13c", type=float, default=100.0)
    ap.add_argument("--lw-13c", type=float, default=2.0)
    ap.add_argument("--ppm-13c", type=str, default="0,220")
    ap.add_argument("--sim-bins", type=int, default=4096)
    ap.add_argument("--sim-offline", action="store_true",
                    help="Use NMRShiftDB2 Java predictors (no internet). Requires SHIFTDB_LIB dir.")
    ap.add_argument("--solvent", type=str, default="Chloroform-D1 (CDCl3)")
    # plugins + fusion
    ap.add_argument("--with-plugins", action="store_true")
    ap.add_argument("--plugins-dir", default="nmr_plugins")
    ap.add_argument("--fuse-with", default=None)
    ap.add_argument("--lambda-plugin", type=float, default=0.2)
    ap.add_argument("--write-mats", action="store_true")
    args = ap.parse_args()

    ppm1h = tuple(float(x) for x in args.ppm_1h.split(","))
    ppm13c = tuple(float(x) for x in args.ppm_13c.split(","))

    groups = {
        "nmda_dissociatives": ["Ketamine","Esketamine","Norketamine","Tiletamine","Dextromethorphan"],
        "fentanyls": ["Fentanyl","Acetylfentanyl","Alfentanil","Remifentanil","Carfentanil"],
        "morphinans": ["Morphine","Codeine","Hydrocodone","Oxycodone","Oxymorphone"],
        "benzodiazepines": ["Diazepam","Lorazepam","Oxazepam","Temazepam","Clonazepam"],
        "stimulants": ["Amphetamine","Methamphetamine","MDA","MDMA","MDEA"],
    }

    for gname, names in groups.items():
        out = os.path.join(args.outdir, gname)
        os.makedirs(out, exist_ok=True)

        df = resolve_names(names)
        missing = df[df["smiles"].isna()]
        if not missing.empty:
            print(f"[warn] {gname}: missing SMILES for {missing['name'].tolist()} — add to OVERRIDES or fix aliases")
            df = df.dropna(subset=["smiles"])
        if df.empty:
            print(f"[skip] {gname}: no resolvable compounds")
            continue

        queries = df["name"].head(2).tolist()

        run_bakeoff(
            df, out, queries,
            nbits=args.nbits, radius=args.radius, chirality=(not args.no_chirality),
            with_map4=args.with_map4, with_mhfp=args.with_mhfp,
            with_nmrproxy=args.with_nmrproxy, nmr_confs=args.nmr_confs, nmr_sim=args.nmr_sim,
            with_sim1h=args.with_sim1h, with_sim13c=args.with_sim13c,
            freq_1h=args.freq_1h, lw_1h=args.lw_1h, ppm1h=ppm1h,
            freq_13c=args.freq_13c, lw_13c=args.lw_13c, ppm13c=ppm13c,
            sim_bins=args.sim_bins, write_mats=args.write_mats,
            sim_offline=args.sim_offline, solvent=args.solvent,
            with_plugins=args.with_plugins, plugins_dir=args.plugins_dir,
            fuse_with=args.fuse_with, lambda_plugin=args.lambda_plugin,
        )
        print(f"[ok] wrote runs to {out}")

if __name__ == "__main__":
    main()

