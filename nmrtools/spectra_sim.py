# spectra_sim.py — robust NMRdb fetch + simulated 1H/13C → binned vectors
import json, math, time, sys, re, ast
import numpy as np
from urllib import request, parse, error

NMRDB_BASE = "https://www.nmrdb.org/service.php"
UA_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/117.0 Safari/537.36"),
    "Accept": "application/json,text/plain,*/*",
    "Referer": "https://www.nmrdb.org/",
    "Origin": "https://www.nmrdb.org",
    "Connection": "close",
}

def _build_opener():
    cj = request.HTTPCookieProcessor()
    opener = request.build_opener(cj)
    opener.addheaders = list(UA_HEADERS.items())
    return opener

def _parse_lenient(raw):
    # 1) strict
    try: return json.loads(raw)
    except Exception: pass
    # 2) extract first {...} blob
    if "{" in raw and "}" in raw:
        blob = raw[raw.find("{"): raw.rfind("}")+1]
        # 2a) try strict on blob
        try: return json.loads(blob)
        except Exception: pass
        # 2b) single→double quotes, JS -> JSON tokens
        s = blob
        # protect numbers like 1e-3 by NOT touching them; only replace quotes outside numbers
        s = s.replace("'", '"')
        s = re.sub(r'\btrue\b', 'true', s, flags=re.I)
        s = re.sub(r'\bfalse\b', 'false', s, flags=re.I)
        s = re.sub(r'\bnull\b', 'null', s, flags=re.I)
        try: return json.loads(s)
        except Exception: pass
        # 2c) last resort: Python literal
        s2 = blob.replace("true","True").replace("false","False").replace("null","None")
        try: return ast.literal_eval(s2)
        except Exception: pass
    return None

def _http_json(url, timeout=25, retries=3, wait=0.8, debug=True):
    opener = _build_opener()
    last_exc = None
    for k in range(retries + 1):
        try:
            with opener.open(url, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="replace").strip()
            data = _parse_lenient(raw)
            if data is not None:
                return data
            if debug:
                print(f"[nmrdb] non-JSON (len={len(raw)}), head: {raw[:200]!r}", file=sys.stderr)
            return None
        except error.HTTPError as e:
            last_exc = e
            snippet = ""
            try: snippet = e.read(200).decode("utf-8", "ignore")
            except Exception: pass
            if debug:
                print(f"[nmrdb] HTTP {e.code} try {k+1}/{retries+1} — {snippet!r}", file=sys.stderr)
        except Exception as e:
            last_exc = e
            if debug:
                print(f"[nmrdb] {type(e).__name__} try {k+1}/{retries+1}: {e}", file=sys.stderr)
        time.sleep(wait * (1.6 ** k))
    if debug and last_exc:
        print(f"[nmrdb] giving up after {retries+1} tries: {last_exc}", file=sys.stderr)
    return None

# --------------------- NMRdb predictors ---------------------

def _service_url(name, smiles):
    q = parse.quote(smiles, safe="")
    # add harmless params; some deployments expect them
    return (f"{NMRDB_BASE}?name={name}&smiles={q}"
            f"&solvent=CDCl3&frequency=400&output=json")

def predict_1h_nmrdb(smiles):
    url = _service_url("nmr-1h-prediction", smiles)
    data = _http_json(url)
    if not data:
        return None
    peaks = []
    root = data.get("data") or data.get("prediction") or data
    for key in ("peaks","signals","lines","result"):
        arr = root.get(key) if isinstance(root, dict) else None
        if isinstance(arr, list):
            for p in arr:
                delta = float(p.get("delta") or p.get("shift") or p.get("ppm") or 0.0)
                integ = float(p.get("intensity") or p.get("integral") or p.get("area") or 1.0)
                js = p.get("js") or p.get("j") or []
                try: js = [float(x) for x in js]
                except Exception: js = []
                peaks.append({"delta": delta, "integral": max(1e-6, integ), "js": js})
            break
    return peaks or None

def predict_13c_nmrdb(smiles):
    url = _service_url("nmr-13c-prediction", smiles)
    data = _http_json(url)
    if not data:
        return None
    peaks = []
    root = data.get("data") or data.get("prediction") or data
    for key in ("peaks","signals","lines","result"):
        arr = root.get(key) if isinstance(root, dict) else None
        if isinstance(arr, list):
            for p in arr:
                delta = float(p.get("delta") or p.get("shift") or p.get("ppm") or 0.0)
                integ = float(p.get("intensity") or p.get("integral") or p.get("area") or 1.0)
                peaks.append({"delta": delta, "integral": max(1e-6, integ)})
            break
    return peaks or None

# --------------------- Simulation helpers ---------------------

def _lorentzian(x, x0, fwhm):
    g = fwhm
    return (0.5*g) / (math.pi * ((x - x0)**2 + (0.5*g)**2))

def _first_order_lines(delta_ppm, js_hz, freq_mhz):
    lines = [(0.0, 1.0)]
    for J in (js_hz or []):
        new = []
        for off, w in lines:
            dhz = float(J) / 2.0
            new.append((off - dhz, 0.5*w))
            new.append((off + dhz, 0.5*w))
        lines = new
    return [(off / float(freq_mhz), w) for off, w in lines]

def simulate_1h_vector(smiles, freq_mhz=400.0, lw_hz=1.0, ppm_min=0.0, ppm_max=10.0, npts=4096):
    peaks = predict_1h_nmrdb(smiles)
    if not peaks:
        return None
    x = np.linspace(ppm_min, ppm_max, npts, dtype=np.float32)
    y = np.zeros_like(x)
    fwhm_ppm = float(lw_hz) / float(freq_mhz)
    for p in peaks:
        base = float(p["delta"]); integ = float(p["integral"])
        for dppm, w in _first_order_lines(base, p.get("js"), freq_mhz):
            y += integ * w * _lorentzian(x, base + dppm, fwhm_ppm)
    nrm = np.linalg.norm(y) + 1e-12
    return (y / nrm).astype(np.float32)

def simulate_13c_vector(smiles, freq_mhz=100.0, lw_hz=2.0, ppm_min=0.0, ppm_max=220.0, npts=4096):
    peaks = predict_13c_nmrdb(smiles)
    if not peaks:
        return None
    x = np.linspace(ppm_min, ppm_max, npts, dtype=np.float32)
    y = np.zeros_like(x)
    fwhm_ppm = float(lw_hz) / float(freq_mhz)
    for p in peaks:
        base = float(p["delta"]); integ = float(p["integral"])
        y += integ * _lorentzian(x, base, fwhm_ppm)
    nrm = np.linalg.norm(y) + 1e-12
    return (y / nrm).astype(np.float32)

