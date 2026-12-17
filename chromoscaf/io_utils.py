"""Spectrum readers and CSV writers for ChromoScaf.

read_spectra(path) recognises the format from the extension and content and returns a list of (sample_name, x_nm, absorbance):
- delimited text (.csv, .txt, .asc, .dat, .prn, .tsv): two columns (nm, A), a wide table (first column nm, one column per sample,
  first row = sample names), Agilent Cary/WinUV exports (pairs of Wavelength/Abs columns per sample), metadata lines before or after
  the data, comma, semicolon, tab or space delimiters, and decimal commas when the delimiter is a semicolon or a tab;
- PerkinElmer ASCII (.sp; data after #DATA);
- JCAMP-DX (.jdx, .dx, .jcamp): XYDATA=(X++(Y..Y)) in AFFN or compressed ASDF (SQZ/DIF/DUP), XYPOINTS, several blocks per file;
  XFACTOR/YFACTOR, wavenumber axes and transmittance are converted;
- SPC: Shimadzu UVProbe (OLE2 container) and Thermo/Galactic binary SPC (new format, single or multi-file, even or explicit X);
- Excel (.xlsx, .xlsm): first worksheet, same layouts as delimited text.
Text files whose header mentions transmittance (%T) are converted to absorbance.
"""
import csv
import re
import struct
from pathlib import Path

import numpy as np


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _sorted(name, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    o = np.argsort(x)
    return name, x[o], y[o]


def _to_absorbance(y, header_text):
    h = header_text.lower()
    if "%t" in h or "transmittance" in h or "transmission" in h:
        y = np.asarray(y, float)
        t = y / 100.0 if np.nanmax(y) > 1.5 else y
        return -np.log10(np.clip(t, 1e-6, None))
    return y


# ---------------------------------------------------------------- delimited text and Excel
def _split(line, delim):
    if delim == "ws":
        return [p for p in re.split(r"[,\s]+", line.strip()) if p != ""]
    parts = [p.strip() for p in line.rstrip().split(delim)]
    while parts and parts[-1] == "":
        parts.pop()
    return parts


def _table(lines, stem, delim, decimal_comma):
    """lines: raw text lines. Returns a list of (name, x, y)."""
    rows, pre, raw_header = [], [], []
    started = False
    for line in lines:
        if line.strip().upper() == "#DATA":           # PerkinElmer ASCII: everything before #DATA is header
            rows, pre, raw_header, started = [], [], [], False
            continue
        if not line.strip():
            if started:
                break                                  # blank line after the data: trailing metadata (e.g. Cary reports)
            continue
        parts = _split(line, delim)
        vals = [_num(p.replace(",", ".") if decimal_comma else p) for p in parts]
        nonempty = [v for p, v in zip(parts, vals) if p != ""]
        if len(nonempty) >= 2 and all(v is not None for v in nonempty):
            rows.append(vals)
            started = True
        elif not started:
            pre.append(parts)
            raw_header.append(line)
    if not rows:
        raise ValueError("no numeric data rows found")
    ncol = max(len(r) for r in rows)
    a = np.full((len(rows), ncol), np.nan)
    for i, r in enumerate(rows):
        a[i, :len(r)] = [np.nan if v is None else v for v in r]
    htxt = " ".join(raw_header)
    # Agilent Cary: the last header row alternates Wavelength/Abs; the row above holds one sample name per pair
    if ncol >= 4 and ncol % 2 == 0 and pre:
        h = [p.lower() for p in pre[-1]]
        if len(h) >= ncol and all("wave" in h[j] or "nm" in h[j] for j in range(0, ncol, 2)):
            names = pre[-2] if len(pre) >= 2 else []
            return [_sorted(names[j] if j < len(names) and names[j] else f"{stem}_{j // 2 + 1}", a[:, j],
                            _to_absorbance(a[:, j + 1], htxt)) for j in range(0, ncol, 2)]
    header = pre[-1] if pre else []
    if ncol == 2:
        return [_sorted(stem, a[:, 0], _to_absorbance(a[:, 1], htxt))]
    if header and len(header) >= ncol:
        names = [h if h else f"{stem}_{k}" for k, h in enumerate(header[1:ncol], 1)]
    else:
        names = [f"{stem}_{k}" for k in range(1, ncol)]
    return [_sorted(n, a[:, 0], _to_absorbance(a[:, k + 1], htxt)) for k, n in enumerate(names)]


def _read_text(path):
    lines = path.read_text(encoding="utf-8", errors="ignore").replace("\r", "").split("\n")
    sample = [ln for ln in lines if ln.strip()][:200]
    if sum(";" in ln for ln in sample) > len(sample) / 3:
        delim = ";"
    elif sum("\t" in ln for ln in sample) > len(sample) / 3:
        delim = "\t"
    elif sum("," in ln for ln in sample) > len(sample) / 3:
        delim = ","
    else:
        delim = "ws"
    decimal_comma = delim in (";", "\t") and any(re.search(r"\d,\d", ln) for ln in sample)
    return _table(lines, path.stem, delim, decimal_comma)


def _read_excel(path):
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True, data_only=True).worksheets[0]
    lines = ["\t".join("" if v is None else str(v) for v in row) for row in ws.iter_rows(values_only=True)]
    return _table(lines, path.stem, "\t", False)


# ---------------------------------------------------------------- JCAMP-DX
_SQZ = {c: i for i, c in enumerate("@ABCDEFGHI")}
_SQZ.update({c: -(i + 1) for i, c in enumerate("abcdefghi")})
_DIF = {c: i for i, c in enumerate("%JKLMNOPQR")}
_DIF.update({c: -(i + 1) for i, c in enumerate("jklmnopqr")})
_DUP = {c: i + 1 for i, c in enumerate("STUVWXYZs")}
# an exponent needs an explicit sign, so that "220E000" reads as X = 220 followed by the SQZ token E000
_TOK = re.compile(r"[@A-Ia-i%J-Rj-rS-Zs][0-9]*|[+-]?\d+\.?\d*(?:[Ee][+-]\d+)?|[+-]?\.\d+(?:[Ee][+-]\d+)?")


def _pseudo(d, rest):
    """Value of a pseudo-digit token: leading digit d (signed) followed by the remaining digits."""
    v = float(f"{abs(d)}{rest}")
    return -v if d < 0 else v


def _asdf_line(line):
    """Decode one AFFN/ASDF data line (first number = abscissa). Returns (values, line ends in DIF form)."""
    vals, kind, last, dif = [], None, None, 0.0
    for t in _TOK.findall(line):
        c, rest = t[0], t[1:]
        if c in _SQZ:
            v = _pseudo(_SQZ[c], rest)
            vals.append(v)
            kind, last = "abs", v
        elif c in _DIF:
            dif = _pseudo(_DIF[c], rest)
            v = vals[-1] + dif
            vals.append(v)
            kind, last = "dif", v
        elif c in _DUP:
            for _ in range(int(str(_DUP[c]) + rest) - 1):
                vals.append(vals[-1] + dif if kind == "dif" else last)
        else:
            v = float(t)
            vals.append(v)
            kind, last = "abs", v
    return vals, kind == "dif"


def _jcamp_block(lines, stem):
    meta, data, mode = {}, [], None
    for ln in lines:
        s = ln.strip()
        if s.startswith("##"):
            k, _, v = s[2:].partition("=")
            k = re.sub(r"[\s_\-/]", "", k).upper()
            meta[k] = v.strip()
            mode = None
            if k in ("XYDATA", "XYPOINTS", "DATATABLE"):
                mode = "xypoints" if (k == "XYPOINTS" or "XY.." in v.upper().replace(" ", "")) else "xydata"
            continue
        if mode and s and not s.startswith("$$"):
            data.append((mode, s.split("$$")[0]))
    xf, yf = _num(meta.get("XFACTOR")) or 1.0, _num(meta.get("YFACTOR")) or 1.0
    xs, ys = [], []
    if data and data[0][0] == "xypoints":
        for _, s in data:
            nums = [v for v in (_num(p) for p in re.split(r"[,;\s]+", s.strip()) if p) if v is not None]
            for j in range(0, len(nums) - 1, 2):
                xs.append(nums[j] * xf)
                ys.append(nums[j + 1] * yf)
    elif data:
        yr, prev_dif = [], False
        for _, s in data:
            vals, ends_dif = _asdf_line(s)
            if not vals:
                continue
            yv = vals[1:]
            if prev_dif and yr and yv:      # DIF check value: the first Y of a line repeats the last Y of the previous line
                yv = yv[1:]
            yr.extend(yv)
            prev_dif = ends_dif
        yr = yr[:int(_num(meta.get("NPOINTS")) or len(yr))]
        fx, lx = _num(meta.get("FIRSTX")), _num(meta.get("LASTX"))
        if fx is None or lx is None:
            raise ValueError("JCAMP XYDATA without FIRSTX/LASTX")
        xs = list(np.linspace(fx, lx, len(yr)))
        ys = [v * yf for v in yr]
    if not xs:
        return None
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    xu, yu = meta.get("XUNITS", "").upper(), meta.get("YUNITS", "").upper()
    if "1/CM" in xu or "CM-1" in xu or "CM^-1" in xu or "WAVENUMBER" in xu:
        x = 1e7 / x
    elif "MICROM" in xu or xu in ("UM", "MICRONS"):
        x = x * 1000.0
    if "TRANS" in yu:
        t = y / 100.0 if np.nanmax(y) > 1.5 else y
        y = -np.log10(np.clip(t, 1e-6, None))
    return _sorted(meta.get("TITLE") or stem, x, y)


def _read_jcamp(path):
    lines = path.read_text(encoding="utf-8", errors="ignore").replace("\r", "").split("\n")
    blocks, cur = [], []
    for ln in lines:
        if ln.strip().upper().startswith("##TITLE=") and cur:
            blocks.append(cur)
            cur = []
        cur.append(ln)
    if cur:
        blocks.append(cur)
    out = [b for b in (_jcamp_block(bl, path.stem) for bl in blocks) if b is not None]
    if not out:
        raise ValueError("no spectrum found in the JCAMP-DX file")
    return out


# ---------------------------------------------------------------- Thermo/Galactic SPC (new format, little-endian)
def _read_galactic_spc(path):
    b = path.read_bytes()
    ftflgs, fversn = b[0], b[1]
    if fversn != 0x4B:
        raise ValueError(f"unsupported SPC version byte 0x{fversn:02x} (only the new LSB format 0x4B)")
    fexp = struct.unpack_from("<b", b, 3)[0]
    fnpts, = struct.unpack_from("<i", b, 4)
    ffirst, flast = struct.unpack_from("<dd", b, 8)
    fnsub, = struct.unpack_from("<i", b, 24)
    fxtype = b[30]
    multi, txvals, txyxys = bool(ftflgs & 0x04), bool(ftflgs & 0x80), bool(ftflgs & 0x40)
    off, x_common = 512, None
    if txvals and not txyxys:
        x_common = np.frombuffer(b, "<f4", fnpts, off).astype(float)
        off += 4 * fnpts
    out = []
    for k in range(max(fnsub, 1) if multi else 1):
        sexp = struct.unpack_from("<b", b, off + 1)[0]
        snpts, = struct.unpack_from("<i", b, off + 16)
        off += 32
        npt = snpts if (txyxys and snpts > 0) else fnpts
        if txyxys:
            x = np.frombuffer(b, "<f4", npt, off).astype(float)
            off += 4 * npt
        else:
            x = x_common if x_common is not None else np.linspace(ffirst, flast, npt)
        e = sexp if multi else fexp
        if e == -128:
            y = np.frombuffer(b, "<f4", npt, off).astype(float)
        else:
            y = np.frombuffer(b, "<i4", npt, off).astype(float) * (2.0 ** e) / (2.0 ** 32)
        off += 4 * npt
        if fxtype == 1:          # wavenumber (cm-1)
            x = 1e7 / x
        elif fxtype == 2:        # micrometres
            x = x * 1000.0
        out.append(_sorted(path.stem if not multi or fnsub <= 1 else f"{path.stem}_{k + 1}", x, y))
    return out


def _read_spc(path):
    import olefile
    if olefile.isOleFile(str(path)):
        from chromoscaf.spc_shimadzu import read_spc
        d = read_spc(path)
        return [_sorted(path.stem, d["x"], d["y"])]
    return _read_galactic_spc(path)


# ---------------------------------------------------------------- dispatcher and writers
def read_spectra(path):
    """Return a list of (sample_name, x_nm, absorbance) read from any supported file."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".spc":
        return _read_spc(path)
    if ext in (".jdx", ".dx", ".jcamp", ".jcm"):
        return _read_jcamp(path)
    if ext in (".xlsx", ".xlsm"):
        return _read_excel(path)
    if ext == ".xls":
        raise ValueError(f"{path.name}: legacy .xls is not supported; save as .xlsx or .csv")
    if path.read_bytes()[:2048].lstrip().startswith(b"##"):
        return _read_jcamp(path)
    return _read_text(path)


def write_csv(path, rows, cols=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or (list(rows[0].keys()) if rows else [])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_matrix(path, row_names, col_names, X):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample"] + [str(v) for v in col_names])
        for n, row in zip(row_names, X):
            w.writerow([n] + ["" if not np.isfinite(v) else f"{v:.6g}" for v in row])
