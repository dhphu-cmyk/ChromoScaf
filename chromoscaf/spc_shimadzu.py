"""Read Shimadzu UVProbe .spc files (OLE2 compound documents).

Layout checked on UV-1800 (UVProbe) files:
  DataStorage1/DataSetGroup/DataSet1/DataSpectrumStorage/Data/X Data.1  float64 (nm)
  DataStorage1/DataSetGroup/DataSet1/DataSpectrumStorage/Data/Y Data.1  float64 (absorbance)
  .../Data/Data Header.1            int32 number of points, int32 data type
  .../MethodStorage/PageTextsN      int32, int32, pstr title, int32 n, n pairs (pstr key, pstr value)
  .../DataHistoryStorage/DataSetHistory  int32, 4 bytes, float64 OLE date, ...
pstr = 1 length byte + ASCII/cp1252 string.
"""
from __future__ import annotations

import datetime as dt
import struct
from pathlib import Path

import numpy as np
import olefile

ROOT = "DataStorage1/DataSetGroup/DataSet1/"


def _pstr(buf: bytes, i: int) -> tuple[str, int]:
    n = buf[i]
    s = buf[i + 1:i + 1 + n].decode("cp1252", errors="replace")
    return s, i + 1 + n


def _read_page(buf: bytes) -> tuple[str, list[tuple[str, str]]]:
    """Read one PageTextsN stream as (title, [(key, value)])."""
    i = 8
    title, i = _pstr(buf, i)
    (n,) = struct.unpack_from("<i", buf, i)
    i += 4
    pairs = []
    for _ in range(n):
        if i >= len(buf):
            break
        k, i = _pstr(buf, i)
        v, i = _pstr(buf, i) if i < len(buf) else ("", i)
        pairs.append((k.strip(), v.strip()))
    return title.strip("[]"), pairs


def _ole_date(x: float) -> str:
    return (dt.datetime(1899, 12, 30) + dt.timedelta(days=x)).strftime("%Y-%m-%d %H:%M:%S")


def read_spc(path: str | Path) -> dict:
    path = Path(path)
    ole = olefile.OleFileIO(str(path))
    try:
        if not ole.exists(ROOT + "DataSpectrumStorage/Data/X Data.1"):
            raise ValueError(f"{path.name}: no X Data.1 stream (not a UVProbe .spc file?)")
        x = np.frombuffer(ole.openstream(ROOT + "DataSpectrumStorage/Data/X Data.1").read(), "<f8").copy()
        y = np.frombuffer(ole.openstream(ROOT + "DataSpectrumStorage/Data/Y Data.1").read(), "<f8").copy()
        hdr = ole.openstream(ROOT + "DataSpectrumStorage/Data/Data Header.1").read()
        n_declared, dtype_code = struct.unpack_from("<ii", hdr, 0)

        params: dict[str, str] = {}
        for k in range(10):
            name = ROOT + f"MethodStorage/PageTexts{k}"
            if not ole.exists(name):
                continue
            try:
                title, pairs = _read_page(ole.openstream(name).read())
            except Exception as e:  # method parameters are optional: do not fail the spectrum
                params[f"PageTexts{k}_error"] = repr(e)
                continue
            for kk, vv in pairs:
                params[f"{title} | {kk.rstrip(':')}"] = vv

        created = ""
        history = ""
        hname = ROOT + "DataHistoryStorage/DataSetHistory"
        if ole.exists(hname):
            b = ole.openstream(hname).read()
            if len(b) >= 16:  # int32 + 4 bytes + float64 OLE date
                created = _ole_date(struct.unpack_from("<d", b, 8)[0])
            j = b.find(b"Created")
            if j > 0:
                history = b[j:j + b[j - 1]].decode("cp1252", errors="replace")
    finally:
        ole.close()

    if len(x) != len(y) or len(x) != n_declared:
        raise ValueError(f"{path.name}: X={len(x)}, Y={len(y)}, header={n_declared} points do not match")
    order = np.argsort(x)
    return {"file": path.name, "x": x[order], "y": y[order], "n": n_declared, "data_type": dtype_code, "created": created,
            "history": history, "parameters": params}


if __name__ == "__main__":
    import sys

    d = read_spc(sys.argv[1])
    print(d["file"], d["n"], "points", d["x"][0], "->", d["x"][-1], "nm; created", d["created"], "|", d["history"])
    print("Y min/max:", d["y"].min(), d["y"].max())
    for k, v in d["parameters"].items():
        print(f"  {k}: {v}")
