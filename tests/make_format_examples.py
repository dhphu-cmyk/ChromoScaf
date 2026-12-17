"""Write one synthetic test spectrum in every supported input format (examples/formats/) and check that read_spectra returns the
same spectrum from each. Run from the repository root: python tests/make_format_examples.py"""
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chromoscaf.io_utils import read_spectra  # noqa: E402

D = ROOT / "examples" / "formats"
D.mkdir(parents=True, exist_ok=True)
x = np.arange(220, 801, 1.0)
y = 0.8 * np.exp(-0.5 * ((x - 280) / 14) ** 2) + 0.5 * np.exp(-0.5 * ((x - 330) / 22) ** 2) + 0.02
y2 = 0.6 * np.exp(-0.5 * ((x - 256) / 13) ** 2) + 0.55 * np.exp(-0.5 * ((x - 368) / 30) ** 2) + 0.02

# 1 two-column CSV with a metadata header
(D / "two_column.csv").write_text("Sample: S1\nWavelength (nm),Abs\n" + "".join(f"{a:.1f},{b:.5f}\n" for a, b in zip(x, y)),
                                  encoding="utf-8")
# 2 wide table, tab separated
(D / "wide_table.txt").write_text("nm\tS1\tS2\n" + "".join(f"{a:.1f}\t{b:.5f}\t{c:.5f}\n" for a, b, c in zip(x, y, y2)),
                                  encoding="utf-8")
# 3 semicolon with decimal comma (European export)
(D / "decimal_comma.csv").write_text("nm;S1\n" + "".join(f"{a:.1f};{b:.5f}\n".replace(".", ",") for a, b in zip(x, y)),
                                     encoding="utf-8")
# 4 Agilent Cary/WinUV style: sample names over pairs of columns, trailing report after a blank line
cary = "S1,,S2,\nWavelength (nm),Abs,Wavelength (nm),Abs\n" + "".join(
    f"{a:.1f},{b:.5f},{a:.1f},{c:.5f}\n" for a, b, c in zip(x[::-1], y[::-1], y2[::-1])) + "\nMETHOD,Scan\nInstrument,Cary 60\n"
(D / "cary_paired.csv").write_text(cary, encoding="utf-8")
# 5 PerkinElmer ASCII .sp
(D / "perkinelmer.sp").write_text("PE UV       SUBTECH     SPECTRUM    ASCII       PEDS        4.00\n#HDR\nS1\n1\nnm\nA\n#GR\n"
                                  "220.0\n800.0\n#DATA\n" + "".join(f"{a:.2f}\t{b:.6f}\n" for a, b in zip(x, y)), encoding="utf-8")
# 6 JCAMP-DX, AFFN XYDATA and a second block in XYPOINTS
yi = np.round(y / 1e-5).astype(int)
lines = []
for i in range(0, len(x), 10):
    lines.append(f"{x[i]:.1f} " + " ".join(str(v) for v in yi[i:i + 10]))
(D / "jcamp_affn.jdx").write_text(
    "##TITLE=S1\n##JCAMP-DX=4.24\n##DATA TYPE=UV/VIS SPECTRUM\n##XUNITS=NANOMETERS\n##YUNITS=ABSORBANCE\n##XFACTOR=1\n"
    "##YFACTOR=0.00001\n##FIRSTX=220\n##LASTX=800\n##NPOINTS=581\n##XYDATA=(X++(Y..Y))\n" + "\n".join(lines) + "\n##END=\n"
    "##TITLE=S2\n##JCAMP-DX=4.24\n##XUNITS=NANOMETERS\n##YUNITS=ABSORBANCE\n##XYPOINTS=(XY..XY)\n"
    + "".join(f"{a:.1f}, {b:.5f}\n" for a, b in zip(x, y2)) + "##END=\n", encoding="utf-8")


# 7 JCAMP-DX compressed (DIFDUP): encode with SQZ first value, DIF for differences, DUP for repeats; Y check value per line
def sqz(v):
    s = str(abs(v))
    return ("@ABCDEFGHI"[int(s[0])] if v >= 0 else "abcdefghi"[int(s[0]) - 1]) + s[1:]


def dif(v):
    s = str(abs(v))
    return ("%JKLMNOPQR"[int(s[0])] if v >= 0 else "jklmnopqr"[int(s[0]) - 1]) + s[1:]


def dup(n):
    s = str(n)
    return "STUVWXYZs"[int(s[0]) - 1] + s[1:]


rows = []
i = 0
while i < len(x):
    seg = yi[i:i + 12]
    toks = [sqz(int(seg[0]))]
    k = 1
    while k < len(seg):
        d = int(seg[k] - seg[k - 1])
        run = 1
        while k + run < len(seg) and int(seg[k + run] - seg[k + run - 1]) == d:
            run += 1
        toks.append(dif(d) + (dup(run) if run > 1 else ""))
        k += run
    rows.append(f"{x[i]:.0f}" + "".join(toks))
    i += 11                         # next line starts with the last Y of this line (DIF check value)
(D / "jcamp_difdup.dx").write_text(
    "##TITLE=S1\n##JCAMP-DX=5.01\n##XUNITS=NANOMETERS\n##YUNITS=ABSORBANCE\n##XFACTOR=1\n##YFACTOR=0.00001\n##FIRSTX=220\n"
    "##LASTX=800\n##NPOINTS=581\n##XYDATA=(X++(Y..Y))\n" + "\n".join(rows) + "\n##END=\n", encoding="utf-8")

# 8 Thermo/Galactic SPC, new format, float Y, evenly spaced X
hdr = bytearray(512)
hdr[0], hdr[1], hdr[3] = 0x00, 0x4B, 0x80
struct.pack_into("<i", hdr, 4, len(x))
struct.pack_into("<dd", hdr, 8, float(x[0]), float(x[-1]))
struct.pack_into("<i", hdr, 24, 1)
hdr[30] = 3                          # x type: nanometres
sub = bytearray(32)
sub[1] = 0x80
(D / "galactic.spc").write_bytes(bytes(hdr) + bytes(sub) + y.astype("<f4").tobytes())

# 9 Excel
try:
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["nm", "S1", "S2"])
    for a, b, c in zip(x, y, y2):
        ws.append([float(a), float(b), float(c)])
    wb.save(D / "excel_table.xlsx")
except ImportError:
    print("openpyxl not installed: Excel example skipped")

# ---- check
ok = True
ref = {"S1": y, "S2": y2}
for f in sorted(D.iterdir()):
    try:
        out = read_spectra(f)
    except Exception as e:
        print(f"FAIL {f.name}: {e}")
        ok = False
        continue
    msg = []
    for name, xx, yy in out:
        key = "S2" if name.endswith("S2") or name == "S2" else "S1"
        err = float(np.max(np.abs(np.interp(x, xx, yy) - ref[key])))
        msg.append(f"{name} ({len(xx)} pts, max |dA| {err:.1e})")
        ok &= err < 1e-4
    print(f"{'OK  ' if all(float(np.max(np.abs(np.interp(x, xx, yy) - ref['S2' if (n == 'S2' or n.endswith('S2')) else 'S1']))) < 1e-4 for n, xx, yy in out) else 'FAIL'} {f.name}: " + "; ".join(msg))
print("ALL FORMATS READ CORRECTLY" if ok else "SOME FORMATS FAILED")
sys.exit(0 if ok else 1)
