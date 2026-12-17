"""ChromoScaf (Chromophore + Scaffold): machine-learning interpretation of UV-Vis spectra of plant extracts.

For each UV-Vis spectrum (240-700 nm) the program reports:
1) the share of absorption area (240-700 nm) contributed by five band-defined super-groups (270-290, 310-340, 350-390 nm, anthocyanin,
   other), leaf pigments and non-specific background, from an ensemble of 25 1D CNNs, with error intervals, confidence levels and an
   applicability-domain flag (nearest-neighbour distance; a Mahalanobis distance in the CNN feature space is reported alongside);
2) a scaffold profile: probability (Platt calibration per scaffold) that each of 26 natural-product scaffolds contributes >= 5 % of the specific absorption,
   with tiers very likely (>= 0.8), likely (0.6-0.8), candidate (0.4-0.6), weak candidate (< 0.4), read through the reliability level
   of each scaffold (A recognised, B needs verification, C band level only; SCAFFOLD_RELIABILITY) into reportable scaffolds,
   hypotheses to verify and band-level statements (column scaffold_profile_interpretation, file chromoscaf_scaffold_reliability.csv),
   with the recognition ceiling of each scaffold (recall on simulated mixtures with unseen compounds, on a simulator close to
   measured extracts) and
   the scaffolds it is most often confused with;
3) similarity matrices between samples from a learned spectral embedding, and one that ignores leaf pigments.
The absorption bands present (share >= 0.05 of the specific absorption; columns band_present, top_band) are reported before the
scaffold profile because they are more reliable on simulated mixtures; three scaffolds whose simulated metrics are close to chance
(NEAR_CHANCE: terpenoid enone, salicylic acid, benzylisoquinoline) carry a note. Each band also has a calibrated probability of being
present (columns band_prob_*, band_probability; BAND_CALIBRATION).
Shares are fractions of absorption area, not concentrations. See README.md for validation and limitations.

Usage: python -m chromoscaf --out RESULTS_DIR [--sample-table samples.csv] [--solvent methanol] [--rename OLD=NEW ...]
                            [--neighbours 3] [--no-figure] [--no-aux] [--no-pigment-free] [--model DIR] [--aux-model DIR]
                            [--pigment-free-model DIR] FILE [FILE ...]
All options are described below. The options of a run are printed at the start and written to chromoscaf_run_options.json.
FILE: delimited text (two columns nm/absorbance, a wide table with one column per sample, Agilent Cary paired columns, decimal
commas), PerkinElmer ASCII .sp, JCAMP-DX (.jdx/.dx), SPC (Shimadzu UVProbe or Thermo/Galactic) or Excel .xlsx (see chromoscaf/io_utils.py).
Measure spectra from 240 to 700 nm with A_max <= 2. Spectra that end after 450 nm are read (the missing red end is extrapolated), but
the anthocyanin and leaf-pigment outputs of spectra that end before 700 nm are not reliable (README.md, Limitations).
Weights are read from models/ (see download_weights.py).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chromoscaf.io_utils import read_spectra, write_csv, write_matrix  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.environ.get("CHROMOSCAF_MODEL", str(REPO / "models" / "main"))
DEFAULT_AUX = os.environ.get("CHROMOSCAF_AUX_MODEL", str(REPO / "models" / "auxiliary"))
DEFAULT_PIGMENT_FREE = os.environ.get("CHROMOSCAF_PIGMENT_FREE_MODEL", str(REPO / "models" / "pigment_free_embedding"))
GRID = np.arange(240, 701, 2, dtype=float)
LEAF_PIGMENTS = ("chlorophyll", "carotenoid")
QY_THRESHOLD = 0.005          # chlorophyll suggested while relative dA665 is below this value -> anomaly
LEAF_PARTS = ("leaf", "leaves", "foliage")
COLORS = {"band_270_290": "#0534FF", "band_310_340": "#FF2701", "band_350_390": "#FF9301", "anthocyanin": "#BD38E9",
          "other": "#010101", "leaf_pigment": "#01C701", "background": "#595959"}
SG_DESCRIPTION = {
    "band_270_290": "270-290 nm band (simple phenols, flavanones, isoflavones, flavan-3-ols, lignans, iridoids...)",
    "band_310_340": "310-340 nm band (hydroxycinnamic acids, flavones, coumarins, stilbenes)",
    "band_350_390": "350-390 nm band (flavonols and glycosides, chalcones, aurones, ellagic acid)",
    "anthocyanin": "anthocyanins (~520 nm)",
    "other": "other (alkaloids, quinones, betalains, phyllobilins and classes with few library compounds)",
    "leaf_pigment": "leaf pigments (chlorophylls, pheophytins, carotenoids)",
    "background": "non-specific background (end absorption < 240 nm, browning polymers, proteins, nucleotides, HMF)"}
SG_SHORT = {"band_270_290": "270-290 nm band", "band_310_340": "310-340 nm band", "band_350_390": "350-390 nm band",
            "anthocyanin": "anthocyanin", "other": "other (alkaloids, quinones...)"}
USABLE = {"in": "yes", "edge": "caution", "out": "no"}
LEVELS = ["high", "medium", "low", "very_low"]

# Reliability of each scaffold when the scaffold profile is read. It changes no probability; it only says which statements the UV
# spectrum supports. Source: measured spectra of 31 reference compounds, most of them new to the model (29 without a measured spectrum
# in the training library, 21 absent from it altogether), mixed into simulated extracts; recall at precision 0.80 on the simulated
# test set; measured standard mixtures (Paula et al. 2017: the flavonol scaffold of quercetin ranked first in 25/25).
#   A "recognised": scaffold with its own chromophore; recall at precision 0.80 >= 0.35 on simulated data or recognised on measured
#     spectra -> probability >= 0.6 (likely or very likely) can be reported as a result of the UV spectrum; lower is a hypothesis.
#   B "needs verification": ranked correctly but often confused with scaffolds absorbing in the same band (stilbene with
#     hydroxycinnamic acids/coumarins; flavone with flavonol; flavan-3-ols only partly recognised on measured spectra) -> only
#     probability >= 0.8 (very likely) can be reported; the rest are hypotheses to verify by NMR, HPLC-DAD or LC-MS.
#   C "band level only": on measured spectra the scaffold could not be told apart (lignans, simple phenols, galloyl, salicylic acid,
#     steroid/terpenoid enones and iridoids overlap in the 270-290 nm band; alkaloids were read as 270-290 nm polyphenols) -> do not
#     name the scaffold, report only the absorption band.
SCAFFOLD_RELIABILITY = {
    "flavonol": "A", "chalcone_aurone": "A", "anthocyanin": "A", "betalain": "A", "phyllobilin": "A",
    "flavone": "B", "flavanone": "B", "isoflavone": "B", "hydroxycinnamic": "B", "coumarin": "B", "flavan3ol": "B", "stilbene": "B",
    "quinone": "B", "aporphine": "B",
    "lignan": "C", "phenol_simple": "C", "hydroxybenzoic": "C", "salicylic": "C", "phenol_carbonyl": "C", "iridoid": "C",
    "enone_terpenoid": "C", "ellagic": "C", "indole_alkaloid": "C", "purine": "C", "benzylisoquinoline": "C", "quinoline": "C"}
RELIABILITY_NAME = {"A": "recognised", "B": "needs verification", "C": "band level only"}
# Scaffolds whose metrics on simulated mixtures are close to chance (range over the three simulators closest to measured extracts).
# The probabilities are unchanged; a note is added to the interpretation column, chromoscaf_scaffold_reliability.csv (column
# near_chance) and the report.
NEAR_CHANCE = {
    "enone_terpenoid": "AUPRC only 1.2-1.3 times the prevalence; F1 at p >= 0.30 close to 0",
    "salicylic": "AUPRC 0.065-0.070 against a prevalence of 0.018-0.042; F1 at p >= 0.30 = 0",
    "benzylisoquinoline": "AUPRC only 1.5-2.0 times the prevalence; F1 at p >= 0.30 = 0"}
# Absorption-band level: estimated share of each of the five bands within the specific absorption (columns spec_*); a band is
# "present" when its share is >= 0.05 (the same rule as the scaffold labels). It is an estimated share, not a probability.
BAND_KEYS = ("band_270_290", "band_310_340", "band_350_390", "anthocyanin", "other")
BAND_THRESHOLD = 0.05
BAND_DISPLAY = 0.30
# Probability that each band is present (share of the specific absorption >= 0.05): Platt scaling per band,
# p = sigmoid(a * logit(s) + b), fitted on out-of-fold mixtures of the simulator closest to measured extracts; on three other
# simulators the expected calibration error was 0.010-0.026. models/main/band_calibration.json ({"bands": {...}}) overrides it.
BAND_CALIBRATION = {"band_270_290": {"a": 0.9566977918089123, "b": 1.7444810608318728}, "band_310_340": {"a": 0.9870888855515624, "b": 1.2589095243419517}, "band_350_390": {"a": 0.7383605945365843, "b": 0.8330980732291082}, "anthocyanin": {"a": 2.0355431378186664, "b": 5.245397585731598}, "other": {"a": 0.7133817800938671, "b": 0.1188070531256876}}


def band_probability(s, par):
    s = min(max(float(s), 1e-6), 1 - 1e-6)
    return float(1 / (1 + np.exp(-(par["a"] * np.log(s / (1 - s)) + par["b"]))))
# Calibrated probabilities and the likelihood ratio: p = sigmoid(a * logit(s) + b) per scaffold (Platt scaling on out-of-fold
# predictions); pi_bar = mean calibrated probability on the simulated mixtures; likelihood ratio = odds(p) / odds(pi_bar).
EPS_SCORE, EPS_LR = 1e-6, 1e-3


def interpret_scaffolds(shown, scaffold_names, domain):
    """shown: [(probability, scaffold id)] for the scaffolds at or above the display threshold. Returns the interpretation by
    scaffold reliability (SCAFFOLD_RELIABILITY): reportable / hypothesis to verify / band level only."""
    if domain == "out":
        return "outside domain: scaffolds not read"
    if not shown:
        return "no scaffold >= display threshold (top-ranked scaffold for reference only)"
    groups = {"reportable": [], "hypothesis to verify": [], "band level only": []}
    for p, sid in shown:
        lv = SCAFFOLD_RELIABILITY.get(sid, "B")
        if lv == "C":
            k = "band level only"
        elif (lv == "A" and p >= 0.6) or (lv == "B" and p >= 0.8):
            k = "reportable"
        else:
            k = "hypothesis to verify"
        groups[k].append(f"{scaffold_names.get(sid, sid)} {p:.2f}" + (" (near chance on simulated data)" if sid in NEAR_CHANCE else ""))
    return "; ".join(f"{k}: {', '.join(v)}" for k, v in groups.items() if v)


def preprocess(x, y):
    """Grid 240-700 nm, step 2; beyond the measured red end: exponential decay (15 nm); subtract a negative baseline; clip
    negatives; divide by the maximum. Returns (spectrum, warnings)."""
    o = np.argsort(x)
    x, y = np.asarray(x, float)[o], np.asarray(y, float)[o]
    warn = []
    if x.min() > 241:
        return None, f"does not cover 240 nm (starts at {x.min():.0f} nm)"
    if x.max() < 450:
        return None, f"measured only to {x.max():.0f} nm (>= 450 nm required)"
    if x.max() < 600:
        warn.append(f"measured to {x.max():.0f} nm: the part above {x.max():.0f} nm is extrapolated; leaf pigments/anthocyanins "
                    "are less reliable")
    amax = float(np.nanmax(y[(x >= 240) & (x <= 700)]))
    if amax > 2.0:
        warn.append(f"A_max {amax:.2f} > 2: possible saturation, dilute")
    if amax < 0.15:
        warn.append(f"A_max {amax:.2f} < 0.15: weak signal")
    tail = y[(x > min(x.max(), 700) - 40) & (x <= 700)]
    base = float(np.mean(tail)) if len(tail) else 0.0
    r = np.interp(GRID, x, y)
    beyond = GRID > x.max()
    if beyond.any():
        r[beyond] = np.interp(x.max(), x, y) * np.exp(-(GRID[beyond] - x.max()) / 15.0)
    if base < 0:
        r = r - base
    r = np.clip(r, 0, None)
    if r.max() <= 0:
        return None, "empty spectrum after baseline subtraction"
    return (r / r.max()).astype(np.float32), "; ".join(warn)


def build_networks(torch, nn, F):
    def channels(x):
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        k = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32) / 16
        xs = F.conv1d(x[:, None], k.view(1, 1, -1), padding=2)[:, 0]
        d1 = torch.zeros_like(xs)
        d1[:, 1:-1] = (xs[:, 2:] - xs[:, :-2]) / 2
        d1s = F.conv1d(d1[:, None], k.view(1, 1, -1), padding=2)[:, 0]
        d2 = torch.zeros_like(xs)
        d2[:, 1:-1] = d1s[:, 2:] - d1s[:, :-2]
        return torch.stack([x, d1 * 20, d2 * 200], 1)

    class Block(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.c1 = nn.Conv1d(c, c, 7, padding=3 * d, dilation=d)
            self.b1 = nn.BatchNorm1d(c)
            self.c2 = nn.Conv1d(c, c, 7, padding=3 * d, dilation=d)
            self.b2 = nn.BatchNorm1d(c)

        def forward(self, x):
            y = F.gelu(self.b1(self.c1(x)))
            return F.gelu(x + self.b2(self.c2(y)))

    def trunk(c):
        return (nn.Sequential(nn.Conv1d(3, c, 9, padding=4), nn.BatchNorm1d(c), nn.GELU()),
                nn.Sequential(Block(c, 1), Block(c, 2), Block(c, 4), nn.MaxPool1d(2), Block(c, 1), Block(c, 2), Block(c, 4)))

    class CNN(nn.Module):
        def __init__(self, n_out, c=96):
            super().__init__()
            self.stem, self.body = trunk(c)
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(c * 115, 512), nn.GELU(), nn.Dropout(0.2),
                                      nn.Linear(512, n_out))

        def forward(self, x):
            return self.head(self.body(self.stem(x)))

    class EmbeddingNet(nn.Module):
        def __init__(self, n_out, c=96, d=64):
            super().__init__()
            self.stem, self.body = trunk(c)
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(c * 115, 512), nn.GELU())
            self.emb = nn.Linear(512, d)
            self.aux_head = nn.Linear(512, n_out)

        def forward(self, x):
            h = self.head(self.body(self.stem(x)))
            return F.normalize(self.emb(h).float(), dim=1)

    return channels, CNN, EmbeddingNet


def confidence_level(sd, thr):
    for lv in ("high", "medium", "low"):
        if sd < thr[lv]:
            return lv
    return "very_low"


def main():
    ap = argparse.ArgumentParser(prog="python -m chromoscaf", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", metavar="FILE",
                    help="spectrum files: delimited text, .sp, .jdx/.dx, .spc or .xlsx; one file may hold several samples")
    ap.add_argument("--out", required=True, metavar="DIR", help="output directory, created if missing; required")
    ap.add_argument("--solvent", default="methanol",
                    help="solvent of the spectra; only checked: a warning is printed if it is not methanol or ethanol, "
                         "the predictions do not change (default: methanol)")
    ap.add_argument("--model", default=DEFAULT_MODEL, metavar="DIR",
                    help="main model directory (default: models/main, or $CHROMOSCAF_MODEL)")
    ap.add_argument("--aux-model", default=DEFAULT_AUX, metavar="DIR",
                    help="auxiliary model: alkaloid/quinone/betalain/phyllobilin scaffolds and leaf pigments "
                         "(default: models/auxiliary, or $CHROMOSCAF_AUX_MODEL)")
    ap.add_argument("--no-aux", action="store_true", help="do not run the auxiliary model (default: run it)")
    ap.add_argument("--pigment-free-model", default=DEFAULT_PIGMENT_FREE, metavar="DIR",
                    help="pigment-free embedding directory (default: models/pigment_free_embedding, "
                         "or $CHROMOSCAF_PIGMENT_FREE_MODEL)")
    ap.add_argument("--no-pigment-free", action="store_true",
                    help="do not compute the pigment-free similarity (default: compute it)")
    ap.add_argument("--rename", nargs="*", default=[], metavar="OLD=NEW",
                    help="rename samples, e.g. --rename S1=leaf_MeOH S2=bark_MeOH (default: keep the names in the files)")
    ap.add_argument("--sample-table", metavar="CSV",
                    help="CSV with columns sample, plant_part: leaf pigments in a non-leaf extract are flagged (default: none)")
    ap.add_argument("--neighbours", type=int, default=3, metavar="N",
                    help="number of nearest samples listed for each sample in the neighbour tables (default: 3)")
    ap.add_argument("--no-figure", action="store_true",
                    help="do not draw chromoscaf_supergroups.png (default: draw it)")
    a = ap.parse_args()
    bad = [s for s in a.rename if "=" not in s]
    if bad:
        ap.error(f"--rename expects OLD=NEW, got: {' '.join(bad)}")
    if a.neighbours < 1:
        ap.error("--neighbours must be at least 1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    options = {"files": [Path(f).name for f in a.files], "solvent": a.solvent,
               "model": Path(a.model).name, "auxiliary_model": None if a.no_aux else Path(a.aux_model).name,
               "pigment_free_model": None if a.no_pigment_free else Path(a.pigment_free_model).name,
               "rename": a.rename, "sample_table": Path(a.sample_table).name if a.sample_table else None,
               "neighbours": a.neighbours, "figure": not a.no_figure}
    print("ChromoScaf options: " + ", ".join(f"{k}={v}" for k, v in options.items()), flush=True)
    with open(out / "chromoscaf_run_options.json", "w", encoding="utf-8") as fh:
        json.dump(options, fh, ensure_ascii=False, indent=1)
    mdir = Path(a.model)
    if not (mdir / "cnn_ensemble.pt").exists():
        sys.exit(f"No model found in {mdir} (run download_weights.py, or set --model / CHROMOSCAF_MODEL)")
    if a.solvent.lower() not in ("methanol", "ethanol", "meoh", "etoh"):
        print(f"[warning] the model was trained on spectra in polar solvents (mainly MeOH/EtOH); {a.solvent} may deviate",
              file=sys.stderr)
    ren = dict(s.split("=", 1) for s in a.rename)

    names, R, warns, qy = [], [], {}, {}
    for f in a.files:
        for k, x, v in read_spectra(f):
            k2 = ren.get(k, k)
            if k2 in names or k2 in warns:          # the same sample name in several files: prefix the file name
                k2 = f"{Path(f).stem}:{k2}"
            r, w = preprocess(x, v)
            if r is None:
                print(f"[skipped] {k2}: {w}", file=sys.stderr)
                continue
            names.append(k2)
            R.append(r)
            warns[k2] = w
            # chlorophyll/pheophytin Qy band on the raw spectrum: A665 minus a straight baseline between 640 and 690 nm;
            # relative = divided by A_max (240-700 nm)
            xx, vv = np.asarray(x, float), np.asarray(v, float)
            o = np.argsort(xx)
            xx, vv = xx[o], vv[o]
            mm = (xx >= 240) & (xx <= 700)
            if xx[0] <= 640 and xx[-1] >= 690 and mm.any():
                dd = float(np.interp(665, xx, vv) - 0.5 * (np.interp(640, xx, vv) + np.interp(690, xx, vv)))
                am = float(vv[mm].max())
                qy[k2] = (dd, dd / am if am > 0 else float("nan"))
    part = {}
    if a.sample_table:
        import csv
        with open(a.sample_table, encoding="utf-8-sig") as fh:
            for rr in csv.DictReader(fh):
                kk = rr.get("sample")
                if kk:
                    part[ren.get(kk, kk)] = (rr.get("plant_part") or "").strip()
    if not R:
        sys.exit("No usable spectra")
    R = np.stack(R)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    channels, CNN, EmbeddingNet = build_networks(torch, nn, F)
    feat = channels(R)

    def run_cnn(d, penultimate=False):
        g = torch.load(d / "cnn_ensemble.pt", map_location="cpu", weights_only=False)
        res, pen = [], []
        with torch.no_grad():
            for sd in g["state_dicts"]:
                m = CNN(len(g["classes"]))
                m.load_state_dict({k: v.float() for k, v in sd.items()})
                m.eval()
                res.append(torch.softmax(m(feat), 1).numpy())
                if penultimate:   # 512-d penultimate features (Mahalanobis applicability domain)
                    pen.append(m.head[3](m.head[2](m.head[0](m.body(m.stem(feat))))).double().numpy())
        return np.stack(res), list(g["classes"]), g["supergroups"], pen

    P, CLS, SG, PEN = run_cnn(mdir, penultimate=(mdir / "domain_mahalanobis.npz").exists())   # P: (25, n, classes)
    idx = [[CLS.index(c) for c in v] for v in SG.values()]
    G = np.stack([P[..., i].sum(-1) for i in idx], -1)
    Gm = G.mean(0)
    Pm, Ps = P.mean(0), P.std(0)
    PRED = {"main": (Pm, CLS)}
    aux = Path(a.aux_model) if a.aux_model and not a.no_aux else None
    LP = None
    if aux is not None and (aux / "cnn_ensemble.pt").exists() and (aux / "leaf_pigment_thresholds.json").exists():
        P2, CLS2, SG2, _ = run_cnn(aux)
        P2m = P2.mean(0)
        PRED["aux"] = (P2m, CLS2)
        LP = json.load(open(aux / "leaf_pigment_thresholds.json", encoding="utf-8"))["leaf_pigments"]
        write_csv(out / "chromoscaf_root_classes_aux.csv", [{"sample": t, "model": aux.name, **{c: round(float(P2m[i, j]), 3)
                                                       for j, c in enumerate(CLS2)}} for i, t in enumerate(names)])
    elif aux is not None:
        print(f"[warning] auxiliary model not usable in {aux} (cnn_ensemble.pt or leaf_pigment_thresholds.json missing)",
              file=sys.stderr)
    SP = json.load(open(mdir / "scaffold_profile.json", encoding="utf-8")) if (mdir / "scaffold_profile.json").exists() else None
    BC = BAND_CALIBRATION
    if (mdir / "band_calibration.json").exists():
        BC = json.load(open(mdir / "band_calibration.json", encoding="utf-8"))["bands"]

    pc = mdir / "scaffold_recognition_ceiling.json"
    CEIL = json.load(open(pc, encoding="utf-8"))["scaffolds"] if pc.exists() else {}

    def ceiling_columns(sid):
        """Recognition ceiling of a scaffold (new columns of chromoscaf_scaffold_reliability.csv)."""
        if not CEIL:
            return {}
        c = CEIL.get(sid)
        if not c:
            return {"recognition_tier": "", "recall_ceiling": "", "often_confused_with": ""}
        return {"recognition_tier": c["tier"], "recall_ceiling": c["recall_ceiling"],
                "often_confused_with": "; ".join(f"{k} {p:.3f}" for k, p in c["often_confused_with"])}

    def role(m):
        return "main" if m["model"].startswith("main") else "aux"

    def tier(p):
        return next(t for ng, t in SP["tiers"] if p >= ng)

    # sd for confidence levels: same scale as the calibration (sd between the 5 models of a fold), root mean variance over folds
    Gf = G.reshape(5, 5, *G.shape[1:])
    Gs = np.sqrt(Gf.var(1).mean(0))
    Gs25 = G.std(0)
    cal = json.load(open(mdir / "calibration.json", encoding="utf-8"))
    thr = cal["sd_thresholds"]

    # Mahalanobis domain, computed in parallel: it changes neither the `domain`/`usable` columns (nearest-neighbour distance) nor
    # the scaffold profile. Distance of the penultimate features of each of the 25 CNNs to 6,000 simulated mixtures (mean mu,
    # precision P = pseudo-inverse of the Ledoit-Wolf covariance), averaged over the CNNs; plus the mean between-model sd of the
    # super-groups. Percentiles and P95/P99 thresholds refer to the same 6,000 simulated mixtures.
    MAH = None
    if PEN:
        dm = np.load(mdir / "domain_mahalanobis.npz", allow_pickle=False)
        dist = []
        for k, h in enumerate(PEN):
            dd_ = h - dm["mu"][k].astype(np.float64)
            dist.append(np.sqrt(np.clip(np.einsum("ij,jk,ik->i", dd_, dm["P"][k].astype(np.float64), dd_), 0, None)))
        MAH = {"mahalanobis": np.mean(dist, 0), "supergroup_sd": Gs.mean(-1), "ref": dm}

    def embed(path):
        ge = torch.load(path, map_location="cpu", weights_only=False)
        S_ = []
        with torch.no_grad():
            for sd in ge["state_dicts"]:
                m = EmbeddingNet(len(ge["classes"]), d=ge["embedding_dim"])
                m.load_state_dict({k: v.float() for k, v in sd.items()})
                m.eval()
                z = m(feat).numpy()
                S_.append(z @ z.T)
        return np.mean(S_, 0)

    S = embed(mdir / "embedding.pt")
    S_pf, mf_pf = None, {}
    pfd = Path(a.pigment_free_model) if a.pigment_free_model and not a.no_pigment_free else None
    if pfd is not None and (pfd / "embedding.pt").exists():
        S_pf = embed(pfd / "embedding.pt")
        if (pfd / "manifest.json").exists():
            mf_pf = json.load(open(pfd / "manifest.json", encoding="utf-8"))
    elif pfd is not None:
        print(f"[warning] no pigment-free embedding in {pfd}; skipped", file=sys.stderr)

    ref = np.load(mdir / "domain_reference.npz")
    from scipy.signal import savgol_filter
    d1 = savgol_filter(R.astype(float), 9, 2, deriv=1, axis=1) * 10
    Fx = np.concatenate([R, d1], 1)
    Fx = Fx / np.linalg.norm(Fx, axis=1, keepdims=True)
    nn_d = 1 - (Fx @ ref["F"].astype(np.float32).T).max(1)
    pv = np.array([(ref["nn_reference"] < v).mean() for v in nn_d])

    sgs = list(SG)
    mf = json.load(open(mdir / "manifest.json", encoding="utf-8"))
    lower = mf.get("measured_error_lower_bound")
    rows = []
    for i, t in enumerate(names):
        row = {"sample": t}
        lv_all, w_co = [], []
        for j, c in enumerate(sgs):
            lv = confidence_level(Gs[i, j], thr)
            row[c] = round(float(Gm[i, j]), 3)
            row[f"sd_{c}"] = round(float(Gs[i, j]), 3)
            row[f"sd25_{c}"] = round(float(Gs25[i, j]), 3)
            row[f"confidence_{c}"] = lv
            if Gm[i, j] >= 0.1:
                lv_all.append(lv)
                w_co.append((float(Gm[i, j]), float(Gs[i, j]), lv))
        if w_co:
            wt = sum(p for p, _, _ in w_co)
            sd_m = sum(p * s for p, s, _ in w_co) / wt
            row["sd_mean"] = round(sd_m, 3)
            row["confidence_overall"] = confidence_level(sd_m, thr)
        else:
            row["sd_mean"] = 0.0
            row["confidence_overall"] = "high"
        row["confidence_worst"] = max(lv_all, key=LEVELS.index) if lv_all else "high"
        if w_co:
            hi = sum(p * cal["expected_error_by_level"][lv] for p, _, lv in w_co) / sum(p for p, _, _ in w_co)
            row["expected_error_upper"] = round(hi, 3)
            row["measured_error_lower"] = round(min(lower, hi), 3) if lower is not None else ""
        row["domain_distance"] = round(float(nn_d[i]), 4)
        row["domain_percentile"] = round(float(pv[i]), 3)
        row["domain"] = "out" if pv[i] > 0.99 else ("edge" if pv[i] > 0.95 else "in")
        row["usable"] = USABLE[row["domain"]]
        row["warnings"] = warns[t]
        if "background" in sgs:   # share within the specific absorption (background removed, renormalised to 1)
            k = sgs.index("background")
            rest = 1 - Gm[i, k]
            for j, c in enumerate(sgs):
                if c != "background":
                    row[f"spec_{c}"] = round(float(Gm[i, j] / max(rest, 1e-9)), 3)
                    row.setdefault("_spec", {})[c] = float(Gm[i, j] / max(rest, 1e-9))   # unrounded, for band_probability
            if "leaf_pigment" in sgs:   # share outside leaf pigments (background and leaf pigments removed)
                rest2 = rest - Gm[i, sgs.index("leaf_pigment")]
                for j, c in enumerate(sgs):
                    if c not in ("background", "leaf_pigment"):
                        row[f"nonleaf_{c}"] = round(float(Gm[i, j] / max(rest2, 1e-9)), 3)
        # leaf pigments (auxiliary model): share of the specific part >= threshold and >= 0.5 of the leaf-pigment super-group
        det = []
        if LP and row["domain"] != "out":
            P2m_, CLS2_ = PRED["aux"]
            background_share = float(P2m_[i, CLS2_.index("background")]) if "background" in CLS2_ else 0.0
            members = [c for c in CLS2_ if c in LEAF_PIGMENTS]
            ps = sum(float(P2m_[i, CLS2_.index(c)]) for c in members) / max(1 - background_share, 1e-9)
            for c, v in LP.items():
                pc = float(P2m_[i, CLS2_.index(c)]) / max(1 - background_share, 1e-9)
                if pc >= v["threshold"] and pc / max(ps, 1e-9) >= v["min_share_of_supergroup"]:
                    det.append((c, pc))
            det.sort(key=lambda z: -z[1])
        row["leaf_pigment_detected"] = "; ".join(f"{c} {pc:.2f}" for c, pc in det)
        dd, dr = qy.get(t, (None, None))
        row["dA665"] = round(dd, 4) if dd is not None else ""
        row["dA665_rel"] = round(dr, 4) if dr is not None else ""
        an = []
        if any(c == "chlorophyll" for c, _ in det) and dr is not None and dr < QY_THRESHOLD:
            an.append(f"chlorophyll suggested but no 665 nm band (relative dA665 {dr:.4f} < {QY_THRESHOLD})")
        pp = part.get(t, "")
        if det and pp and pp.lower() not in LEAF_PARTS:
            an.append(f"{', '.join(c for c, _ in det)} in an extract from {pp}")
        row["leaf_pigment_anomaly"] = "; ".join(an)
        pf = "nonleaf_" if any(f"nonleaf_{c}" in row for c in sgs) else ("spec_" if any(f"spec_{c}" in row for c in sgs) else "")
        kk = [(c, row[f"{pf}{c}"]) for c in sgs if f"{pf}{c}" in row and c not in ("background", "leaf_pigment")]
        if kk:
            c0, v0 = max(kk, key=lambda z: z[1])
            row["dominant_absorption"] = f"{SG_SHORT.get(c0, c0)} {v0:.2f}" + ("" if v0 >= 0.4 else " (not dominant)")
        else:
            row["dominant_absorption"] = ""
        # scaffold profile: probability for every scaffold, sorted (ties keep the order of scaffold_profile.json)
        hs = []
        if SP and row["domain"] != "out":
            for order, (sid, m) in enumerate(SP["scaffolds"].items()):
                if role(m) in PRED:
                    Pm_, CLS_ = PRED[role(m)]
                    background_share = float(Pm_[i, CLS_.index("background")]) if "background" in CLS_ else 0.0
                    v = sum(float(Pm_[i, CLS_.index(c)]) for c in m["root_classes"]) / max(1 - background_share, 1e-9)
                    if m.get("calibration") == "platt":
                        s_ = min(max(v, EPS_SCORE), 1 - EPS_SCORE)
                        p_ = float(1 / (1 + np.exp(-(m["a"] * np.log(s_ / (1 - s_)) + m["b"]))))
                    else:   # isotonic table (older weight releases)
                        p_ = float(np.interp(v, m["x"], m["y"]))
                    hs.append((p_, order, sid))
            hs.sort(key=lambda z: (-z[0], z[1]))
        if SP:
            show = [x for x in hs if x[0] >= SP["display_threshold"]] or hs[:1]
            row["scaffold_profile"] = "; ".join(f"{SP['scaffolds'][sid]['name']} {p:.2f} ({tier(p)})" for p, _, sid in show)
            row["top_scaffold"] = SP["scaffolds"][hs[0][2]]["name"] if hs else ""
            row["top_probability"] = round(hs[0][0], 3) if hs else ""
            row["top_tier"] = tier(hs[0][0]) if hs else ""
            # reading by scaffold reliability (new columns; the columns above keep their format)
            above = [(p, sid) for p, _, sid in hs if p >= SP["display_threshold"]]
            row["scaffold_profile_above_threshold"] = "yes" if above else "no"
            row["scaffold_profile_interpretation"] = interpret_scaffolds(
                above, {s: m["name"] for s, m in SP["scaffolds"].items()}, row["domain"])
        row["_hs"] = hs
        rows.append(row)
    prof_rows = []
    for r in rows:
        xs = {sid: round(p, 3) for p, _, sid in r.pop("_hs")}
        if SP:
            prof_rows.append({"sample": r["sample"], "usable": r["usable"],
                              **{sid: xs.get(sid, "") for sid, m in SP["scaffolds"].items() if role(m) in PRED}})
    if MAH is not None:   # new columns at the end; the columns above are unchanged
        dm = MAH["ref"]
        for i, r in enumerate(rows):
            for name, v, ref_, p95, p99 in (
                    ("mahalanobis", MAH["mahalanobis"][i], dm["ref_mahalanobis"], dm["mahalanobis_p95"], dm["mahalanobis_p99"]),
                    ("supergroup_sd", MAH["supergroup_sd"][i], dm["ref_supergroup_sd"], dm["supergroup_sd_p95"], dm["supergroup_sd_p99"])):
                r[f"{name}_score"] = round(float(v), 4)
                r[f"{name}_percentile"] = round(float((ref_ < v).mean()), 3)
                r[f"{name}_domain"] = "out_P99" if v > p99 else ("edge_P95" if v > p95 else "in")
    for row in rows:   # absorption-band level (new columns at the end; earlier columns keep their format and order)
        if all(f"spec_{b}" in row for b in BAND_KEYS):
            if row["domain"] == "out":
                row["band_present"], row["top_band"] = "outside domain: bands not read", ""
            else:
                xs_ = sorted(((row[f"spec_{b}"], b) for b in BAND_KEYS), key=lambda z: -z[0])
                row["band_present"] = ("; ".join(f"{SG_SHORT[b]} {v:.2f}" for v, b in xs_ if v >= BAND_THRESHOLD)
                                       or "no band reaches the threshold")
                row["top_band"] = SG_SHORT[xs_[0][1]]
        sp_ = row.pop("_spec", None)
        if SP and all(f"spec_{b}" in row for b in BAND_KEYS):   # probability that each band is present (tiers as scaffolds)
            ok_ = row["domain"] != "out" and sp_ is not None
            pb_ = {b: band_probability(sp_.get(b, 0.0), BC[b]) for b in BAND_KEYS} if ok_ else {}
            for b in BAND_KEYS:
                row[f"band_prob_{b}"] = round(pb_[b], 3) if ok_ else ""
            if ok_:
                x2_ = sorted(((v, b) for b, v in pb_.items()), key=lambda z: -z[0])
                row["band_probability"] = "; ".join(f"{SG_SHORT[b]} {v:.2f} ({tier(v)})" for v, b in
                                                    ([z for z in x2_ if z[0] >= BAND_DISPLAY] or x2_[:1]))
            else:
                row["band_probability"] = "outside domain: bands not read"
    write_csv(out / "chromoscaf_supergroups.csv", rows)
    if SP:
        write_csv(out / "chromoscaf_scaffold_profile.csv", prof_rows)
        if all("pi_bar" in m for m in SP["scaffolds"].values()):   # evidence from the spectrum, for reading only

            def lr(p, pb):
                p = min(max(float(p), EPS_LR), 1 - EPS_LR)
                return round((p / (1 - p)) / (pb / (1 - pb)), 3)
            write_csv(out / "chromoscaf_scaffold_likelihood_ratio.csv",
                      [{"sample": r["sample"], "usable": r["usable"],
                        **{sid: (lr(r[sid], SP["scaffolds"][sid]["pi_bar"]) if r[sid] != "" else "") for sid in SP["scaffolds"]
                           if sid in r}} for r in prof_rows])
        write_csv(out / "chromoscaf_scaffold_reliability.csv",
                  [{"scaffold_id": sid, "class": m["class"], "scaffold": m["name"], "model": m["model"],
                    "reliability": SCAFFOLD_RELIABILITY.get(sid, "B"),
                    "reliability_name": RELIABILITY_NAME[SCAFFOLD_RELIABILITY.get(sid, "B")], **ceiling_columns(sid),
                    "near_chance": NEAR_CHANCE.get(sid, "")}
                   for sid, m in SP["scaffolds"].items() if role(m) in PRED])
    write_csv(out / "chromoscaf_supergroup_definition.csv", [{"supergroup": s, "class": c} for s, v in SG.items() for c in v])
    write_csv(out / "chromoscaf_root_classes.csv", [{"sample": t, **{c: round(float(Pm[i, j]), 3) for j, c in enumerate(CLS)},
                                               **{f"sd_{c}": round(float(Ps[i, j]), 3) for j, c in enumerate(CLS)}}
                                              for i, t in enumerate(names)])
    write_matrix(out / "chromoscaf_similarity.csv", names, names, np.round(S, 4))
    nb = []
    for i, t in enumerate(names):
        for h, j in enumerate([j for j in np.argsort(-S[i]) if j != i][:a.neighbours], 1):
            nb.append({"sample": t, "rank": h, "neighbour": names[j], "similarity": round(float(S[i, j]), 3)})
    write_csv(out / "chromoscaf_neighbours.csv", nb)
    nb_pf = []
    if S_pf is not None:
        write_matrix(out / "chromoscaf_similarity_pigment_free.csv", names, names, np.round(S_pf, 4))
        for i, t in enumerate(names):
            for h, j in enumerate([j for j in np.argsort(-S_pf[i]) if j != i][:a.neighbours], 1):
                nb_pf.append({"sample": t, "rank": h, "neighbour": names[j], "similarity_pigment_free": round(float(S_pf[i, j]), 3),
                              "similarity_main": round(float(S[i, j]), 3)})
        write_csv(out / "chromoscaf_neighbours_pigment_free.csv", nb_pf)

    # ---------------- report ----------------
    def err(r):
        if "expected_error_upper" not in r:
            return "-"
        lo = r.get("measured_error_lower")
        return f"{lo:.2f}-{r['expected_error_upper']:.2f}" if lo not in ("", None) else f"<= {r['expected_error_upper']:.2f}"

    L = ["# ChromoScaf report", "",
         f"Model: `{mdir.name}` ({mf.get('name', '')} {mf.get('version', '')}). Trained on simulated mixtures; shares are fractions of the "
         f"absorption area 240-700 nm, not concentrations. Simulated test set (compounds unseen in training): {mf.get('summary', '')}"
         + (f". Measured standard mixtures (Paula et al. 2017; all three compounds are in the training library): error {lower:.3f} per "
            "super-group present" if lower is not None else "") + ".", "",
         "## Super-groups", "",
         "| Sample | " + " | ".join(sgs) + " | Error per super-group (measured-simulated) | sd mean | Usable | Domain (percentile) |",
         "|---|" + "---|" * (len(sgs) + 4)]
    for r in rows:
        L.append(f"| {r['sample']} | " + " | ".join(f"{r[c]:.2f} ± {r['sd_' + c]:.2f}" for c in sgs)
                 + f" | {err(r)} | {r['sd_mean']:.3f} | {r['usable']} | {r['domain']} ({r['domain_percentile'] * 100:.0f}) |")
    if "background" in sgs:
        sp_ = [c for c in sgs if c != "background"]
        L += ["", "Within the specific absorption (background removed, renormalised to 1; columns `spec_*`):", "",
              "| Sample | background | " + " | ".join(sp_) + " |", "|---|---|" + "---|" * len(sp_)]
        for r in rows:
            L.append(f"| {r['sample']} | {r['background']:.2f} | " + " | ".join(f"{r['spec_' + c]:.2f}" for c in sp_) + " |")
    nl_ = [c for c in sgs if f"nonleaf_{c}" in rows[0]]
    if nl_:
        L += ["", "Outside leaf pigments (background and leaf pigments removed, renormalised to 1; columns `nonleaf_*`). In leaf "
              "extracts this table compares the non-pigment part between extracts with different chlorophyll content; errors grow "
              "by 1/(1 - specific leaf-pigment share).", "",
              "| Sample | leaf_pigment (specific) | " + " | ".join(nl_) + " |", "|---|---|" + "---|" * len(nl_)]
        for r in rows:
            L.append(f"| {r['sample']} | {r['spec_leaf_pigment']:.2f} | " + " | ".join(f"{r['nonleaf_' + c]:.2f}" for c in nl_) + " |")
    L += ["", "Super-groups: " + "; ".join(f"`{c}` = {SG_DESCRIPTION.get(c, c)}" for c in sgs) + ".", "",
          "Error per super-group present (>= 0.1), as an interval: lower bound = error measured on real spectra of standard mixtures "
          "(compounds present in the library, so extracts with unseen compounds will err more); upper bound = error on the simulated "
          "test set with unseen compounds, by confidence level (" + ", ".join(f"{k} {v:.3f}" for k, v in cal["expected_error_by_level"]
                                                                             .items())
          + "), weighted by share. `sd mean` = between-model sd weighted by share; on measured spectra sd is higher than on simulated "
          "ones without a matching rise in error, so it is not used to reject samples.", "",
          "Usable: `yes` (inside the applicability domain), `caution` (edge, P95-P99), `no` (outside, > P99 distance to the nearest "
          "simulated spectrum: unusual chromophore, unusual background or saturation; do not use the shares of that sample)."
          + (" Columns `mahalanobis_*` and `supergroup_sd_*` give a second domain check computed in parallel (Mahalanobis distance of "
             "the penultimate CNN features to 6,000 simulated mixtures; mean between-model sd of the super-groups; `in`, `edge_P95`, "
             "`out_P99`); they change neither `usable` nor the scaffold profile." if MAH is not None else ""), ""]
    if rows and "band_present" in rows[0]:   # absorption-band level, the most reliable output on simulated mixtures
        L += ["## Absorption bands (read before the scaffold profile)", "",
              "Estimated share of the five absorption bands within the specific absorption (columns `spec_*`); a band is present "
              "when its share is >= 0.05, the same rule as the scaffold labels. It is an estimated share, not a calibrated "
              "probability. On simulated mixtures with compounds unseen by the model (three simulators close to measured "
              "extracts), the top-ranked band was present in 0.79-0.81 of mixtures (chance 0.32-0.34; linear unmixing by NNLS "
              "0.70-0.75), label ranking average precision 0.87-0.88, F1 of the >= 0.05 rule 0.67-0.71 (NNLS 0.64-0.69). The "
              "scaffold level is clearly weaker: the top-ranked scaffold was present in 0.49-0.52 of mixtures and F1 at the "
              "display threshold was 0.36-0.37. A statement about an extract should therefore start from the bands; scaffold "
              "names come second. The \"other\" band (alkaloids, quinones, betalains, phyllobilins) is weak (AUPRC 0.27-0.34). "
              "Columns `band_present` and `top_band` of `chromoscaf_supergroups.csv`.", ""]
        with_p = "band_probability" in rows[0]
        if with_p:
            L += ["Probability that each band is present (columns `band_prob_*`, `band_probability`): Platt scaling per band, fitted "
                  "on the simulator closest to measured extracts. On three other simulators the expected calibration error was "
                  "0.010-0.026; bands at very likely (>= 0.8) were present in 0.86-0.90 of mixtures, at likely (0.6-0.8) in 0.68-0.71. "
                  "The column lists bands with probability >= 0.30.", ""]
        L += ["| Sample | Bands present (share >= 0.05, decreasing) | Top band |" + (" Band probability (tier) |" if with_p else ""),
              "|---|---|---|" + ("---|" if with_p else "")]
        for r in rows:
            L.append(f"| {r['sample']} | {r['band_present']} | {r['top_band'] or '-'} |"
                     + (f" {r['band_probability']} |" if with_p else ""))
        L.append("")
    if SP:
        va = SP.get("validation", {})
        ta = va.get("cross_validated_tier_accuracy", {})
        pa = va.get("paula2017", {})
        ceil_lines = []
        if CEIL:   # recognition ceiling and most frequent confusions for the tier III scaffolds shown in the table below
            shown_ids = set()
            for r_ in prof_rows:
                vv = {sid: v for sid, v in r_.items() if sid in SP["scaffolds"] and v != ""}
                if vv:
                    shown_ids |= {sid for sid, v in vv.items() if v >= SP["display_threshold"]} | {max(vv, key=vv.get)}

            def nm(k):
                return SP["scaffolds"].get(k, {}).get("name", k)
            h3 = [f"{nm(sid)} (recall {CEIL[sid]['recall_ceiling']:.2f}; often confused with "
                  + ", ".join(f"{nm(k)} {p:.3f}" for k, p in CEIL[sid]["often_confused_with"]) + ")"
                  for sid in SP["scaffolds"] if sid in shown_ids and CEIL.get(sid, {}).get("tier") == "III"]
            ceil_lines = ["- **Recognition ceiling** (columns `recognition_tier`, `recall_ceiling`, `often_confused_with` of "
                          "`chromoscaf_scaffold_reliability.csv`): in simulated mixtures with compounds unseen in training (both "
                          "models: simulator with broad background and leaf-pigment bands close to measured extracts), at a "
                          "false-positive rate of 0.05 and with the scaffold as a major "
                          "component (>= 0.20 of the "
                          "specific absorption), only anthocyanin and betalain reach tier I (recall >= 0.80); a tier III scaffold "
                          "(recall < 0.50) should be read as a candidate even at high probability, and reported together with the "
                          "scaffolds it is most often confused with (share of nearest spectral neighbours belonging to that scaffold)."
                          + (" Tier III scaffolds in the table below: " + "; ".join(h3) + "." if h3 else "")]
        L += ["## Scaffold profile", "",
              "Each scaffold receives a probability of being present derived from the UV spectrum: the probability that the scaffold "
              "contributes >= 0.05 of the specific absorption given the scaffold share predicted by ChromoScaf, calibrated per scaffold (Platt scaling) on a simulated "
              "test set of compounds unseen during training (main-model scaffolds: a simulator with broad background and leaf-pigment "
              "bands close to measured extracts). Tiers: **very likely** (>= 0.8), **likely** (0.6-0.8), **candidate** (0.4-0.6), "
              "**weak candidate** (< 0.4)."
              + (" In cross-validation on simulated mixtures, statements in these four tiers were correct in "
                 + ", ".join(f"{ta[t]:.2f}" for t in ("very likely", "likely", "candidate", "weak candidate") if t in ta)
                 + f" of cases; the top-ranked scaffold was present in {va.get('top1_present_main', 0) * 100:.0f} % of mixtures."
                 if ta else "")
              + (f" On {pa['n']} measured standard mixtures (Paula et al. 2017) the top-ranked scaffold was a scaffold present in "
                 f"{pa['top1_present']}/{pa['n']}." if pa else "")
              + f" The table lists scaffolds with probability >= {SP['display_threshold']:.2f}; when no scaffold reaches it, the table "
              "still shows the top-ranked scaffold for reference and the interpretation column says \"no scaffold >= display "
              "threshold\". Probabilities for all scaffolds are in `chromoscaf_scaffold_profile.csv`"
              + ("; `chromoscaf_scaffold_likelihood_ratio.csv` gives odds(p)/odds(pi_bar), the evidence contributed by the spectrum "
                 "relative to the scaffold prevalence of the simulated mixtures (for reading only)" if all(
                     "pi_bar" in m for m in SP["scaffolds"].values()) else "") + ". Samples outside the domain have no "
              "profile.", "",
              "**How to read** (by tier and by the reliability level of the scaffold, `chromoscaf_scaffold_reliability.csv`; source: a test "
              "on measured spectra of 31 reference compounds, most of them new to the model; README section 3):",
              "- Scaffolds of reliability **A, recognised**: likely or higher (>= 0.6) can be reported as a result of the UV spectrum; "
              "lower tiers are hypotheses.",
              "- Scaffolds of reliability **B, needs verification**: only very likely (>= 0.8) can be reported; the rest are "
              "hypotheses to verify by NMR, HPLC-DAD or LC-MS.",
              "- Scaffolds of reliability **C, band level only**: on measured spectra the scaffold could not be told apart. Do not name "
              "the scaffold; report only the absorption band (usually the 270-290 nm band).",
              "- A scaffold that is not identified is NOT shown to be absent (recall is low).",
              "- Three scaffolds are **close to chance on simulated mixtures**: "
              + "; ".join(f"{SP['scaffolds'].get(k, {}).get('name', k)} ({v})" for k, v in NEAR_CHANCE.items())
              + ". Their probabilities carry almost no information, even when high; the interpretation column adds \"(near "
              "chance on simulated data)\" and `chromoscaf_scaffold_reliability.csv` has a column `near_chance`.", *ceil_lines, "",
              "| Sample | Scaffold profile (probability, tier) | Interpretation by scaffold reliability | Dominant absorption |",
              "|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['sample']} | {r['scaffold_profile'] or '-'} | {r.get('scaffold_profile_interpretation') or '-'} | "
                     f"{r['dominant_absorption'] or '-'} |")
        by_level = {t: [m["name"] for sid, m in SP["scaffolds"].items() if role(m) in PRED and SCAFFOLD_RELIABILITY.get(sid, "B") == t]
                    for t in ("A", "B", "C")}
        L += ["", "Dominant absorption: largest super-group in the specific absorption outside leaf pigments; \"(not dominant)\" when "
              "< 0.40. Limitations: probabilities carry the scaffold prevalence of the simulated mixtures (3-20 % per scaffold) and are "
              "statements of the model about the UV spectrum, not concentrations.", "",
              "Reliability level of the scaffolds:"]
        L += [f"- **{t}, {RELIABILITY_NAME[t]}**: {', '.join(by_level[t]) or '-'}." for t in ("A", "B", "C")]
        L += ["", "Two confusions seen on measured spectra:",
              "- absorption of alkaloids (reserpine, vinca alkaloids, ephedrine, morphine) is read as simple phenol/galloyl/flavan-3-ol "
              "at 270-290 nm. In extracts that contain alkaloids, a 270-290 nm polyphenol scaffold may be an alkaloid;",
              "- the band near 480 nm of anthracyclines (quinones) is read as a leaf pigment (carotenoid). A carotenoid suggested in a "
              "non-leaf extract needs checking.", "",
              "Scaffolds considered: "
              + "; ".join(f"{m['class']} - {m['name']} ({m['model']})" for m in SP["scaffolds"].values() if role(m) in PRED) + ".", ""]
    if LP:
        L += ["## Leaf pigments", "",
              "Leaf pigments detected by the auxiliary model (share of the specific absorption). In leaf extracts they are expected and "
              f"are not a finding; anomalies are reported when chlorophyll is suggested but the 665 nm band is absent (relative dA665 < "
              f"{QY_THRESHOLD}) or when pigments appear in a non-leaf extract (needs --sample-table).", "",
              "| Sample | Leaf pigments | dA665 (relative) | Anomaly |", "|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['sample']} | {r['leaf_pigment_detected'] or '-'} | "
                     f"{r['dA665'] if r['dA665'] != '' else '-'} ({r['dA665_rel'] if r['dA665_rel'] != '' else '-'}) | "
                     f"{r['leaf_pigment_anomaly'] or '-'} |")
        L.append("")
    L += ["## Nearest neighbours (main embedding)", ""]
    for t in names:
        L.append(f"- {t}: " + ", ".join(f"{r['neighbour']} ({r['similarity']:.2f})" for r in nb if r["sample"] == t))
    if S_pf is not None:
        sim = mf_pf.get("similarity_to_pigment_free_spectrum", {})
        base = mf_pf.get("main_embedding_at_fraction_0.3", {})

        def rng(f, d=sim):
            v = [x[f] for x in d.values() if f in x] if d is sim else list(d.values())
            return f"{min(v):.2f}-{max(v):.2f}" if v else "?"
        c_pf, c_main = mf_pf.get("partial_correlation_real_extracts"), mf_pf.get("partial_correlation_real_extracts_main")
        L += ["", f"## Pigment-free similarity (`{pfd.name}`)", "",
              "A second embedding trained to ignore leaf pigments (chlorophyll, pheophytin, carotenoid): two extracts that differ only in "
              "the amount or type of leaf pigment come out similar. Use it to compare leaf extracts with different chlorophyll content; "
              "matrix in `chromoscaf_similarity_pigment_free.csv`. The main embedding above remains the default similarity. On a semi-real test "
              "(25 measured spectra from Paula et al. 2017 plus measured leaf-pigment spectra not used in training), similarity between a "
              f"spectrum with and without pigment is {rng('0.2')} at a pigment fraction of 0.2 and {rng('0.3')} at 0.3"
              + (f" (main embedding at 0.3: {rng('0.3', base)})" if base else "")
              + ("; criterion met" if mf_pf.get("criterion_met") else "; criterion not met") + " (>= 0.90 at pigment fraction <= 0.3). "
              + (f"Invariance is not complete: on 21 real extracts the partial correlation between similarity and pigment difference is "
                 f"{c_pf:+.3f} (main embedding {c_main:+.3f}; 0 = fully invariant). " if c_pf is not None and c_main is not None else "")
              + "† = nearest neighbour differs from the main embedding.", ""]
        for t in names:
            new = [r for r in nb_pf if r["sample"] == t]
            old = [r for r in nb if r["sample"] == t]
            diff = bool(new and old and new[0]["neighbour"] != old[0]["neighbour"])
            L.append(f"- {t}{' †' if diff else ''}: " + ", ".join(f"{r['neighbour']} ({r['similarity_pigment_free']:.2f})" for r in new)
                     + (f" - main embedding: {old[0]['neighbour']} ({old[0]['similarity']:.2f})" if diff else ""))
    wl = [(t, w) for t, w in warns.items() if w]
    if wl:
        L += ["", "## Spectrum warnings", ""] + [f"- {t}: {w}" for t, w in wl]
    L += ["", "## Limitations", "",
          "- Raw root-class shares (`chromoscaf_root_classes.csv`) are for reference only; use the super-groups and the scaffold profile.",
          "- Compounds without absorption above 240 nm (sugars, fatty acids, most terpenoids and saponins) are not seen; compounds with "
          "large molar absorptivity dominate.",
          "- The similarity matrix (`chromoscaf_similarity.csv`) reflects the shape of the UV spectrum, not compositional similarity."]
    (out / "chromoscaf_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    if not a.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(names)
        fig, ax = plt.subplots(figsize=(7.5, max(2.5, 0.28 * n + 1.2)))
        left = np.zeros(n)
        for j, c in enumerate(sgs):
            ax.barh(range(n), Gm[:, j], left=left, color=COLORS.get(c, "#999999"), label=c, edgecolor="white", linewidth=0.4)
            left += Gm[:, j]
        ax.set_yticks(range(n))
        ax.set_yticklabels([f"{t}{' *' if r['domain'] != 'in' else ''}" for t, r in zip(names, rows)], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of absorption area 240-700 nm (ChromoScaf, 25-CNN ensemble)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.6 / max(n, 4)), frameon=False)
        fig.tight_layout()
        fig.savefig(out / "chromoscaf_supergroups.png", dpi=200)
        plt.close(fig)
    print(f"ChromoScaf: {len(names)} samples -> {out} (chromoscaf_report.md, chromoscaf_supergroups.csv"
          + (", chromoscaf_scaffold_profile.csv" if SP else "") + ", chromoscaf_similarity.csv"
          + (", chromoscaf_similarity_pigment_free.csv" if S_pf is not None else "") + ")")


if __name__ == "__main__":
    main()
