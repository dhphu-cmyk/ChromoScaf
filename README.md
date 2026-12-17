# ChromoScaf: deep-learning inference of natural-product scaffolds from UV–Vis spectra of crude plant extracts

ChromoScaf (Chromophore + Scaffold) reads the UV-Vis spectrum (240–700 nm) of a plant extract and reports which natural-product
chromophore families and scaffolds contribute to it. It is an ensemble of 1D convolutional neural networks trained on simulated
mixtures of reference spectra. Outputs are shares of absorption area and calibrated probabilities, not concentrations.

Software version 1.0.2 (outputs identical to 1.0.0; 1.0.1 corrected numbers in this README and in the report text; 1.0.2 documents every option and records the options of a run); model weights
version 1.0.0. This is the code of the article "ChromoScaf: deep-learning inference of natural-product scaffolds from UV–Vis
spectra of crude plant extracts" (section 7). The trained
weights, the calibration files and the data behind the article are in the Zenodo data record (section 5).

## 1. What it reports

For every spectrum:

1. **Band super-groups**: the share of the absorption area (240–700 nm) contributed by compounds absorbing at 270–290 nm,
   310–340 nm and 350–390 nm, anthocyanins, other chromophores (alkaloids, quinones, ...), leaf pigments and non-specific background,
   with an error interval, a confidence level and an applicability-domain flag for spectra far from anything the model has seen
   (nearest-neighbour distance; a Mahalanobis distance in the CNN feature space is reported alongside).
2. **Scaffold profile**: the probability that each of 26 common natural-product scaffolds contributes at least 5 % of the specific
   absorption (Platt scaling per scaffold), in four tiers: very likely (≥ 0.8), likely (0.6–0.8), candidate (0.4–0.6), weak
   candidate (< 0.4). Each scaffold also has a reliability level from tests on measured spectra (A recognised, B needs verification,
   C band level only) and a recognition ceiling (recall on simulated mixtures with unseen compounds, with the scaffolds it is most
   often confused with); the profile is interpreted accordingly as reportable scaffolds, hypotheses to verify,
   or statements about an absorption band only (section 6, "Reading the scaffold profile").
3. **Similarity between samples** from a learned spectral embedding, plus a second similarity that ignores leaf pigments, for
   comparing leaf extracts with different chlorophyll content.
4. **Leaf pigments** (chlorophyll, carotenoid) with a check of the 665 nm band.

## 2. How it was built

- Ensemble of 25 1D CNNs (5 compound-wise folds × 5 models) trained on simulated mixtures of reference spectra of about 1,250
  natural compounds, with instrument effects (slit width, wavelength shift, lamp-change step), non-specific background and leaf
  pigments added (the training simulator).
- Main model (`models/main`, 18 scaffolds); the auxiliary model (`models/auxiliary`, 8 scaffolds) adds alkaloid (aporphine, indole,
  quinoline, purine, benzylisoquinoline), quinone, betalain and phyllobilin classes and separates chlorophyll from carotenoid.
- Testing and calibration used three realistic simulators (realistic simulators 1–3), built after a comparison with measured crude
  extracts: broad non-specific absorption at 300–400 nm and white noise as in measured extracts. Realistic simulators 2 and 3 also
  shape the leaf-pigment bands after measured standards and, in mixtures with instrument effects, add an instrument notch near
  634 nm; realistic simulator 1 keeps the literature band parameters and has no notch. The three also differ in the class priors. The networks were not retrained on them.
- Scaffold probabilities: Platt scaling per scaffold, p = sigmoid(a · logit(s) + b), of the predicted scaffold share s on
  out-of-fold predictions for compounds unseen in training. The initial calibration was fitted on the training simulator. The
  released recalibration refits the 18 main-model scaffolds on realistic simulator 2; the CNN weights are unchanged. The initial
  calibration of the 8 auxiliary-model scaffolds was checked on the realistic simulators and kept; their recognition ceiling is also
  estimated on realistic simulator 2.
- Band probabilities: Platt scaling per absorption band, fitted on realistic simulator 2 (`models/main/band_calibration.json`).
- Applicability domain: distance to the nearest of 20,000 simulated spectra (flag used for `usable`); in parallel, the Mahalanobis
  distance of the 512-dimensional penultimate features of the 25 CNNs to 6,000 simulated mixtures (Ledoit-Wolf covariance) and the
  between-model standard deviation.
- Reference spectra: published measured spectra (PhotochemCAD, NIST Chemistry WebBook, IS-DB, Mabry et al. 1970, Sangster 1965 and
  journal articles) and λmax values compiled from monographs (Mabry 1970, Scott 1964, Harborne 1958) and published articles; leaf
  pigments from the band parameters of Lichtenthaler (1987) and Porra (1989). Only natural compounds measured in polar solvents.
  An index of the library (identity, class and source of every record, without the spectra) is part of the Zenodo data record.

## 3. Validation

| Test | Result |
|---|---|
| Training simulator, compounds unseen in training: mean absolute error of super-group shares (incl. background) | 0.058 (linear unmixing, NNLS: 0.096) |
| Same, specific absorption; with instrument effects (each effect with probability 0.5, the deposited test set); with a 1 % lamp-change step, 5 nm slit and +1 nm shift on every spectrum | 0.073; 0.073; 0.076 |
| Scaffold profile calibration, 5-fold cross-validation (folds by compound): recalibration vs initial calibration for the 18 main-model scaffolds on realistic simulator 2 | log-loss 0.2810 vs 0.2828; Brier score 0.0794 vs 0.0808; expected calibration error 0.0028 vs 0.0177 (on the training simulator: log-loss 0.2636 vs 0.2585, Brier score 0.0754 vs 0.0739) |
| Platt scaling (initial calibration) vs isotonic regression, training simulator, 26 scaffolds pooled | log-loss 0.1975 vs 0.2006; Brier score 0.0548 vs 0.0551; expected calibration error 0.0025 vs 0.0055 |
| Scaffold profile, cross-validation on realistic simulator 2 (main model, recalibration): observed accuracy for very likely / likely / candidate / weak candidate | 0.94 / 0.66 / 0.46 / 0.09 (initial calibration on the training simulator: 0.91 / 0.62 / 0.46 / 0.08) |
| Scaffold profile: top-ranked scaffold actually present | 49 % of mixtures on realistic simulator 2 (main model scaffolds; 58 % on the training simulator), 63 % (auxiliary) |
| Robustness to the simulator: main model on realistic simulators 1–3, compounds unseen in training | mean AUC over the 18 main scaffolds 0.74–0.75 (training simulator 0.80); top-ranked scaffold present 46–50 % (58–59 %); tier "likely" correct in 0.64–0.71 of cases with the recalibration (0.49–0.57 with the initial calibration) |
| Auxiliary model (8 alkaloid, quinone, betalain, phyllobilin scaffolds) on realistic simulators 1–3, compounds unseen in training | mean AUC 0.81–0.84 (training simulator 0.85–0.86); top-ranked of the 8 present 56–61 % (63–64 %); initial calibration kept: tier "very likely" correct in 0.96–0.98, "likely" in 0.81–0.87 of cases |
| Recognition ceiling: simulated mixtures of unseen compounds (all scaffolds: realistic simulator 2), false-positive rate 0.05, scaffold ≥ 0.20 of the specific absorption | recall ≥ 0.80 (tier I) only for anthocyanin and betalain; 0.50–0.80 (tier II) for 3 scaffolds; < 0.50 (tier III) for 21 |
| Applicability domain, internal out-of-distribution tests (AUROC) | Mahalanobis distance and between-model sd 0.62–0.75; nearest-neighbour distance 0.46–0.48 |
| Measured spectra: 25 mixtures of gallic acid, ferulic acid and quercetin (Paula et al. 2017, *J. Apic. Res.* 56:569–580, doi:10.1080/00218839.2017.1370904; digitised) | mean absolute error of the six band and leaf-pigment shares 0.0269 (actual concentrations); top-ranked band and scaffold present in 25/25 |
| Measured spectra of flavan-3-ol standards and a grape-seed extract (9 spectra: 8 of five standards, catechin, epicatechin, procyanidins B2, B3 and C1, and 1 of a grape-seed extract; Halberg, Heide & Rinnan 2026, *Food Res. Int.*, doi:10.1016/j.foodres.2026.119152; data CC BY 4.0) | flavan-3-ol ranked first only for the grape-seed extract (1/9 spectra; 0/8 standard spectra) and among the top three in 6/9; simple phenol (same single band near 280 nm) ranked first in the others; these spectra have low absorbance (maximum 0.04–0.18) |
| Pigment-free similarity (measured spectra plus measured leaf pigments at 0.3 of the absorption area) | similarity to the pigment-free spectrum 0.93–0.96 |
| Measured spectra of 31 reference compounds, most of them new to the model (29 without a measured spectrum in the training library, 21 absent from it altogether; pharmacopoeia reference spectra and spectra digitised from published figures; 12 scaffolds plus 3 compounds without a listed scaffold), each mixed into simulated extracts | flavan-3-ols partly recognised (top-ranked in 0.42 of mixtures); stilbenes and berberine ranked but with low probabilities; lignans, ellagic acid, hydroxybenzoic and salicylic acids, simple phenols, terpenoid enones and indole alkaloids not recognised; the 270–290 nm band share is placed correctly (error ≤ 0.05) but the scaffolds inside that band are not separated → reliability levels (section 6) |

The three compounds of the Paula set and the flavan-3-ol standards are in the training library, so the measured-spectrum results are
optimistic. The model has not been tested on crude extracts of known composition.

## 4. Limitations

- Shares are fractions of absorption area, not concentrations; compounds with a large molar absorptivity (flavonols, chalcones)
  dominate weak absorbers.
- Compounds without absorption above 240 nm (sugars, fatty acids, most terpenoids and saponins) are not seen.
- Scaffolds that absorb only in the 270–290 nm band (gallic acid/galloyl, salicylic acid, simple phenols, lignans, iridoids, terpenoid
  enones) could not be told apart on measured spectra; they have reliability level C and only the band should be reported.
  Flavan-3-ols are only partly recognised (level B).
- Two confusions were seen on measured spectra: alkaloid absorption (reserpine, vinca alkaloids, ephedrine, morphine) is read as a
  270–290 nm polyphenol, and the band near 480 nm of anthracyclines (quinones) is read as a leaf pigment (carotenoid).
- Recall is low: a scaffold that is not identified is not shown to be absent. Even on simulated mixtures most scaffolds stay below a
  recall of 0.80 (recognition ceiling); a tier III scaffold is a candidate even at high probability.
- Scaffold probabilities are calibrated on simulated mixtures and carry the scaffold prevalence of that set (2–20 % per scaffold);
  the likelihood ratio (`chromoscaf_scaffold_likelihood_ratio.csv`) states the evidence of the spectrum without that prevalence.
- A chromophore outside the 26 scaffolds that absorbs in the same band as a learned scaffold is not flagged by the
  applicability-domain check, and its absorption is assigned to a neighbouring scaffold with high probability. In a test where one
  scaffold was hidden during training (6 scaffolds × 5 models), the Mahalanobis domain score separated mixtures containing the hidden
  scaffold from mixtures without it with a median AUROC of 0.61; only a chromophore with its own band (anthocyanins near 520 nm,
  AUROC 0.99) was flagged. When flavonols, chalcones/aurones, hydroxycinnamic acids or stilbenes were hidden, 18–31 % of mixtures
  received a wrong scaffold at likely or higher (read as flavone or chalcone, flavonol, flavone and coumarin, respectively). Being
  inside the domain therefore does not guarantee that the named scaffolds are right: scaffold names in the 310–340 and 350–390 nm
  bands are hypotheses to confirm by HPLC-DAD, LC-MS or NMR, and statements about an extract should start from the bands.
- Spectra that end before 700 nm give unreliable anthocyanin and leaf-pigment outputs. All training mixtures covered 240–700 nm; a
  missing red end is replaced by an exponential decay from the last measured point. When the 24 crude-extract spectra of the
  article (measured to 700 nm; `ChromoScaf_crude_extracts_E01-E24.csv` in the Zenodo data record) were cut at 600 nm, the mean
  anthocyanin probability rose from 0.007 to 0.30 and 5 of 24 extracts reached 0.6 or more (none with the full range); with a
  constant baseline offset of 2.5 % of A_max added to the cut spectra, 18 of 24 did. The same kind of offset (−5 % to +10 % of
  A_max) added to the full-range spectra gave no anthocyanin probability of 0.6 or more (highest 0.30). Cutting at 600 nm also
  removes the chlorophyll band near 665 nm: leaf pigments were detected in 7 of 24 cut spectra instead of 20 of 24, and the mean
  leaf-pigment share fell from 0.16 to 0.07. Do not report anthocyanins or leaf pigments from a spectrum that ends before 700 nm.
- Spectra flagged outside the applicability domain get no shares and no scaffold profile.

## 5. Installation

Python ≥ 3.10.

```
pip install -r requirements.txt
python download_weights.py
python self_test.py
```

The weights and calibration files (about 820 MB unpacked, 760 MB as an archive) are not stored in this repository. They are in the
archive `ChromoScaf_weights_v1.0.0.zip` of the Zenodo data record of the article, which also holds the simulated test sets, the
results behind the figures and tables, the measured test spectra, the spectra of the crude extracts and an index of the reference
library.
`download_weights.py` downloads that archive, checks its MD5 sum and the MD5 sums of the unpacked files (`weights_md5.json`) and
unpacks it into `models/` (`main/`, `auxiliary/`, `pigment_free_embedding/`).

The weights, calibration files, test sets and the index of the reference library are archived in the Zenodo data record
https://doi.org/10.5281/zenodo.25017398 (CC BY 4.0). Later versions of the record, listed on its page, correct descriptions in its
README; the weight archive, the test sets and the spectra are identical in every version. The constant `ZENODO_RECORD` at the top of
`download_weights.py` holds its record number. To work offline, download the archive by hand and run `python download_weights.py --from-dir FOLDER` (FOLDER holds
the archive), or pass the URL of the folder holding the archive with `--url`. Unpacking the archive by hand into the repository
folder gives the same layout.

`self_test.py` runs the example and compares the result with the expected output. CPU is sufficient: 25 models on a few dozen
spectra take about a minute.

## 6. Usage

```
python -m chromoscaf --out results examples/synthetic_spectra.csv
```

(`python -m chromoscaf.predict` is equivalent.)

**Input formats** (recognised automatically, several files and samples per run):

| Format | Notes |
|---|---|
| Delimited text (.csv, .txt, .tsv, .asc, .dat, .prn) | two columns (nm, absorbance), or a wide table with the first column in nm and one column per sample (first row = sample names); comma, semicolon, tab or space delimiters; decimal commas with semicolon or tab delimiters; metadata lines before or after the data are skipped |
| Agilent Cary / WinUV CSV | pairs of Wavelength/Abs columns, sample names in the row above |
| PerkinElmer ASCII (.sp) | data after `#DATA` |
| JCAMP-DX (.jdx, .dx) | AFFN or compressed (SQZ/DIF/DUP) XYDATA, XYPOINTS, multiple blocks; transmittance and wavenumber axes converted |
| SPC (.spc) | Shimadzu UVProbe files and Thermo/Galactic SPC (new format, single or multi-file) |
| Excel (.xlsx) | first worksheet, same layouts as delimited text |

Measure spectra from 240 to 700 nm in methanol or ethanol, 1 cm cell, with A_max ≤ 2 (dilute otherwise), against a blank of the same
solvent so that the baseline at the red end is close to zero. The program also reads spectra that end anywhere after 450 nm and
replaces the missing red end by an exponential decay (it prints a warning only below 600 nm), but the anthocyanin and leaf-pigment
outputs of spectra that end before 700 nm are not reliable (section 4); for such spectra, read only the bands below 400 nm and their
scaffolds. Text files whose header mentions transmittance (%T) are converted to absorbance.

**Options** (`python -m chromoscaf --help` gives the same list):

| Option | Meaning |
|---|---|
| `FILE ...` | one or more spectrum files (formats above); a file may hold several samples |
| `--out DIR` | output folder (required; created if missing) |
| `--sample-table samples.csv` | columns `sample`, `plant_part`; leaf pigments in a non-leaf extract are flagged |
| `--solvent` | solvent of the spectra (default `methanol`); only checked: a warning is printed if it is not methanol or ethanol, the predictions do not change |
| `--rename OLD=NEW ...` | rename samples; put the spectrum files before this option |
| `--neighbours N` | number of nearest samples listed per sample in the neighbour tables (default 3) |
| `--no-figure` | do not draw `chromoscaf_supergroups.png` |
| `--no-aux` | skip the auxiliary model (alkaloid, quinone, betalain and phyllobilin scaffolds; leaf pigments) |
| `--no-pigment-free` | skip the pigment-free similarity |
| `--model DIR` | main model folder (default `models/main`) |
| `--aux-model DIR` | auxiliary model folder (default `models/auxiliary`) |
| `--pigment-free-model DIR` | pigment-free embedding folder (default `models/pigment_free_embedding`) |

The model folders can also be set with the environment variables `CHROMOSCAF_MODEL`, `CHROMOSCAF_AUX_MODEL` and
`CHROMOSCAF_PIGMENT_FREE_MODEL`. The options of a run are printed when it starts and written to `chromoscaf_run_options.json`.

**Outputs** (in `--out`):

| File | Content |
|---|---|
| `chromoscaf_report.md` | readable report |
| `chromoscaf_supergroups.csv` | super-group shares, errors, confidence, domain, leaf pigments, scaffold-profile summary (`scaffold_profile`, `top_scaffold`, `top_probability`, `top_tier`), dominant absorption, the absorption bands present (`band_present`, `top_band`) and their probabilities (`band_prob_*`, `band_probability`), the reading by scaffold reliability (`scaffold_profile_above_threshold`: `yes`/`no`; `scaffold_profile_interpretation`), and the parallel domain check (`mahalanobis_score`, `mahalanobis_percentile`, `mahalanobis_domain`, `supergroup_sd_score`, `supergroup_sd_percentile`, `supergroup_sd_domain`; `in`, `edge_P95`, `out_P99`) |
| `chromoscaf_scaffold_profile.csv` | probability of every scaffold |
| `chromoscaf_scaffold_likelihood_ratio.csv` | likelihood ratio odds(p)/odds(π̄) of every scaffold, π̄ = mean calibrated probability on the simulated mixtures (for reading only) |
| `chromoscaf_scaffold_reliability.csv` | reliability level (A/B/C) of every scaffold, recognition tier (I/II/III), recall ceiling, the scaffolds it is most often confused with, and a note for scaffolds close to chance (`near_chance`) |
| `chromoscaf_similarity.csv`, `chromoscaf_neighbours.csv` | similarity matrix and nearest neighbours |
| `chromoscaf_similarity_pigment_free.csv`, `chromoscaf_neighbours_pigment_free.csv` | the same, ignoring leaf pigments |
| `chromoscaf_root_classes.csv`, `chromoscaf_root_classes_aux.csv` | raw class shares (reference only) |
| `chromoscaf_supergroup_definition.csv` | classes of each super-group |
| `chromoscaf_supergroups.png` | stacked bar chart of the super-groups |
| `chromoscaf_run_options.json` | the options of the run (file names only, no folder paths) |

**Reading the scaffold profile.** The probabilities are not changed by this step; it only states what the UV spectrum supports.
Each scaffold has a reliability level, set from measured spectra of reference compounds (section 3) and from the recall at precision
0.80 on the simulated test set:

| Level | Scaffolds | What can be reported |
|---|---|---|
| A, recognised | flavonol, chalcone/aurone, anthocyanin, betalain, phyllobilin | probability ≥ 0.6 (likely, very likely) as a result of the UV spectrum; lower tiers are hypotheses |
| B, needs verification | flavone, flavanone/dihydroflavonol, isoflavone, flavan-3-ol, hydroxycinnamic acids, coumarin, stilbene, aporphine, quinone | only probability ≥ 0.8 (very likely); the rest are hypotheses to verify by NMR, HPLC-DAD or LC-MS |
| C, band level only | lignan, ellagic acid, hydroxybenzoic acids/galloyl, salicylic acid, simple phenol, phenolic carbonyl, iridoid, terpenoid enone, indole alkaloid, quinoline, purine, benzylisoquinoline | do not name the scaffold; report only the absorption band (usually 270–290 nm) |

The column `scaffold_profile_interpretation` groups the scaffolds at or above the display threshold (0.30) into `reportable`,
`hypothesis to verify` and `band level only`, for example `reportable: chalcone / aurone 0.65; hypothesis to verify: flavone 0.39`.
When no scaffold reaches the threshold it reads `no scaffold >= display threshold (top-ranked scaffold for reference only)`; samples
outside the applicability domain read `outside domain: scaffolds not read`. The levels are listed in
`chromoscaf_scaffold_reliability.csv` and in the report.

**Absorption bands first.** On simulated mixtures with compounds unseen by the model (realistic simulators 1–3), the band level is
clearly more reliable than the scaffold level: the top-ranked band was present in 0.79–0.81 of mixtures (chance 0.32–0.34; linear
unmixing by non-negative least squares 0.70–0.75), label ranking average precision 0.87–0.88, F1 of the share ≥ 0.05 rule
0.67–0.71; the top-ranked scaffold was present in 0.49–0.52 of mixtures and F1 at the display threshold was 0.36–0.37. The columns
`band_present` (bands whose share of the specific absorption is ≥ 0.05, in decreasing order) and `top_band` of
`chromoscaf_supergroups.csv`, and the report section "Absorption bands", give this level. Band shares are estimated shares, not
calibrated probabilities. The "other" band (alkaloids, quinones, betalains, phyllobilins) is weak. Each band also has a calibrated
probability of being present (`band_prob_*`, `band_probability`, tiers as for scaffolds), fitted on realistic simulator 2: on
realistic simulators 1 and 3 and on an independent draw of realistic simulator 2, the expected calibration error was 0.010–0.026,
and bands at very likely (≥ 0.8) were present in 0.86–0.90 of mixtures, at likely (0.6–0.8) in 0.68–0.71.

**Scaffolds close to chance.** Three scaffolds are not distinguished from chance on simulated mixtures: terpenoid enone (AUPRC
only 1.2–1.3 times the prevalence; F1 at p ≥ 0.30 close to 0), salicylic acid (F1 = 0) and benzylisoquinoline (AUPRC 1.5–2.0
times the prevalence; F1 = 0). Their probabilities carry almost no information even when high; the interpretation column adds
"(near chance on simulated data)" and `chromoscaf_scaffold_reliability.csv` has a column `near_chance`.

**Recognition ceiling.** `chromoscaf_scaffold_reliability.csv` also gives, for every scaffold, the recall reached on simulated mixtures
of unseen compounds (realistic simulator 2, for all scaffolds; false-positive rate 0.05, scaffold ≥ 0.20 of the specific
absorption): tier I ≥ 0.80, II 0.50–0.80, III < 0.50, and up to two scaffolds whose compounds are most often the nearest spectral
neighbours. A tier III scaffold should be read as a candidate even at high probability and reported together with these confusions;
the report lists them for the tier III scaffolds it shows.

`examples/synthetic_spectra.csv` holds four synthetic spectra built from Gaussian bands (not measurements) with their expected output;
`examples/formats/` holds one synthetic spectrum in every supported input format (`python tests/make_format_examples.py` rebuilds and
checks them).

## 7. License and citation

- Source code: MIT License (`LICENSE`).
- Model weights and calibration files (Zenodo data record, `ChromoScaf_weights_v1.0.0.zip`): Creative Commons Attribution 4.0
  International, CC BY 4.0 (`LICENSE-WEIGHTS.md`).

If you use ChromoScaf, please cite the accompanying article (citation to be added on publication) and this software (see
`CITATION.cff`):

T. H. Tran, K. X. Nguyen, Q.-H. Le-Ngoc, N. D. D. Nguyen, N. T. Nguyen and P. H. Dang, ChromoScaf: deep-learning inference of
natural-product scaffolds from UV–Vis spectra of crude plant extracts, software version 1.0.0 (the version used in the article),
2026, https://doi.org/10.5281/zenodo.25025742. Later versions are listed on the same record page.

## Contact

Phu Hoang Dang, Faculty of Chemistry, University of Science, Vietnam National University Ho Chi Minh City
(dhphu@hcmus.edu.vn).
