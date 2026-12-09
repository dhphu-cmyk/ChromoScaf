# ChromoScaf report

Model: `main` (ChromoScaf main model 1.0.0). Trained on simulated mixtures; shares are fractions of the absorption area 240-700 nm, not concentrations. Simulated test set (compounds unseen in training): training simulator, super-group MAE incl. background 0.058 (NNLS 0.096), median AUC 0.90; specific part 0.073, with instrument effects 0.076. Measured standard mixtures (Paula et al. 2017; all three compounds are in the training library): error 0.064 per super-group present.

## Super-groups

| Sample | band_270_290 | band_310_340 | band_350_390 | anthocyanin | other | leaf_pigment | background | Error per super-group (measured-simulated) | sd mean | Usable | Domain (percentile) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EX1_flavonol_like | 0.21 ± 0.09 | 0.03 ± 0.02 | 0.74 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.06-0.21 | 0.089 | yes | in (77) |
| EX2_caffeoyl_like | 0.04 ± 0.04 | 0.94 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.06-0.08 | 0.037 | yes | in (56) |
| EX3_flavanone_like | 0.92 ± 0.04 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.06-0.08 | 0.036 | yes | in (36) |
| EX4_mixture_with_leaf_pigment | 0.20 ± 0.09 | 0.19 ± 0.09 | 0.29 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.31 ± 0.06 | 0.00 ± 0.00 | 0.06-0.16 | 0.077 | yes | in (88) |

Within the specific absorption (background removed, renormalised to 1; columns `spec_*`):

| Sample | background | band_270_290 | band_310_340 | band_350_390 | anthocyanin | other | leaf_pigment |
|---|---|---|---|---|---|---|---|
| EX1_flavonol_like | 0.01 | 0.22 | 0.03 | 0.75 | 0.00 | 0.00 | 0.00 |
| EX2_caffeoyl_like | 0.01 | 0.04 | 0.95 | 0.00 | 0.00 | 0.00 | 0.00 |
| EX3_flavanone_like | 0.05 | 0.97 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| EX4_mixture_with_leaf_pigment | 0.00 | 0.20 | 0.19 | 0.29 | 0.00 | 0.00 | 0.31 |

Outside leaf pigments (background and leaf pigments removed, renormalised to 1; columns `nonleaf_*`). In leaf extracts this table compares the non-pigment part between extracts with different chlorophyll content; errors grow by 1/(1 - specific leaf-pigment share).

| Sample | leaf_pigment (specific) | band_270_290 | band_310_340 | band_350_390 | anthocyanin | other |
|---|---|---|---|---|---|---|
| EX1_flavonol_like | 0.00 | 0.22 | 0.03 | 0.75 | 0.00 | 0.00 |
| EX2_caffeoyl_like | 0.00 | 0.04 | 0.95 | 0.00 | 0.00 | 0.00 |
| EX3_flavanone_like | 0.00 | 0.97 | 0.03 | 0.00 | 0.00 | 0.00 |
| EX4_mixture_with_leaf_pigment | 0.31 | 0.29 | 0.28 | 0.42 | 0.00 | 0.00 |

Super-groups: `band_270_290` = 270-290 nm band (simple phenols, flavanones, isoflavones, flavan-3-ols, lignans, iridoids...); `band_310_340` = 310-340 nm band (hydroxycinnamic acids, flavones, coumarins, stilbenes); `band_350_390` = 350-390 nm band (flavonols and glycosides, chalcones, aurones, ellagic acid); `anthocyanin` = anthocyanins (~520 nm); `other` = other (alkaloids, quinones, betalains, phyllobilins and classes with few library compounds); `leaf_pigment` = leaf pigments (chlorophylls, pheophytins, carotenoids); `background` = non-specific background (end absorption < 240 nm, browning polymers, proteins, nucleotides, HMF).

Error per super-group present (>= 0.1), as an interval: lower bound = error measured on real spectra of standard mixtures (compounds present in the library, so extracts with unseen compounds will err more); upper bound = error on the simulated test set with unseen compounds, by confidence level (high 0.049, medium 0.076, low 0.123, very_low 0.214), weighted by share. `sd mean` = between-model sd weighted by share; on measured spectra sd is higher than on simulated ones without a matching rise in error, so it is not used to reject samples.

Usable: `yes` (inside the applicability domain), `caution` (edge, P95-P99), `no` (outside, > P99 distance to the nearest simulated spectrum: unusual chromophore, unusual background or saturation; do not use the shares of that sample). Columns `mahalanobis_*` and `supergroup_sd_*` give a second domain check computed in parallel (Mahalanobis distance of the penultimate CNN features to 6,000 simulated mixtures; mean between-model sd of the super-groups; `in`, `edge_P95`, `out_P99`); they change neither `usable` nor the scaffold profile.

## Absorption bands (read before the scaffold profile)

Estimated share of the five absorption bands within the specific absorption (columns `spec_*`); a band is present when its share is >= 0.05, the same rule as the scaffold labels. It is an estimated share, not a calibrated probability. On simulated mixtures with compounds unseen by the model (three simulators close to measured extracts), the top-ranked band was present in 0.79-0.81 of mixtures (chance 0.32-0.34; linear unmixing by NNLS 0.70-0.75), label ranking average precision 0.87-0.88, F1 of the >= 0.05 rule 0.67-0.71 (NNLS 0.64-0.69). The scaffold level is clearly weaker: the top-ranked scaffold was present in 0.49-0.52 of mixtures and F1 at the display threshold was 0.36-0.37. A statement about an extract should therefore start from the bands; scaffold names come second. The "other" band (alkaloids, quinones, betalains, phyllobilins) is weak (AUPRC 0.27-0.34). Columns `band_present` and `top_band` of `chromoscaf_supergroups.csv`.

Probability that each band is present (columns `band_prob_*`, `band_probability`): Platt scaling per band, fitted on the simulator closest to measured extracts. On three other simulators the expected calibration error was 0.011-0.026; bands at very likely (>= 0.8) were present in 0.86-0.90 of mixtures, at likely (0.6-0.8) in 0.68-0.71. The column lists bands with probability >= 0.30.

| Sample | Bands present (share >= 0.05, decreasing) | Top band | Band probability (tier) |
|---|---|---|---|
| EX1_flavonol_like | 350-390 nm band 0.75; 270-290 nm band 0.22 | 350-390 nm band | 350-390 nm band 0.84 (very likely); 270-290 nm band 0.63 (likely) |
| EX2_caffeoyl_like | 310-340 nm band 0.95 | 310-340 nm band | 310-340 nm band 0.99 (very likely) |
| EX3_flavanone_like | 270-290 nm band 0.97 | 270-290 nm band | 270-290 nm band 0.99 (very likely) |
| EX4_mixture_with_leaf_pigment | 350-390 nm band 0.29; 270-290 nm band 0.20; 310-340 nm band 0.19 | 350-390 nm band | 270-290 nm band 0.60 (likely); 350-390 nm band 0.54 (candidate); 310-340 nm band 0.46 (candidate) |

## Scaffold profile

Each scaffold receives a probability of being present derived from the UV spectrum: the probability that the scaffold contributes >= 0.05 of the specific absorption given the scaffold share predicted by ChromoScaf, calibrated per scaffold (Platt scaling) on a simulated test set of compounds unseen during training (main-model scaffolds: a simulator with broad background and leaf-pigment bands close to measured extracts). Tiers: **very likely** (>= 0.8), **likely** (0.6-0.8), **candidate** (0.4-0.6), **weak candidate** (< 0.4). In cross-validation on simulated mixtures, statements in these four tiers were correct in 0.94, 0.66, 0.46, 0.09 of cases; the top-ranked scaffold was present in 49 % of mixtures. On 25 measured standard mixtures (Paula et al. 2017) the top-ranked scaffold was a scaffold present in 25/25. The table lists scaffolds with probability >= 0.30; when no scaffold reaches it, the table still shows the top-ranked scaffold for reference and the interpretation column says "no scaffold >= display threshold". Probabilities for all scaffolds are in `chromoscaf_scaffold_profile.csv`; `chromoscaf_scaffold_likelihood_ratio.csv` gives odds(p)/odds(pi_bar), the evidence contributed by the spectrum relative to the scaffold prevalence of the simulated mixtures (for reading only). Samples outside the domain have no profile.

**How to read** (by tier and by the reliability level of the scaffold, `chromoscaf_scaffold_reliability.csv`; source: a test on measured spectra of 31 reference compounds, most of them new to the model; README section 3):
- Scaffolds of reliability **A, recognised**: likely or higher (>= 0.6) can be reported as a result of the UV spectrum; lower tiers are hypotheses.
- Scaffolds of reliability **B, needs verification**: only very likely (>= 0.8) can be reported; the rest are hypotheses to verify by NMR, HPLC-DAD or LC-MS.
- Scaffolds of reliability **C, band level only**: on measured spectra the scaffold could not be told apart. Do not name the scaffold; report only the absorption band (usually the 270-290 nm band).
- A scaffold that is not identified is NOT shown to be absent (recall is low).
- Three scaffolds are **close to chance on simulated mixtures**: terpenoid enone (AUPRC only 1.2-1.3 times the prevalence; F1 at p >= 0.30 close to 0); salicylic acid (2-hydroxybenzoyl) (AUPRC 0.065-0.070 against a prevalence of 0.018-0.042; F1 at p >= 0.30 = 0); benzylisoquinoline (AUPRC only 1.5-2.0 times the prevalence; F1 at p >= 0.30 = 0). Their probabilities carry almost no information, even when high; the interpretation column adds "(near chance on simulated data)" and `chromoscaf_scaffold_reliability.csv` has a column `near_chance`.
- **Recognition ceiling** (columns `recognition_tier`, `recall_ceiling`, `often_confused_with` of `chromoscaf_scaffold_reliability.csv`): in simulated mixtures with compounds unseen in training (both models: simulator with broad background and leaf-pigment bands close to measured extracts), at a false-positive rate of 0.05 and with the scaffold as a major component (>= 0.20 of the specific absorption), only anthocyanin and betalain reach tier I (recall >= 0.80); a tier III scaffold (recall < 0.50) should be read as a candidate even at high probability, and reported together with the scaffolds it is most often confused with (share of nearest spectral neighbours belonging to that scaffold). Tier III scaffolds in the table below: flavonol (incl. 3-O-glycosides) (recall 0.43; often confused with flavone 0.056, hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl) 0.015); flavanone / dihydroflavonol (recall 0.37; often confused with flavone 0.054, phenolic carbonyl (acylphloroglucinol, acetophenone) 0.039); hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl) (recall 0.36; often confused with flavone 0.031, stilbene 0.027).

| Sample | Scaffold profile (probability, tier) | Interpretation by scaffold reliability | Dominant absorption |
|---|---|---|---|
| EX1_flavonol_like | flavonol (incl. 3-O-glycosides) 0.69 (likely) | reportable: flavonol (incl. 3-O-glycosides) 0.69 | 350-390 nm band 0.75 |
| EX2_caffeoyl_like | hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl) 0.94 (very likely) | reportable: hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl) 0.94 | 310-340 nm band 0.95 |
| EX3_flavanone_like | flavanone / dihydroflavonol 0.91 (very likely) | reportable: flavanone / dihydroflavonol 0.91 | 270-290 nm band 0.97 |
| EX4_mixture_with_leaf_pigment | hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl) 0.33 (weak candidate); flavonol (incl. 3-O-glycosides) 0.32 (weak candidate) | hypothesis to verify: hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl) 0.33, flavonol (incl. 3-O-glycosides) 0.32 | 350-390 nm band 0.42 |

Dominant absorption: largest super-group in the specific absorption outside leaf pigments; "(not dominant)" when < 0.40. Limitations: probabilities carry the scaffold prevalence of the simulated mixtures (3-20 % per scaffold) and are statements of the model about the UV spectrum, not concentrations.

Reliability level of the scaffolds:
- **A, recognised**: flavonol (incl. 3-O-glycosides), chalcone / aurone, anthocyanin, betalain, phyllobilin (chlorophyll catabolite).
- **B, needs verification**: flavone, flavanone / dihydroflavonol, isoflavone, flavan-3-ol (catechins, condensed tannins), hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl), coumarin, stilbene, aporphine, quinone (anthraquinone, naphthoquinone).
- **C, band level only**: lignan, ellagic acid / ellagitannin, hydroxybenzoic acids, galloyl, salicylic acid (2-hydroxybenzoyl), simple phenol, phenolic carbonyl (acylphloroglucinol, acetophenone), iridoid, terpenoid enone, indole alkaloid, quinoline, purine, benzylisoquinoline.

Two confusions seen on measured spectra:
- absorption of alkaloids (reserpine, vinca alkaloids, ephedrine, morphine) is read as simple phenol/galloyl/flavan-3-ol at 270-290 nm. In extracts that contain alkaloids, a 270-290 nm polyphenol scaffold may be an alkaloid;
- the band near 480 nm of anthracyclines (quinones) is read as a leaf pigment (carotenoid). A carotenoid suggested in a non-leaf extract needs checking.

Scaffolds considered: Flavonoid - flavonol (incl. 3-O-glycosides) (main); Flavonoid - flavone (main); Flavonoid - flavanone / dihydroflavonol (main); Flavonoid - isoflavone (main); Flavonoid - chalcone / aurone (main); Flavonoid - anthocyanin (main); Flavonoid - flavan-3-ol (catechins, condensed tannins) (main); Phenylpropanoid - hydroxycinnamic acids and esters (caffeoyl, feruloyl, coumaroyl) (main); Coumarin - coumarin (main); Stilbene - stilbene (main); Lignan - lignan (main); Hydrolysable tannin - ellagic acid / ellagitannin (main); Phenolic acid - hydroxybenzoic acids, galloyl (main); Phenolic acid - salicylic acid (2-hydroxybenzoyl) (main); Simple phenol - simple phenol (main); Simple phenol - phenolic carbonyl (acylphloroglucinol, acetophenone) (main); Terpenoid - iridoid (main); Terpenoid - terpenoid enone (main); Alkaloid - aporphine (auxiliary); Alkaloid - indole alkaloid (auxiliary); Alkaloid - quinoline (auxiliary); Alkaloid - purine (auxiliary); Alkaloid - benzylisoquinoline (auxiliary); Quinone - quinone (anthraquinone, naphthoquinone) (auxiliary); Betalain - betalain (auxiliary); Phyllobilin - phyllobilin (chlorophyll catabolite) (auxiliary).

## Leaf pigments

Leaf pigments detected by the auxiliary model (share of the specific absorption). In leaf extracts they are expected and are not a finding; anomalies are reported when chlorophyll is suggested but the 665 nm band is absent (relative dA665 < 0.005) or when pigments appear in a non-leaf extract (needs --sample-table).

| Sample | Leaf pigments | dA665 (relative) | Anomaly |
|---|---|---|---|
| EX1_flavonol_like | - | 0.0 (0.0) | - |
| EX2_caffeoyl_like | - | 0.0 (0.0) | - |
| EX3_flavanone_like | - | 0.0 (0.0) | - |
| EX4_mixture_with_leaf_pigment | chlorophyll 0.31 | 0.1175 (0.2589) | - |

## Nearest neighbours (main embedding)

- EX1_flavonol_like: EX4_mixture_with_leaf_pigment (0.35), EX2_caffeoyl_like (0.10), EX3_flavanone_like (0.04)
- EX2_caffeoyl_like: EX4_mixture_with_leaf_pigment (0.22), EX3_flavanone_like (0.19), EX1_flavonol_like (0.10)
- EX3_flavanone_like: EX2_caffeoyl_like (0.19), EX1_flavonol_like (0.04), EX4_mixture_with_leaf_pigment (0.02)
- EX4_mixture_with_leaf_pigment: EX1_flavonol_like (0.35), EX2_caffeoyl_like (0.22), EX3_flavanone_like (0.02)

## Pigment-free similarity (`pigment_free_embedding`)

A second embedding trained to ignore leaf pigments (chlorophyll, pheophytin, carotenoid): two extracts that differ only in the amount or type of leaf pigment come out similar. Use it to compare leaf extracts with different chlorophyll content; matrix in `chromoscaf_similarity_pigment_free.csv`. The main embedding above remains the default similarity. On a semi-real test (25 measured spectra from Paula et al. 2017 plus measured leaf-pigment spectra not used in training), similarity between a spectrum with and without pigment is 0.95-0.97 at a pigment fraction of 0.2 and 0.93-0.96 at 0.3 (main embedding at 0.3: 0.57-0.75); criterion met (>= 0.90 at pigment fraction <= 0.3). Invariance is not complete: on 21 real extracts the partial correlation between similarity and pigment difference is -0.076 (main embedding -0.155; 0 = fully invariant). † = nearest neighbour differs from the main embedding.

- EX1_flavonol_like: EX4_mixture_with_leaf_pigment (0.58), EX2_caffeoyl_like (0.12), EX3_flavanone_like (0.06)
- EX2_caffeoyl_like: EX4_mixture_with_leaf_pigment (0.42), EX3_flavanone_like (0.37), EX1_flavonol_like (0.12)
- EX3_flavanone_like: EX2_caffeoyl_like (0.37), EX4_mixture_with_leaf_pigment (0.17), EX1_flavonol_like (0.06)
- EX4_mixture_with_leaf_pigment: EX1_flavonol_like (0.58), EX2_caffeoyl_like (0.42), EX3_flavanone_like (0.17)

## Limitations

- Raw root-class shares (`chromoscaf_root_classes.csv`) are for reference only; use the super-groups and the scaffold profile.
- Compounds without absorption above 240 nm (sugars, fatty acids, most terpenoids and saponins) are not seen; compounds with large molar absorptivity dominate.
- The similarity matrix (`chromoscaf_similarity.csv`) reflects the shape of the UV spectrum, not compositional similarity.
