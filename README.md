# DSRM reservoir-computing reproducibility package

English | [Chinese](README.zh-CN.md)

Code and inputs accompanying **Dual-mode self-rectifying memristive 3D array for adaptive edge intelligence**.

This repository reproduces the six adopted RPS/HAR models, numerical confusion matrices, accuracy statistics, mapped-device counts, and independent empirical variability evaluation used in Figure 5 and Supplementary Notes 5–6 / Table 2. It does not reproduce device fabrication, acquire new electrical/TEM/XPS data, or run the first-principles and array-read-margin analyses. No manuscript files are modified by this package.

## Environment

Verified with Python 3.12.14, NumPy 2.3.5, Pillow 13.0.0, openpyxl 3.1.5, CPU execution and two BLAS threads. No GPU, network access, private Python modules, or local absolute paths are required for the bundled-input workflow.

Create an environment with Python 3.12 and run:

```bash
python -m pip install -r requirements.txt
python reproduce.py verify --output verification/checkpoints
```

This recomputes predictions from the 18 supplied checkpoints, including 100 variability draws per seed. It compares computed statistics with the archived numerical reference and raises an error on a mismatch; reference scores are not used to construct predictions.

## Refit from scratch

```bash
python reproduce.py train --output verification/retrained
```

Runs all 18 final trainings at the published selected regularization values (100 epochs each), then evaluates baseline and variability. The executed check reproduced every saved weight, mapped weight, mean and scale exactly in the verified environment. `--models RPS_RC HAR_RC` restricts execution to selected models. `--no-variability` skips empirical perturbations.

## Repeat hyperparameter selection

```bash
python reproduce.py cv --output verification/cross_validation
```

Runs 6 models × 5 folds × 4 regularization values = 120 fits, including the 432D RPS and 72D HAR deterministic controls. All selection uses official-training data: original images are split before augmentation, and HAR folds are subject-disjoint. Features, thresholds and normalization are fitted within each fold's training subset. The winner maximizes mean mapped macro-F1, then mean accuracy, then prefers smaller regularization. Official-test observations do not enter this selection loop. Final training uses the full official-training partition and three seeds (20261102, 20261103, 20261104).

## Rebuild inputs from official raw archives

```bash
python prepare.py --download
```

Alternatively supply existing archives:

```bash
python prepare.py --rps-dir /path/to/rps_archives --har-archive /path/to/official_uci_har.zip
```

Prepared output is written to verification/prepared_from_raw and compared element-by-element with bundled inputs. The executed raw reconstruction matched all RPS binary pixels/labels/splits and all HAR signal values/labels/subjects. To use the reconstructed files for training, copy the four resulting array files into data/prepared after these checks pass.

RPS alignment: foreground 1−L/255 > 0.12; padded square ceil(1.12 × foreground extent); center crop to height:width 36:24 **before** training augmentation; original plus four rotations/scales/translations, image seed 730000 + manifest index; LANCZOS resize; threshold 0.15. Test views are unaugmented. Non-overlapping 1×4 and 4×1 words yield 432 features.

HAR: six channels × 128 samples; strides 1/4/8 with all phases; Q30/Q70 fitted on training observations; 4-bit words; two measured θ branches (200/300 ms); mean pooling to 72 features. The matched control maps each word to unsigned integer/15, duplicates the deterministic 36-feature block into the same two 72D branch slots, and uses the same readout dimension. RPS matched control uses two geometry branches and 432 word/15 features without pooling.

All signed weights use independently nearest-mapped positive/negative NVM conductances. Bias is digital. Baseline uses mean device responses/conductances; variability samples measured response repeats independently per slot/sample and measured NVM cycles independently per cell, fixed across evaluation samples within a draw. Models and mapping indices remain frozen; controls receive NVM fluctuations only.

## Numerical outputs and figures

```bash
python make_figures.py --results verification/checkpoints/results.json
```

Produces numerical accuracy/resource/confusion SVG panels and a metrics CSV. These reproduce the numerical content, not the manually composed illustration layouts of Figure 5. Device counts exclude digital processing, pooling, bias, peripheral circuits and routing. See reference/resources.json.

## Reproducibility verification

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the completed checks, numerical results, execution evidence and environment limits. [SHA256SUMS.json](SHA256SUMS.json) records file-integrity hashes.

## Files

- src/: standalone feature, optimizer, device mapping and preprocessing implementations.
- data/device/: measured device inputs.
- data/prepared/: exact arrays used by the adopted runs.
- data/manifests/: image order and five-fold assignments.
- models/: 18 adopted checkpoints, with no MLP or discarded 36D HAR control.
- reference/: reference numerical targets, resource counts and original-source hashes.
- verification/: execution evidence from this packaging run.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): verification summary and numerical results.
- [DATA_SOURCES.md](DATA_SOURCES.md): dataset attribution and provenance.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): third-party data licensing and attribution.
- [README.zh-CN.md](README.zh-CN.md): Chinese documentation.

This repository contains the application-simulation reproducibility package for the manuscript "Dual-mode self-rectifying memristive 3D array for adaptive edge intelligence". See DATA_SOURCES.md and THIRD_PARTY_NOTICES.md for data provenance and third-party terms. Original measurement and DFT-analysis code outside the application scope is not included.
