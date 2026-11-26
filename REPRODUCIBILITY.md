# Reproducibility verification

## Scope

This repository reproduces the rock–paper–scissors (RPS) and human activity recognition (HAR) application results in Figure 5, Supplementary Notes 5–6 and Supplementary Table 2 of the accompanying manuscript. Each task has three configurations: reservoir computing (RC), a single-layer perceptron (SLP), and a dimension-matched control without a physical reservoir.

The recorded checks cover preprocessing, model training and evaluation, device mapping, empirical device variability and numerical figures. Device fabrication, experimental data acquisition, first-principles calculations, XPS/UPS analysis and array read-margin calculations are outside this repository's scope.

## Completed checks

- **Reconstruction from official datasets:** inputs rebuilt from the official RPS and HAR archives matched the bundled binary images, signals, labels and partitions element by element. See [raw-input reconstruction evidence](verification/prepared_from_raw/SUCCESS.json).
- **Training from scratch:** all 18 final fits (six configurations × three seeds) reproduced the saved weights, mapped weights, normalization means and scales exactly in the verified environment. See [training checks](verification/retrained/training_checks.json) and [completion record](verification/retrained/SUCCESS.json).
- **Hyperparameter selection:** all 120 cross-validation fits (six configurations × five folds × four regularization values) matched the recorded accuracies, macro-F1 scores and confusion matrices, and selected the same parameters. See [cross-validation records](verification/cross_validation/).
- **Empirical variability evaluation:** recomputation used three seeds per configuration and 100 draws per seed. Mean accuracies and the 2.5th–97.5th percentile ranges matched the archived results. See [checkpoint evaluation](verification/checkpoints/results.json).
- **Measured device inputs:** reservoir-response and NVM-conductance spreadsheets are retained as numerical inputs; generated measurements are not substituted for experimental data.
- **Portable package check:** the archive was extracted into a fresh directory and all six configurations were evaluated from another working directory. Predictions and variability statistics matched the references. The fresh-directory checkpoint check was repeated when preparing the GitHub repository.

## Verified numerical results

| Configuration | Accuracy without variability (%) | Mean accuracy with variability (%) |
|---|---:|---:|
| RPS_RC | 94.44 ± 0.86 | 93.62 |
| RPS_SLP | 87.99 ± 2.19 | 87.19 |
| RPS_without_reservoir | 91.85 ± 1.33 | 91.56 |
| HAR_RC | 87.09 ± 0.37 | 82.73 |
| HAR_SLP | 53.82 ± 3.98 | 53.82 |
| HAR_without_reservoir | 75.96 ± 0.53 | 75.19 |

Accuracy without variability is reported as the mean ± sample standard deviation across three training seeds. Accuracy with variability is averaged over the three seeds and 100 independent draws per seed. Unrounded results and percentile ranges are available in the linked JSON records.

## Run the checks

Use Python 3.12 and install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
python reproduce.py verify --output verification/checkpoints
python reproduce.py train --output verification/retrained
python reproduce.py cv --output verification/cross_validation
python make_figures.py --results verification/checkpoints/results.json
```

`verify` recomputes predictions from the supplied checkpoints; `train` refits the 18 final models; `cv` repeats the 120 cross-validation fits; and `make_figures.py` generates numerical accuracy, device-count and confusion-matrix SVG panels. See the [English README](README.md) or [Chinese README](README.zh-CN.md) for full instructions.

To reconstruct the prepared datasets from their official archives:

```bash
python prepare.py --download
```

Existing archives can also be supplied through the command-line arguments documented in the README. The prepared inputs are bundled, so `verify`, `train` and `cv` can run offline after dependencies are installed.

## Environment and file integrity

Verification used Python 3.12.14, NumPy 2.3.5, Pillow 13.0.0 and openpyxl 3.1.5, with CPU execution and two BLAS threads. Exact numerical agreement was established in this environment; Linux and macOS execution has not been tested.

[SHA256SUMS.json](SHA256SUMS.json) records the SHA-256 digest of each tracked repository file except the checksum manifest itself. English filenames for the measured-input spreadsheets preserve the prefixes expected by the loader. Renaming these files does not alter their contents.

The code and bundled inputs are available in the [public GitHub repository](https://github.com/caochangtian/DSRM-reservoir-computing). No software archive DOI has been assigned. Third-party dataset attribution and licensing are documented in [DATA_SOURCES.md](DATA_SOURCES.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
