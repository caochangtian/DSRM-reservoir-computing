# Reproducing the application results

## Run options

Use Python 3.12 and install `requirements.txt`. Each command writes to its own directory in `outputs/`. The reference tables and figures are in [verification/figures](verification/figures/).

| Command | Purpose |
|---|---|
| `python reproduce.py all` | Evaluate all checkpoints, calculate Tables S3–S6 and generate plots |
| `python reproduce.py verify` | Evaluate checkpoints and compare accuracy statistics with the reference |
| `python reproduce.py train` | Refit the 18 models with the selected regularization strengths |
| `python reproduce.py cv` | Repeat five-fold model selection for six models and four regularization strengths |
| `python make_figures.py` | Rebuild tables and plots from the bundled predictions |
| `python prepare.py --download` | Reconstruct the prepared arrays from the official datasets |

To run a subset, use `python reproduce.py verify --models RPS_RC HAR_RC`. To plot a full retraining run, use `python make_figures.py --results outputs/train/results.json`. To rebuild inputs from local archives, use `python prepare.py --rps-dir PATH_TO_RPS_ZIPS --har-archive PATH_TO_HAR_ZIP`.

## Notes S6 and S7 · Classification

For each task we compare a single-layer perceptron (SLP), a control using four-bit values without a reservoir, and a physical reservoir (RC). The RC model maps each word to the measured final current. Each signed readout weight uses two nonvolatile memory (NVM) cells.

- **Rock–paper–scissors (RPS).** Horizontal and vertical groups of four pixels yield 432 features per image at θ = 200 ms. Training uses the original image and four augmented views. Folds group all views of an image together.
- **Human activity recognition (HAR).** Six channels, three sampling scales, two training-derived thresholds and two intervals (200 and 300 ms) yield 2,304 reservoir responses. Pooling gives 72 features. Training folds keep participants separate.

[Model selection](verification/cross_validation/) uses mapped macro-F1 on the training folds. The final seeds are 20261102, 20261103 and 20261104. [Table S3](verification/figures/S3_accuracy.csv) reports mean accuracy and sample SD across three seeds without variability and across 300 evaluations with variability (100 draws per seed). For each draw, measured reservoir responses are sampled per word and NVM conductances per cell. The latter remain fixed across test inputs. Fig. S32 averages row-normalized confusion matrices over the three seeds.

## Note S8 · Energy

[Four traces](data/pulses/) provide time in ms, voltage in V and recorded current in nA. The baseline is the median current where the voltage magnitude is below 1% of its peak. Trapezoidal integration of |V × (baseline − recorded current)| gives energy in pJ. The calculations use [pulse energies](verification/figures/pulse_energies.csv) rounded to 0.01 pJ.

- **Inference.** Count one stimulus per encoded 1, one final read per physical reservoir (PR) cell and one read per active NVM cell. Average the stimulus counts across the official test set. Both controls use NVM reads alone.
- **Programming.** Start each cell at minimum conductance. Targets already there cost zero pulses. Potentiation step k takes k positive pulses. Depression step j takes 32 positive and j negative pulses. [Per-seed counts](verification/figures/programming_by_seed.csv) cover one write of the mapped readout.

## Note S9 · Layouts and efficiency

[Cell allocations](verification/figures/S35_allocation.csv) cover the two tasks run sequentially. Dedicated arrays reserve the peak PR and NVM counts separately. Reconfigurable arrays reserve the larger of the two active totals. The planar SLP uses the larger SLP readout. At a 50 μm pitch, projected area equals the number of occupied sites times the squared pitch. Each site holds one planar cell or eight stacked cells.

For each task, divide accuracy (Table S3 percentage rounded to two decimals, then converted to a fraction) by unrounded inference energy in joules and projected area in mm². Table S6 expresses efficiency in 10³ J⁻¹ mm⁻². Area is relative to 2D RC and efficiency gains are relative to each task's 2D SLP. [Calculation code](src/analysis.py)

## Verification

The reference environment uses Python 3.12.14, NumPy 2.3.5, Pillow 13.0.0 and openpyxl 3.1.5 on CPU. [Input reconstruction](verification/prepared_from_raw/SUCCESS.json) · [Training checks](verification/retrained/training_checks.json) · [Reference predictions](verification/checkpoints/) · [SHA-256 checksums](SHA256SUMS.json)
