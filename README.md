# Adaptive reservoir computing with 3D memristor arrays

[中文](README.zh-CN.md) · [Results](verification/figures/) · [Methods](REPRODUCIBILITY.md)

Code and data for **Unifying Reconfigurability and Self-Rectification in 3D Charge-Trap Memristor Arrays for Adaptive Reservoir Computing**.

## Reproduce the results

Use Python 3.12. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python reproduce.py all
```

This evaluates 18 trained models across two tasks, integrates four measured pulses and generates CSV tables and SVG plots in `outputs/all/`. The inputs are bundled for offline CPU execution.

| Paper | Results | Data |
|---|---|---|
| Fig. 5d,e · Figs. S32, S34 | Accuracy, confusion matrices and active cells | [Table S3](verification/figures/S3_accuracy.csv) |
| Fig. 5f · Fig. S33 | Pulse energies and inference energy | [Table S4](verification/figures/S4_inference.csv) |
| Fig. 5g | Energy to program the trained weights | [Table S5](verification/figures/S5_programming.csv) |
| Fig. 5h,i · Figs. S35, S36 | Capacity, area and accuracy-weighted energy–area efficiency | [Table S6](verification/figures/S6_architectures.csv) |

For training, cross-validation and the calculations in Notes S6–S9, see [Reproducibility](REPRODUCIBILITY.md). [Data sources](DATA_SOURCES.md) · [Dataset licenses](THIRD_PARTY_NOTICES.md)
