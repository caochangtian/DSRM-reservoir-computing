# Data sources

RPS: Laurence Moroney, Rock, Paper, Scissors Dataset (2019).
https://www.tensorflow.org/datasets/catalog/rock_paper_scissors
Official archives: rps.zip; rps-test-set.zip. 2,520 training and 372 test images.

HAR: Reyes-Ortiz, Anguita, Ghio, Oneto and Parra, Human Activity Recognition Using Smartphones (2013), UCI Machine Learning Repository.
https://doi.org/10.24432/C54S4K
Official archive: https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip
7,352 official-training windows (21 subjects), 2,947 official-test windows (9 disjoint subjects). Channels: total acceleration xyz and body gyroscope xyz.

Bundled prepared arrays are deterministic transformations of these datasets. Source-archive checksums from the executed raw-data reconstruction are recorded in verification/prepared_from_raw/SUCCESS.json. The original third-party archives are obtained from their official providers, not included in the code archive.

## Device measurements

- [Reservoir responses and conductance modulation](data/device/) include ten trials per four-bit word at 200, 300 and 400 ms, and 160 programming cycles per conductance candidate. Classification uses the 200 and 300 ms measurements.
- [Pulse traces](data/pulses/) contain the three recorded channels for each of the four measurements in Fig. S33. Times are in ms, voltages in V and currents in nA.

| File | Operation | Voltage | Duration |
|---|---|---:|---:|
| stimulus.csv | Reservoir stimulation | +2 V | 5 ms |
| read.csv | Cell read | +1 V | 100 ms |
| positive.csv | Potentiation | +3 V | 1 ms |
| negative.csv | Depression | −3 V | 1 ms |

[Signal processing and calculation methods](REPRODUCIBILITY.md)
