# Data sources

RPS: Laurence Moroney, Rock, Paper, Scissors Dataset (2019).
https://www.tensorflow.org/datasets/catalog/rock_paper_scissors
Official archives: rps.zip; rps-test-set.zip. 2,520 training and 372 test images.

HAR: Reyes-Ortiz, Anguita, Ghio, Oneto and Parra, Human Activity Recognition Using Smartphones (2013), UCI Machine Learning Repository.
https://doi.org/10.24432/C54S4K
Official archive: https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip
7,352 official-training windows (21 subjects), 2,947 official-test windows (9 disjoint subjects). Channels: total acceleration xyz and body gyroscope xyz.

Bundled prepared arrays are deterministic transformations of these datasets. Source-archive checksums from the executed raw-data reconstruction are recorded in verification/prepared_from_raw/SUCCESS.json. The original third-party archives are obtained from their official providers, not included in the code archive.

Device inputs: the authors' measured 200/300/400-ms four-bit response trajectories (10 repeats per word) and NVM conductance modulation (160 cycles). The spreadsheets in data/device are numerical inputs required to execute the code; they are not a Source Data.xlsx publication supplement. No synthetic device measurements are substituted.

## Measured-input filenames

- `data/device/200ms_four_bit_reservoir_responses.xlsx`: four-bit reservoir responses at 200 ms; 10 repeats per word.
- `data/device/300ms_four_bit_reservoir_responses.xlsx`: corresponding 300-ms responses.
- `data/device/400ms_four_bit_reservoir_responses.xlsx`: corresponding 400-ms responses.
- `data/device/NVM_conductance_modulation.xlsx`: NVM conductance modulation over 160 cycles.

These files retain the original measurement contents byte for byte; only their repository filenames have been standardized to English.
