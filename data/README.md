# Data

The data belongs to the challenge organisers and is not stored in this repository.

1. Create a free account on [challengedata.ens.fr](https://challengedata.ens.fr) and join challenge 166,
   *Real-time forecast of platform waiting time* (SNCF-Transilien).
2. Download the four files and put them in this folder:

| File | Rows | Content |
|---|---|---|
| `x_train_final.csv` | 667,264 | train id, station, date, stop number and six lag columns |
| `y_train_final_*.csv` | 667,264 | the target `p0q0` |
| `x_test_final.csv` | 20,657 | same columns as the training inputs |
| `y_sample_final.csv` | 20,657 | submission template |

The loader finds the files by pattern (`x_train*.csv`, `y_train*.csv`, `x_test*.csv`, `y_sample*.csv`),
so the exact suffix of the target file does not matter.
