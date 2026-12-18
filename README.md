# Availability-Aware Multi-Source Fusion of Learning Records for Learner Profiling and Competency Assessment

This is the code for the paper *Availability-Aware Multi-Source Fusion of Learning Records for Learner Profiling and Competency Assessment*. Every number, table and figure in the paper
is produced by the scripts below from public data.

## Data
| Folder | Dataset | Source |
|---|---|---|
| `data/` | data.rar is available inn data/ folder and can be extracted |

## Datasets downloaded from:
| The datasets were downloaded from public repositories published by authors` |
| `data/oulad/` | Open University Learning Analytics Dataset (7 CSV files) | https://analyse.kmi.open.ac.uk/open_dataset |
| `data/assistments/` | ASSISTments 2009-2010 skill builder, `skill_builder_data.csv` | https://sites.google.com/site/assistmentsdata/ |
| `data/xapi/` | xAPI-Edu-Data, `xAPI-Edu-Data.csv` | https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data |

`cache/` holds the preprocessed OULAD tensors (`prep_oulad.py`) and ASSISTments sequences.
These files can be uploaded instead of the 430 MB `studentVle.csv`.

## Scripts
| Script | What it does | Where it runs |
|---|---|---|
| `prep_oulad.py` | builds the multi-source OULAD cache (about 20 s) | CPU |
| `oulad_data.py` | the cutoff-specific views S1/S2/S3, leakage rules, split | (library) |
| `models.py` | ProFuse and the early-fusion MLP | (library) |
| `baselines_oulad.py` | prior, LR, RF, HGB, late fusion, plus robustness tests | CPU, about 20 min |
| `train_oulad.py` | ProFuse, 11 ablations and the MLP: 6 weeks x 5 seeds | GPU, `--workers 4` |
| `profiles_oulad.py` | clusters the fused profile *z* and compares it with raw features | CPU |
| `run_assist.py` | skill-level competency (DKT, PFA, ProFuse-KT) and mastery check | GPU |
| `run_xapi.py` | generalisation to a second LMS (5x5-fold CV) | CPU |
| `make_tables.py`, `make_figures.py` | write `../paper/tables/*.tex` and `../paper/figs/*.pdf` | CPU |
| `run_all.sh` | the full pipeline in order; it resumes and skips finished runs | server |

## Running
```bash
pip install -r requirements.txt
bash run_all.sh            # writes results/, ../paper/tables, ../paper/figs, results_bundle.tgz
```
For a quick smoke test:
`python train_oulad.py --weeks 12 --seeds 0 --variants profuse --epochs 3`.

## Protocol in brief
- **OULAD.** The train presentations are 2013B, 2013J and 2014B; the test cohort is 2014J, a
  later cohort. At a cutoff of *w* weeks a model sees only:
  - clicks before day 7*w*;
  - assessments due, or submitted, before that day;
  - registration data.
  Exams are never inputs, and learners who withdrew before the cutoff are removed.
  15% of the training learners are used for early stopping.
- **ASSISTments.** One row is kept per `order_id`, rows without a skill are dropped, and the
  split is 80/20 by learner. Only the *next* skill and context are used to predict the next
  response; the next response's own behaviour is never an input.
- **Seeds.** 0 to 4, everywhere.
