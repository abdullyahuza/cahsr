# CAHSR: an empirical evaluation of confusion-aware hierarchical specialist refinement for rice leaf disease classification

Code, settings and prediction files for the book chapter *"CAHSR: An Empirical Evaluation of Confusion-Aware Hierarchical Specialist Refinement for Rice Leaf Disease Image Classification"*.

The images themselves are not included. They come from the public datasets listed under [Data](#data).

## Main result

Over five training seeds on source-grouped splits, CAHSR made 152.2 ± 5.9 development errors (of 3,730 images), against 157.0 ± 17.2 for a flat ResNeXt-50 baseline. The difference was not significant (p = 0.53, paired sign-flip test over source photographs). A compute-matched blend of ResNeXt-50 and DINOv2 improved on the baseline but needed 12.2 ms per image, against 7.5 ms for CAHSR and 6.7 ms for the flat model.

## Contents

| Folder | What it holds |
|---|---|
| `notebooks/` | The notebooks that produced the reported results. Each runs on Kaggle or Colab with a T4 GPU. |
| `results/` | The result files each notebook exported: predictions per image, selected settings, training histories and checks. |
| `tables/` | Scripts that pool the results into the chapter's tables, and their CSV and JSON outputs. |
| `figures/` | The script that draws the figures, the figures as PNG and PDF, and untitled versions in `figures/plain/` (used in the chapter). |
| `data_prep/` | The script that builds the cleaned Paddy Doctor evaluation set. |

## Which notebook produced what

| Chapter section | Notebook | Result files |
|---|---|---|
| 4.1–4.4, Tables 3–8, Figures 4–6 (seeds 1–2) | `cahsr_vs_baseline_head_to_head.ipynb` with `SEED = 1` and `2` | `results/h2h_seed1_results_for_review.zip`, `results/h2h_seed2_results_for_review.zip` |
| 4.1–4.4, Tables 3–8 (seeds 3–5, compute-matched blend, timing, sensitivity, label scrambling) | `rice_revision_seeds.ipynb` with `SEED = 3`, `4` and `5`; `rice_revision_seeds_seed5_run.ipynb` is the seed 5 run with its outputs | `results/rev_seed{3,4,5}_results_for_review.zip` |
| 4.5, Table 9, experiment A | `cahsr_confusion_aware.ipynb` | `results/cahsr_ca_results_for_review (1).zip` |
| 4.5, Table 9, experiment B; 4.8, Table 14, Figure 8 | `rice_dino_fresh.ipynb` | `figures/data/fresh_predictions_new_source.csv` (the original zip was not kept) |
| 4.5, Table 9, experiment C | `cahsr_dino_specialist.ipynb` | `results/cahsr_dino_results_for_review.zip` |
| 4.7, Table 13, Figure 7 (referral) | `rice_reliability_final.ipynb` | `results/rice_reliability_final_results_for_review.zip`, `results/rice_reliability_results_for_review.zip` |

The three-fold training notebook for the referral study (`rice_reliability.ipynb`) is not included here, because the local copy was overwritten. Its outputs are in `results/rice_reliability_results_for_review.zip`. «AUTHORS: add the notebook from your Colab copy if you still have it.»

## Reproducing the tables and figures

The tables and figures are computed from the files in `results/`. No GPU is needed.

```bash
pip install pandas numpy matplotlib timm torch   # timm and torch only for the parameter counts in make_tables.py
cd tables && python pool_five_seeds.py && python revision_tables.py && python make_tables.py
cd ../figures && python make_figures.py && PLAIN=1 python make_figures.py
```

## Re-running the experiments

1. Upload `processed.zip` (the cleaned images; see below) to Kaggle as a dataset, or put it in `MyDrive/rldd/` on Colab.
2. Open a notebook, choose a T4 GPU and, on Kaggle, turn Internet on so the pretrained weights can be downloaded.
3. Set `SEED` where the notebook asks for it, and choose Run All. Each run takes about 30 minutes.

The folds and hold-out set are stored inside the notebooks, so every run uses the same splits.

## Data

The images were merged from three public datasets. Every image was matched to its source by file name.

| Source in the chapter | Dataset | Link | Licence |
|---|---|---|---|
| named | D. I. D. Saputra, *Rice Leafs Disease Dataset*, Kaggle, 2022 | https://www.kaggle.com/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset | Not stated on Kaggle («AUTHORS: confirm reuse terms with the dataset owner») |
| r6k, rls | Y. Murtaza, *RICE Leaf Diseases*, Kaggle (a compilation of Roboflow exports) | https://www.kaggle.com/datasets/yusufmurtaza01/rice-leaf-diseases | CC0: Public Domain |
| DSC | J. Shah, H. Prajapati and V. Dabhi, *Rice Leaf Diseases*, UCI Machine Learning Repository, 2017 | https://doi.org/10.24432/C5R013 | See the UCI page |

External test set: P. Petchiammal et al., *Paddy Doctor*, CODS-COMAD 2023, https://doi.org/10.1145/3570991.3570994.

**Cleaning.** The merged raw data has 5,114 images. We removed 135 images matching two mislabelling patterns, 6 with conflicting labels on exact copies and 433 exact duplicates, leaving 4,540 images in 2,904 source-photograph groups.

## Licence

The code is released under the MIT License (see [LICENSE](LICENSE)). The images belong to their original datasets and are not covered by this licence; see [Data](#data) for their terms.

## Citation

If you use this code or these results, please cite the chapter:

S. M. Sakintudu, S. S. Acmali, S. M. Karim, A. Yahuza, M. A. A. Albayati and N. S. Ajoge, "CAHSR: An Empirical Evaluation of Confusion-Aware Hierarchical Specialist Refinement for Rice Leaf Disease Image Classification," in *Advances in Artificial Intelligence and Data Science: Methods, Systems, and Applications*, Karabük University Publications. «AUTHORS: add year, pages and DOI once published.»

Repository: https://github.com/abdullyahuza/cahsr
