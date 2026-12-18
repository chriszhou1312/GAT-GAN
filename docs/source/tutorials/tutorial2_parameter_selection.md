# Tutorial 2: Hyperparameter selection for DLPFC sections

[Tutorial 1](tutorial1_visium.md) uses a different parameter combination for each DLPFC section. This tutorial explains how those combinations were obtained with a grid search over five candidate parameter sets and all twelve sections. It covers the candidate sets, the evaluation metrics, the ranking rule used to pick the best combination, and the checkpoint mechanism that makes the search resumable.

## Search strategy

The search evaluates every candidate parameter set on every section: five sets times twelve sections gives sixty training rounds. For each round the same workflow as in Tutorial 1 is run — read and preprocess the section, build the spatial network, train GAT-GAN, cluster with `mclust` — and three metrics are recorded:

- **ARI** (Adjusted Rand Index): agreement with the manual layer annotation.
- **SC** (Silhouette score): how well separated the clusters are in the embedding.
- **CH** (Calinski-Harabasz score): the ratio of between-cluster to within-cluster dispersion.

The key point is that **ARI is recorded for reporting only, not for selecting parameters**. ARI requires the ground-truth annotation, which is generally unavailable for a new section. Selection therefore relies on SC and CH, which are computed from the embedding alone. Comparing raw SC/CH values across sections is misleading because their scales differ, so the search ranks the candidates and selects by rank, as described below.

## Define the candidates

Each candidate is a named dictionary of the four parameters that matter most: `dim1` and `dim2` control the encoder/decoder widths, `cy_num` is the number of samples drawn per component for the adversarial prior, and `gloss_weight` weights the adversarial loss.

```python
PARAM_SETS = [
    ("P1_dim1-60_dim2-470_cy70_gw10",   dict(dim1=60,  dim2=470, cy_num=70, gloss_weight=10)),
    ("P2_dim1-130_dim2-340_cy10_gw600", dict(dim1=130, dim2=340, cy_num=10, gloss_weight=600)),
    ("P3_dim1-90_dim2-500_cy20_gw50",   dict(dim1=90,  dim2=500, cy_num=20, gloss_weight=50)),
    ("P4_dim1-140_dim2-290_cy50_gw50",  dict(dim1=140, dim2=290, cy_num=50, gloss_weight=50)),
    ("P5_dim1-120_dim2-290_cy30_gw90",  dict(dim1=120, dim2=290, cy_num=30, gloss_weight=90)),
]

SECTION_IDS = [
    "151507", "151508", "151509", "151510",
    "151669", "151670", "151671", "151672",
    "151673", "151674", "151675", "151676",
]
```

Set the R environment before importing GAT-GAN, and create an output directory for the result files. Adjust the R paths to your own installation.

```python
import os
import gc
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import tensorflow as tf
import GATGAN
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics import silhouette_score, calinski_harabasz_score

tf.compat.v1.disable_eager_execution()
np.random.seed(2024)

os.environ["R_HOME"] = "/path/to/R-4.3.1"              # e.g. D:\R\R-4.3.1 on Windows
os.environ["R_USER"] = "/path/to/site-packages/rpy2"   # e.g. D:\anaconda\Lib\site-packages\rpy2

base_dir = os.path.join(".", "results", "DLPFC", "GAT-GAN", "grid_search")
os.makedirs(base_dir, exist_ok=True)
RESULT_CSV = os.path.join(base_dir, "summary_all.csv")
COLS = ["param_set", "section_id", "ARI", "SC", "CH"]


def save_progress(rows, path):
    pd.DataFrame(rows).reindex(columns=COLS).to_csv(path, index=False)
```

## Run the grid search

The outer loop iterates over parameter sets and the inner loop over sections. Every round is run independently so that repeated training does not carry variables over from the previous round. A round that already has all three metrics in `summary_all.csv` is skipped, which lets the search resume after an interruption. Failed rounds are recorded with empty metrics so they are retried on the next run.

```python
if os.path.exists(RESULT_CSV):
    done_df = pd.read_csv(RESULT_CSV)
    for col in COLS:
        if col not in done_df.columns:
            done_df[col] = np.nan

    complete_mask = done_df[["ARI", "SC", "CH"]].notna().all(axis=1)
    completed_df = done_df[complete_mask].copy()
    done_keys = set(zip(completed_df["param_set"], completed_df["section_id"]))
    summary_rows = completed_df.to_dict("records")
    print(f"[resume] {len(completed_df)} rounds completed, "
          f"{len(done_df) - len(completed_df)} need to be re-run.")
else:
    done_keys = set()
    summary_rows = []

total_rounds = len(PARAM_SETS) * len(SECTION_IDS)
round_idx = 0

for param_name, params in PARAM_SETS:
    dim1, dim2 = params["dim1"], params["dim2"]
    cy_num, gloss_weight = params["cy_num"], params["gloss_weight"]

    for section_id in SECTION_IDS:
        round_idx += 1

        if (param_name, section_id) in done_keys:
            print(f"[{round_idx:02d}/{total_rounds}] {param_name} | {section_id} [skip]")
            continue

        t0 = time.time()
        try:
            input_dir = os.path.join("Data", section_id)
            adata = sc.read_visium(path=input_dir, count_file="filtered_feature_bc_matrix.h5")
            adata.var_names_make_unique()

            sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

            ann_file = os.path.join("Data", section_id, f"{section_id}_truth.txt")
            ann = pd.read_csv(ann_file, sep="\t", header=None, index_col=0)
            ann.columns = ["Ground Truth"]
            adata.obs["Ground Truth"] = ann.loc[adata.obs_names, "Ground Truth"]

            GATGAN.Cal_Spatial_Net(adata, rad_cutoff=150)
            n_clusters = 5 if section_id in ["151669", "151670", "151671", "151672"] else 7

            graph = tf.Graph()
            with graph.as_default():
                with tf.compat.v1.Session(graph=graph):
                    trained_adata = GATGAN.train_GATGAN(
                        adata, alpha=0, hidden_dims=[dim2, dim1, 30],
                        hidden_dims_dis=[dim1, dim2], n_clusters=n_clusters,
                        cy_num=cy_num, gloss_weight=gloss_weight)

                    clustered_adata = GATGAN.mclust_R(
                        trained_adata, used_obsm="STAGATE", num_cluster=n_clusters)

                    features = clustered_adata.obsm["STAGATE"]
                    labels = clustered_adata.obs["mclust"].astype(int).values
                    sil_score = silhouette_score(features, labels)
                    ch_score = calinski_harabasz_score(features, labels)

                    obs_df = clustered_adata.obs.dropna()
                    ARI = adjusted_rand_score(obs_df["mclust"], obs_df["Ground Truth"])

            summary_rows.append({
                "param_set": param_name,
                "section_id": section_id,
                "ARI": ARI,
                "SC": sil_score,
                "CH": ch_score,
            })
            save_progress(summary_rows, RESULT_CSV)
            print(f"[{round_idx:02d}/{total_rounds}] {param_name} | {section_id} | "
                  f"ARI={ARI:.4f} | SC={sil_score:.4f} | CH={ch_score:.4f} | "
                  f"({time.time() - t0:.0f}s)")

        except Exception as e:
            print(f"  !!! Failed: {param_name} | {section_id}: {e}")
            summary_rows.append({
                "param_set": param_name,
                "section_id": section_id,
                "ARI": None, "SC": None, "CH": None,
            })
            save_progress(summary_rows, RESULT_CSV)
        finally:
            gc.collect()
```

Because `save_progress` writes the full table after every round, you can stop the search at any time and restart it later; completed rounds will be skipped and only the missing ones re-run.

## Rank and select the best parameters

After all rounds finish, failed rounds are dropped and the remaining rows are ranked. Within each parameter set, sections are ranked by SC and CH in descending order; the two ranks are averaged into `mean_rank`. For each section, the parameter set with the smallest `mean_rank` is chosen. Rows that tie for the minimum are all kept.

```python
final_df = pd.read_csv(RESULT_CSV).dropna(subset=["SC", "CH"])

if not final_df.empty:
    final_df["SC_rank"] = final_df.groupby("param_set")["SC"].rank(
        ascending=False, method="min")
    final_df["CH_rank"] = final_df.groupby("param_set")["CH"].rank(
        ascending=False, method="min")
    final_df["mean_rank"] = (final_df["SC_rank"] + final_df["CH_rank"]) / 2

    min_rank = final_df.groupby("section_id")["mean_rank"].transform("min")
    best_params_df = final_df[final_df["mean_rank"] == min_rank].copy()
    best_params_df = best_params_df.sort_values(
        by=["section_id", "param_set"]).reset_index(drop=True)

    best_params_df.to_csv(
        os.path.join(base_dir, "best_params_per_section.csv"), index=False)
    final_df.to_csv(
        os.path.join(base_dir, "summary_all_with_ranks.csv"), index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(best_params_df.to_string(index=False))
```

## Output files

The search writes three CSV files under `results/DLPFC/GAT-GAN/grid_search/`:

| File                          | Content                                                                                                                    |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `summary_all.csv`             | One row per parameter-set/section round with ARI, SC and CH; updated after every round and used for resuming.              |
| `summary_all_with_ranks.csv`  | The same table with `SC_rank`, `CH_rank` and `mean_rank` added.                                                            |
| `best_params_per_section.csv` | The winning parameter set for each section (including ties). This is the source of the `param_mapping` used in Tutorial 1. |


## Apply the selected parameters

Read the winning combinations and plug them into the workflow of Tutorial 1. The CSV records each winner by its `param_set` name; use that name to look up the parameter values from `PARAM_SETS`:

```python
best_df = pd.read_csv(
    os.path.join(base_dir, "best_params_per_section.csv"))
params_by_name = dict(PARAM_SETS)

param_mapping = {
    row["section_id"]: params_by_name[row["param_set"]]
    for _, row in best_df.iterrows()
}
```

Each value in `param_mapping` is a dictionary such as `dict(dim1=60, dim2=470, cy_num=70, gloss_weight=10)`, ready to pass to `train_GATGAN`. If a section appears more than once because of a tie, keep any one of the tied rows. The number of clusters is still five for `151669`, `151670`, `151671` and `151672`, and seven for the remaining sections.
