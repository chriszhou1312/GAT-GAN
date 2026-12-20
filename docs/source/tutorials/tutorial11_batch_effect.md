# Tutorial 11: Batch effect evaluation on DLPFC sections

This tutorial applies GAT-GAN and Harmony to four DLPFC sections treated as separate batches. Batch mixing is measured with iLISI and cell-type fidelity with cLISI.

## Dataset

The section data consists of four Visium sections, each with a count matrix, spatial coordinates, and a ground-truth label table. The data can be downloaded from [Google Drive](https://drive.google.com/file/d/11cgfq5hqXMhnLDkGCzyHsrLjclAalyIB/view?usp=drive_link).

```text
Data/
├── 151673/
│   ├── filtered_feature_bc_matrix.h5
│   └── 151673_truth.txt
├── 151674/
├── 151675/
└── 151676/
```

## Load and align the sections

Disable eager execution, set the R environment, and read each section. Assign a batch label and ground-truth labels, drop spots with missing labels, align coordinates to section 151673, and add a section suffix to barcodes.

```python
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import anndata
import scipy.sparse as sp
import harmonypy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

import GATGAN

os.environ["R_HOME"] = r"D:\R\R-4.3.1"
os.environ["R_USER"] = r"D:\anaconda\Lib\site-packages\rpy2"

save_dir = os.path.join(".", "results", "DLPFC_Batch", "GAT-GAN")
os.makedirs(save_dir, exist_ok=True)

section_ids = ["151673", "151674", "151675", "151676"]
target_x_mean = 6983.16
target_y_mean = 6688.21

adatas = []
for i, section_id in enumerate(tqdm(section_ids, desc="Processing datasets")):
    input_dir = os.path.join("Data", section_id)
    adata = sc.read_visium(path=input_dir, count_file="filtered_feature_bc_matrix.h5")
    adata.var_names_make_unique()
    adata.obs["batch"] = f"batch_{i}"

    ann_file = os.path.join(input_dir, f"{section_id}_truth.txt")
    ann_df = pd.read_csv(ann_file, sep="\t", header=None, index_col=0)
    ann_df.columns = ["Ground Truth"]
    adata.obs["Ground Truth"] = ann_df.loc[adata.obs_names, "Ground Truth"]
    adata = adata[~pd.isnull(adata.obs["Ground Truth"])].copy()

    if section_id != "151673":
        coords = adata.obsm["spatial"]
        delta_x = int(round(target_x_mean - np.mean(coords[:, 0])))
        delta_y = int(round(target_y_mean - np.mean(coords[:, 1])))
        coords[:, 0] += delta_x
        coords[:, 1] += delta_y

    adata.obs_names = [f"{name}_{section_id}" for name in adata.obs_names]
    adatas.append(adata)
```

## Merge the sections

Keep the genes shared by all sections, concatenate the expression matrices, observations, and spatial coordinates into one AnnData object, then build the spatial network and preprocess.

```python
common_genes = adatas[0].var_names
for adata in adatas[1:]:
    common_genes = common_genes.intersection(adata.var_names)

x_list = [adata[:, common_genes].X for adata in adatas]
concatenated_x = sp.vstack(x_list) if sp.issparse(x_list[0]) else np.vstack(x_list)

combined_adata = anndata.AnnData(X=concatenated_x)
combined_adata.obs = pd.concat([adata.obs for adata in adatas])
combined_adata.var_names = common_genes
combined_adata.obsm["spatial"] = np.vstack([adata.obsm["spatial"] for adata in adatas])

GATGAN.Cal_Spatial_Net(combined_adata, rad_cutoff=150)

sc.pp.normalize_total(combined_adata, target_sum=1e4)
sc.pp.log1p(combined_adata)
sc.pp.highly_variable_genes(combined_adata, flavor="seurat_v3", n_top_genes=3000)
```

## Train GAT-GAN and correct batches with Harmony

Train GAT-GAN to obtain the embeddings, then apply Harmony using the batch column.

```python
trained_adata = GATGAN.train_GATGAN(
    combined_adata,
    alpha=0,
    hidden_dims=[512, 30],
)

harmony_embeddings = harmonypy.run_harmony(
    trained_adata.obsm["GATGAN"], combined_adata.obs, "batch"
)
combined_adata.obsm["GATGAN_harmony"] = harmony_embeddings.Z_corr.T
```

## Compute iLISI and cLISI

Compute iLISI for batch mixing and cLISI for cell-type fidelity, normalize both to 0–1, save the scores to CSV, and plot a boxplot.

```python
x_lisi = combined_adata.obsm["GATGAN_harmony"]
metadata = combined_adata.obs[["batch", "Ground Truth"]]

iLISI_scores = harmonypy.compute_lisi(x_lisi, metadata, ["batch"])[:, 0]
cLISI_scores = harmonypy.compute_lisi(x_lisi, metadata, ["Ground Truth"])[:, 0]

batch_num = len(section_ids)
type_num = metadata["Ground Truth"].nunique()
normalized_iLISI = (iLISI_scores - 1) / (batch_num - 1)
normalized_cLISI = 1 - (cLISI_scores - 1) / (type_num - 1)

df_lisi = pd.concat(
    [
        pd.DataFrame({"method": "GAT-GAN", "type": "iLISI", "value": normalized_iLISI}),
        pd.DataFrame({"method": "GAT-GAN", "type": "cLISI", "value": normalized_cLISI}),
    ],
    ignore_index=True,
)
df_lisi.to_csv(os.path.join(save_dir, "GATGAN_LISI_scores.csv"), index=False)

plt.figure(figsize=(10, 6))
sns.boxplot(x="type", y="value", data=df_lisi, palette="Set2")
sns.stripplot(x="type", y="value", data=df_lisi, color="black", alpha=0.3, jitter=True)
plt.ylim(0, 1)
plt.title("Normalized LISI Scores for GAT-GAN")
plt.ylabel("Normalized Score")
plt.xlabel("Metric")
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "GATGAN_LISI_scores.png"), dpi=300)
plt.close()
```

## Visualize UMAP

Compute UMAP on the corrected embeddings and save a two-panel figure colored by ground truth and by batch.

```python
sc.pp.neighbors(combined_adata, use_rep="GATGAN_harmony", metric="cosine")
sc.tl.umap(combined_adata)

sc.set_figure_params(figsize=(8, 6), dpi=300, fontsize=18, dpi_save=300)
fig, axes = plt.subplots(2, 1, figsize=(11, 13))
for ax, color, title in zip(
    axes,
    ["Ground Truth", "batch"],
    ["UMAP by cluster", "UMAP by dataset"],
):
    sc.pl.umap(
        combined_adata,
        color=[color],
        size=15,
        ax=ax,
        frameon=False,
        show=False,
        title=title,
        legend_loc="right margin",
        legend_fontsize=14,
    )
plt.subplots_adjust(hspace=0.25, top=0.92)
fig.suptitle("GAT-GAN + Harmony", fontsize=30, fontweight="bold", y=0.97)
plt.savefig(os.path.join(save_dir, "GAT-GAN_combined_UMAP.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
```
