# Tutorial 3: Spatial domain identification on human breast cancer

This tutorial applies GAT-GAN to a 10X Visium section of human breast cancer. It follows the same overall workflow as [Tutorial 1](tutorial1_visium.md) — load the data, train GAT-GAN, cluster the spots and evaluate against an annotation — but uses a KNN spatial network and a wider network architecture suited to this dataset.

## Dataset

The breast cancer section comes from the CytAssist FFPE human breast cancer Visium dataset released by 10X Genomics and described in Janesick et al., *Nature Communications* (2023). The raw Space Ranger output can be downloaded from the 10X data portal:

```text
https://cf.10xgenomics.com/samples/spatial-exp/2.0.0/CytAssist_FFPE_Human_Breast_Cancer/CytAssist_FFPE_Human_Breast_Cancer_filtered_feature_bc_matrix.h5
https://cf.10xgenomics.com/samples/spatial-exp/2.0.0/CytAssist_FFPE_Human_Breast_Cancer/CytAssist_FFPE_Human_Breast_Cancer_spatial.tar.gz
```

Place the files in a directory named after the section, together with a tab-separated annotation file. The annotation contains a column `fine_annot_type` holding the reference label for each spot.

```text
Data/
└── Human_Breast_Cancer/
    ├── filtered_feature_bc_matrix.h5
    ├── spatial/
    └── Human_Breast_Cancer_truth.tsv
```

## Load and preprocess the data

Set the R environment before importing GAT-GAN, because `mclust` is called through `rpy2`. Eager execution must be disabled before importing the model. Adjust the R paths to your own installation.

```python
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics.cluster import adjusted_rand_score
import GATGAN

tf.compat.v1.disable_eager_execution()
np.random.seed(2024)

os.environ["R_HOME"] = "/path/to/R-4.3.1"              # e.g. D:\R\R-4.3.1 on Windows
os.environ["R_USER"] = "/path/to/site-packages/rpy2"   # e.g. D:\anaconda\Lib\site-packages\rpy2
```

Read the section, select highly variable genes, and normalize and log-transform the counts. Unlike the DLPFC tutorial, the ground-truth file here is a TSV with a header, and the label column is `fine_annot_type`.

```python
section_id = "Human_Breast_Cancer"
input_dir = os.path.join("Data", section_id)

adata = sc.read_visium(path=input_dir, count_file="filtered_feature_bc_matrix.h5")
adata.var_names_make_unique()

sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

ann_file = os.path.join("Data", section_id, f"{section_id}_truth.tsv")
ann = pd.read_csv(ann_file, sep="\t", index_col=0)
adata.obs["Ground Truth"] = ann.loc[adata.obs_names, "fine_annot_type"]
```

Create the directories where the figures will be saved.

```python
base_dir = "results/cancer/GAT-GAN"
umap_dir = os.path.join(base_dir, "UMAP")
spatial_dir = os.path.join(base_dir, "spatial")
paga_dir = os.path.join(base_dir, "PAGA")

os.makedirs(umap_dir, exist_ok=True)
os.makedirs(spatial_dir, exist_ok=True)
os.makedirs(paga_dir, exist_ok=True)
```

## Train GAT-GAN

This dataset uses a KNN spatial network with six neighbours rather than a radius cutoff, and disables the graph PCA step with `is_gpca=False`. Twenty clusters are requested to resolve the fine annotation types.

```python
n_clusters = 20

GATGAN.Cal_Spatial_Net(adata, k_cutoff=6, model="KNN")

trained_adata = GATGAN.train_GATGAN(
    adata, is_gpca=False, alpha=0, hidden_dims=[512, 30],
    hidden_dims_dis=[512], n_clusters=n_clusters,
    cy_num=50, gloss_weight=500, dis_num=4)

clustered_adata = GATGAN.mclust_R(
    trained_adata, used_obsm="GATGAN", num_cluster=n_clusters)
```

## Evaluate the clustering

Compare the learned labels with the manual annotation using ARI on the spots that have a ground-truth label.

```python
obs_df = clustered_adata.obs.dropna()
ARI = adjusted_rand_score(obs_df["mclust"], obs_df["Ground Truth"])
print(f"Adjusted Rand Index (ARI) for {section_id}: {ARI:.4f}")
```

## Visualize the results

Compute UMAP on the learned representation and save it together with the spatial plots. The spatial plots are produced by `GATGAN.plot_map`, once for the predicted labels and once for the manual annotation.

```python
sc.pp.neighbors(clustered_adata, use_rep="STAGATE")
sc.tl.umap(clustered_adata)

plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.umap(clustered_adata, color=["mclust", "Ground Truth"],
           title=[f"GAT-GAN (ARI={ARI:.4f})", "Ground Truth"], show=False)
plt.savefig(os.path.join(umap_dir, f"{section_id}.png"), bbox_inches="tight", dpi=300)
plt.close()

for color in ["mclust", "Ground Truth"]:
    GATGAN.plot_map(
        adata=clustered_adata,
        save_path=spatial_dir,
        data_name=section_id,
        ARI=ARI,
        color=color,
        size=1.8,
        legend_loc="on data",
        legend_fontsize="xx-small",
        dpi=400,
    )
```

Finally, save a PAGA plot that compares the predicted domains with the manual annotation.

```python
used_adata = clustered_adata[pd.notna(clustered_adata.obs["Ground Truth"]), :]
sc.tl.paga(used_adata, groups="Ground Truth")
plt.rcParams["figure.figsize"] = (4, 3)
sc.pl.paga_compare(used_adata, legend_fontsize=10, frameon=False, size=20,
                   title=f"{section_id}_GAT-GAN", legend_fontoutline=2, show=False)
plt.savefig(os.path.join(paga_dir, f"{section_id}.png"), bbox_inches="tight", dpi=300)
plt.close()

print("Results saved to:", base_dir)
```
