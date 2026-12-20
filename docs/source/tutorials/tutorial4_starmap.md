# Tutorial 4: Spatial domain identification on STARmap

This tutorial applies GAT-GAN to a STARmap section of the mouse visual cortex.

## Dataset

The section is the STARmap mouse visual cortex dataset from Wang et al., *Science* (2018). It is provided as an .h5ad file with the manual layer labels stored in adata.obs["label"]. The data can be downloaded from [Google Drive](https://drive.google.com/file/d/1FcQ3yNMCbdgsOvIz20yKcEKhj4GYfJLp/view?usp=drive_link) or from [Zenodo](https://zenodo.org/records/15599070).

```text
Data/
└── STARmap/
    └── STARmap_20180505_BY3_1k.h5ad
```

## Load and preprocess the data

Set the R environment and disable eager execution before importing GAT-GAN. Adjust the R paths to your own installation.

```python
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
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

Read the .h5ad file, select highly variable genes, and normalize and log-transform the counts.

```python
output_dir = os.path.join(".", "results", "STARmap", "GATGAN")
os.makedirs(output_dir, exist_ok=True)

section_id = "STARmap"
input_dir = os.path.join("Data", section_id)
n_clusters = 7

adata = sc.read(os.path.join(input_dir, "STARmap_20180505_BY3_1k.h5ad"))

sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
```

## Train GAT-GAN

Build the spatial neighbor graph, train GAT-GAN, and cluster the spots into seven domains.

```python
GATGAN.Cal_Spatial_Net(adata, rad_cutoff=400)

adata = GATGAN.train_GATGAN(
    adata, is_gpca=False, alpha=0, hidden_dims=[512, 30],
    hidden_dims_dis=[512], n_clusters=n_clusters,
    cy_num=10, gloss_weight=1)

adata = GATGAN.mclust_R(adata, used_obsm="GATGAN", num_cluster=n_clusters)
```

## Evaluate the clustering

Compute ARI against the layer labels in adata.obs["label"].

```python
ARI = adjusted_rand_score(adata.obs["label"], adata.obs["mclust"])
print(f"ARI={ARI}")
```

## Visualize the results

Plot the predicted domains and the layer labels on the spatial coordinates, and save both figures.

```python
plt.rcParams["figure.figsize"] = (5, 3)
sc.pl.embedding(adata, basis="spatial", color="mclust", s=20, show=False)
ax = plt.gca()
ax.set_title(f"GAT-GAN(ARI={ARI:.3f})", fontsize=18)
for spine in ["top", "right", "left", "bottom"]:
    ax.spines[spine].set_visible(False)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticks([])
ax.set_yticks([])
leg = ax.get_legend()
if leg is not None:
    ax.legend(bbox_to_anchor=(0.5, 0), loc="upper center",
              ncol=min(len(adata.obs["mclust"].unique()), 4),
              frameon=False, fontsize=16)
plt.tight_layout()
plt.subplots_adjust(bottom=0.07)
plt.savefig(os.path.join(output_dir, "GATGAN_spatial_mclust_1.png"),
            dpi=300, bbox_inches="tight")
plt.close()

plt.rcParams["figure.figsize"] = (5, 3)
sc.pl.embedding(adata, basis="spatial", color="label", s=20, show=False,
                title="Ground Truth")
ax = plt.gca()
ax.set_title("Ground Truth(STARmap)", fontsize=18)
for spine in ["top", "right", "left", "bottom"]:
    ax.spines[spine].set_visible(False)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticks([])
ax.set_yticks([])
leg = ax.get_legend()
if leg is not None:
    ax.legend(bbox_to_anchor=(0.5, 0), loc="upper center",
              ncol=min(len(adata.obs["label"].unique()), 4),
              frameon=False, fontsize=16)
plt.tight_layout()
plt.subplots_adjust(bottom=0.07)
plt.savefig(os.path.join(output_dir, "GATGAN_spatial_ground_truth.png"),
            dpi=300, bbox_inches="tight")
plt.close()
```
