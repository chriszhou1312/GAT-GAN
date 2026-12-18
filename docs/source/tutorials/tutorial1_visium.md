# Tutorial 1: Spatial domain identification on 10X Visium

This tutorial shows how to use GAT-GAN to identify spatial domains on the human dorsolateral prefrontal cortex (DLPFC) Visium dataset. We use section `151673` as a worked example: load the data, train GAT-GAN, cluster the spots with `mclust`, and evaluate the result against the manual layer annotation with the Adjusted Rand Index (ARI).

## Dataset

The DLPFC dataset contains 12 Visium sections from three donors, each with a manual annotation of the cortical layers that serves as ground truth. The data are released by the Lieber Institute for Brain Development and described in the [spatialLIBD project](https://research.libd.org/spatialLIBD/).

The raw Space Ranger output for each section can be downloaded from AWS, for example section `151673`:

```text
https://spatial-dlpfc.s3.us-east-2.amazonaws.com/h5/151673_filtered_feature_bc_matrix.h5
```

Replace `151673` with any of the other section IDs to download the remaining samples. The spot-level manual annotation used as ground truth is available through the `spatialLIBD` R/Bioconductor package (`fetch_data(type = "spe")`).

Place each section in its own directory with the following layout:

```text
Data/
└── 151673/
    ├── filtered_feature_bc_matrix.h5
    ├── spatial/
    └── 151673_truth.txt
```

`151673_truth.txt` is a tab-separated file of manual layer labels indexed by spot barcode.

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

tf.compat.v1.disable_eager_execution()

np.random.seed(2024)

os.environ["R_HOME"] = "/path/to/R-4.3.1"              # e.g. D:\R\R-4.3.1 on Windows
os.environ["R_USER"] = "/path/to/site-packages/rpy2"   # e.g. D:\anaconda\Lib\site-packages\rpy2

import GATGAN
```

Set the section to analyze with its hyperparameters, and create the directories where the figures will be saved.

```python
section_id = "151673"
dim1, dim2, cy_num, gloss_weight = 60, 470, 70, 10

base_dir = os.path.join(".", "results", "DLPFC", "GAT-GAN", "test_visualization")
umap_dir = os.path.join(base_dir, "UMAP")
spatial_dir = os.path.join(base_dir, "spatial")
paga_dir = os.path.join(base_dir, "PAGA")

os.makedirs(umap_dir, exist_ok=True)
os.makedirs(spatial_dir, exist_ok=True)
os.makedirs(paga_dir, exist_ok=True)
```

Read a section with `sc.read_visium`, select highly variable genes, normalize and log-transform the counts.

```python
input_dir = os.path.join("Data", section_id)

adata = sc.read_visium(path=input_dir, count_file="filtered_feature_bc_matrix.h5")
adata.var_names_make_unique()

sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
```

Load the manual layer annotation into `adata.obs["Ground Truth"]` so we can evaluate the clustering later.

```python
ann_file = os.path.join("Data", section_id, f"{section_id}_truth.txt")
ann = pd.read_csv(ann_file, sep="\t", header=None, index_col=0)
ann.columns = ["Ground Truth"]
adata.obs["Ground Truth"] = ann.loc[adata.obs_names, "Ground Truth"]
```

## Train GAT-GAN

Build the spatial neighbor graph, then train GAT-GAN. Each DLPFC section uses its own hyperparameters; for `151673` we use `dim1=60`, `dim2=470`, `cy_num=70` and `gloss_weight=10`, with seven clusters for the six cortical layers plus white matter. See [Hyperparameters for other sections](#hyperparameters-for-other-sections) for the full parameter table.

```python
n_clusters = 7

GATGAN.Cal_Spatial_Net(adata, rad_cutoff=150)

trained_adata = GATGAN.train_GATGAN(
    adata,
    alpha=0,
    hidden_dims=[dim2, dim1, 30],    # [470, 60, 30]
    hidden_dims_dis=[dim1, dim2],    # [60, 470]
    n_clusters=n_clusters,
    cy_num=cy_num,
    gloss_weight=gloss_weight,
)
```

## Cluster and evaluate

`mclust_R` assigns the final domain labels from the learned embedding. We compare them with the manual annotation using ARI, and report three internal clustering metrics computed on the embedding.

```python
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

clustered_adata = GATGAN.mclust_R(
    trained_adata, used_obsm="GATGAN", num_cluster=n_clusters
)

features = clustered_adata.obsm["STAGATE"]
labels = clustered_adata.obs["mclust"].astype(int).values

obs_df = clustered_adata.obs.dropna()
ARI = adjusted_rand_score(obs_df["mclust"], obs_df["Ground Truth"])

print(f"Adjusted Rand Index (ARI) for {section_id}: {ARI:.4f}")
print(f"    Silhouette Score: {silhouette_score(features, labels):.4f}")
print(f"    Calinski-Harabasz Score: {calinski_harabasz_score(features, labels):.4f}")
print(f"    Davies-Bouldin Score: {davies_bouldin_score(features, labels):.4f}")
```

## Visualize and save the results

Plot the learned domains in UMAP and in tissue space, and compare them with the manual annotation using a PAGA plot. Each figure is saved to the corresponding subdirectory under `results/DLPFC/GAT-GAN/test_visualization`.

UMAP:

```python
sc.pp.neighbors(clustered_adata, use_rep="STAGATE")
sc.tl.umap(clustered_adata)

plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.umap(clustered_adata, color=["mclust", "Ground Truth"],
           title=[f"GAT-GAN (ARI={ARI:.2f})", "Ground Truth"], show=False)
plt.savefig(os.path.join(umap_dir, f"{section_id}.png"), bbox_inches="tight", dpi=300)
plt.close()
```

Manual layer annotation in tissue space:

```python
plt.rcParams["figure.figsize"] = (5, 3)
adata_filtered = clustered_adata[~clustered_adata.obs["Ground Truth"].isna()].copy()

sc.pl.spatial(adata_filtered, color="Ground Truth", title="Ground Truth", show=False,
              legend_loc="right margin", legend_fontsize=8)
plt.gca().set_xlabel("")
plt.gca().set_ylabel("")
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.savefig(os.path.join(spatial_dir, f"{section_id}_Ground_Truth.png"), bbox_inches="tight", dpi=300)
plt.close()
```

Predicted spatial domains:

```python
plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.spatial(clustered_adata, color="mclust", title=f"GAT-GAN (ARI={ARI:.3f})",
              show=False, legend_loc=None)
plt.gca().set_xlabel("")
plt.gca().set_ylabel("")
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.savefig(os.path.join(spatial_dir, f"{section_id}_GAT-GAN.png"), bbox_inches="tight", dpi=300)
plt.close()
```

PAGA comparison:

```python
used_adata = clustered_adata[pd.notna(clustered_adata.obs["Ground Truth"]), :]
sc.tl.paga(used_adata, groups="Ground Truth")

plt.rcParams["figure.figsize"] = (4, 3)
sc.pl.paga_compare(used_adata, legend_fontsize=10, frameon=False, size=20,
                   title=f"{section_id}_GAT-GAN", legend_fontoutline=2, show=False)
plt.savefig(os.path.join(paga_dir, f"{section_id}.png"), bbox_inches="tight", dpi=300)
plt.close()
```

## Hyperparameters for other sections

The 12 sections use different hyperparameters. To analyze another section, change `section_id` and set the matching `(dim1, dim2, cy_num, gloss_weight)` from the table below. Note that four sections are annotated with five domains rather than seven.

```python
param_mapping = {
    # section: (dim1, dim2, cy_num, gloss_weight)
    "151673": (60, 470, 70, 10),
    "151674": (60, 470, 70, 10),
    "151675": (60, 470, 70, 10),
    "151507": (130, 340, 10, 600),
    "151509": (130, 340, 10, 600),
    "151510": (130, 340, 10, 600),
    "151669": (90, 500, 20, 50),
    "151670": (140, 290, 50, 50),
    "151508": (120, 290, 30, 90),
    "151671": (120, 290, 30, 90),
    "151672": (120, 290, 30, 90),
    "151676": (120, 290, 30, 90),
}
```

The number of clusters is seven for most sections and five for `151669`, `151670`, `151671` and `151672`:

```python
n_clusters = 5 if section_id in ["151669", "151670", "151671", "151672"] else 7
```

## Expected output

GAT-GAN produces spatial domains that closely follow the cortical layers of the DLPFC. Section `151673` typically reaches an ARI of about 0.6 against the manual annotation. The spatial plot shows contiguous layers rather than scattered clusters, and the PAGA plot shows how the predicted domains relate to the manual layers. All figures are written to `results/DLPFC/GAT-GAN/test_visualization/`.
