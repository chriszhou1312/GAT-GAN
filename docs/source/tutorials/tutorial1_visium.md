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

Set the R environment before importing GAT-GAN, because `mclust` is called through `rpy2`. Adjust the paths to your own installation.

```python
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import tensorflow as tf

# Disable eager execution before importing GAT-GAN
tf.compat.v1.disable_eager_execution()

np.random.seed(2024)

os.environ["R_HOME"] = "/path/to/R-4.3.1"              # e.g. D:\R\R-4.3.1 on Windows
os.environ["R_USER"] = "/path/to/site-packages/rpy2"   # e.g. D:\anaconda\Lib\site-packages\rpy2

import GATGAN
```

Read a section with `sc.read_visium`, select highly variable genes, normalize and log-transform the counts.

```python
section_id = "151673"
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

Build the spatial neighbor graph, then train GAT-GAN inside a TensorFlow graph and session. Each DLPFC section uses its own hyperparameters; for `151673` we use `dim1=60`, `dim2=470`, `cy_num=70` and `gloss_weight=10`, with seven clusters for the six cortical layers plus white matter. See [Processing all DLPFC sections](#processing-all-dlpfc-sections) for the full parameter table.

```python
dim1, dim2, cy_num, gloss_weight = 60, 470, 70, 10
n_clusters = 7

GATGAN.Cal_Spatial_Net(adata, rad_cutoff=150)

graph = tf.Graph()
with graph.as_default():
    with tf.compat.v1.Session(graph=graph) as sess:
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

obs_df = clustered_adata.obs.dropna()
ARI = adjusted_rand_score(obs_df["mclust"], obs_df["Ground Truth"])

features = clustered_adata.obsm["STAGATE"]
labels = clustered_adata.obs["mclust"].astype(int).values
print(f"ARI:               {ARI:.4f}")
print(f"Silhouette:        {silhouette_score(features, labels):.4f}")
print(f"Calinski-Harabasz: {calinski_harabasz_score(features, labels):.4f}")
print(f"Davies-Bouldin:    {davies_bouldin_score(features, labels):.4f}")
```

## Visualize the results

Plot the Gaussian mixtures in the latent space before (GAT only) and after (GAT-GAN) adversarial training, then visualize the learned domains in UMAP and in tissue space.

```python
GATGAN.plot_gaussian_distribution(
    embeddings=trained_adata.uns["before_test_z"],
    means=trained_adata.uns["before_means"],
    covariances=trained_adata.uns["before_covariances"],
    labels=trained_adata.uns["before_cluster_labels"],
    title=f"{section_id} | GAT",
    n_std=2.0,
)

GATGAN.plot_gaussian_distribution(
    embeddings=clustered_adata.obsm["STAGATE"],
    means=clustered_adata.uns["after_means"],
    covariances=clustered_adata.uns["after_covariances"],
    labels=clustered_adata.uns["after_cluster_labels"],
    title=f"{section_id} | GAT-GAN",
    n_std=2.0,
)

sc.pp.neighbors(clustered_adata, use_rep="STAGATE")
sc.tl.umap(clustered_adata)
sc.pl.umap(clustered_adata, color=["mclust", "Ground Truth"], show=False)

sc.pl.spatial(clustered_adata, color="mclust", title=f"GAT-GAN (ARI={ARI:.3f})", show=False)
```

To save the figures instead of displaying them, pass `show=False` and call `plt.savefig`:

```python
sc.pl.spatial(clustered_adata, color="mclust", show=False)
plt.savefig(f"{section_id}_GAT-GAN.png", bbox_inches="tight", dpi=300)
plt.close()
```

## Processing all DLPFC sections

The 12 sections use different hyperparameters and are best stored in a dictionary. Loop over it to run the same workflow on every section. Note that four sections are annotated with five domains rather than seven.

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

for section_id, (dim1, dim2, cy_num, gloss_weight) in param_mapping.items():
    n_clusters = 5 if section_id in ["151669", "151670", "151671", "151672"] else 7
    # Repeat the load, preprocess, train, cluster and visualize steps above.
```

## Expected output

GAT-GAN produces spatial domains that closely follow the cortical layers of the DLPFC. Section `151673` typically reaches an ARI of about 0.6 against the manual annotation. The Gaussian plots show the latent embeddings becoming more compact and better separated after adversarial training, and the spatial plot shows contiguous layers rather than scattered clusters.
