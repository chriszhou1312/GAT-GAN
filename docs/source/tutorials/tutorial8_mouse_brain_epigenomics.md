# Tutorial 8: Spatial domain identification on mouse brain epigenomics

This tutorial applies GAT-GAN to a mouse brain epigenomics section. LSI embeddings are used as the input features.

## Dataset

The section is the mouse brain ATAC data, stored as an .h5ad file together with a region label table. The data can be downloaded from [Google Drive](https://drive.google.com/file/d/1E2I114HuWyMuZqMSqQ89tZukQIe0ZtWs/view?usp=drive_link).

```text
Data/
└── mb/
    ├── mouse_brain_dataset_1.h5ad
    └── adata_single _slice_BrainATAC_obs_region_refined.csv
```

## Load and preprocess the data

Disable eager execution, read the data, and check that spatial coordinates are present.

```python
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import scanpy as sc
import pandas as pd
import os
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import Normalizer
from sklearn.utils.extmath import randomized_svd
from esda.moran import Moran
from esda.geary import Geary
from libpysal.weights import KNN
import matplotlib.pyplot as plt

import GATGAN

np.random.seed(2024)

adata = sc.read_h5ad("Data/mb/mouse_brain_dataset.h5ad")
true_label_df = pd.read_csv("Data/mb/adata_single _slice_BrainATAC_obs_region_refined.csv", index_col=0)

if "spatial" not in adata.obsm:
    raise KeyError("Missing spatial coordinates in the data. Please check the input file.")
```

Compute LSI embeddings with TF-IDF and randomized SVD, then apply MinMax scaling.

```python
if "highly_variable" in adata.var:
    adata_use = adata[:, adata.var["highly_variable"]]
else:
    adata_use = adata

X = adata_use.X
idf = X.shape[0] / X.sum(axis=0)
if hasattr(X, "tocsc"):
    tf = X.multiply(1 / X.sum(axis=1))
    X_tfidf = tf.multiply(idf)
else:
    tf = X / X.sum(axis=1, keepdims=True)
    X_tfidf = tf * idf

X_norm = Normalizer(norm="l1").fit_transform(X_tfidf)
X_norm = np.log1p(X_norm * 1e4)
U, S, V = randomized_svd(X_norm, n_components=50, random_state=42)
X_lsi = U

X_lsi -= X_lsi.mean(axis=1, keepdims=True)
X_lsi /= X_lsi.std(axis=1, ddof=1, keepdims=True)
adata.obsm["X_lsi"] = X_lsi[:, 1:]

adata_lsi = sc.AnnData(adata.obsm["X_lsi"], obs=adata.obs, obsm=adata.obsm)

X_scaled = adata_lsi.X
min_vals = X_scaled.min(axis=1, keepdims=True)
max_vals = X_scaled.max(axis=1, keepdims=True)
range_vals = max_vals - min_vals
range_vals[range_vals == 0] = 1.0
adata_lsi.X = (X_scaled - min_vals) / range_vals * 10.0
```

## Train GAT-GAN

Build a KNN spatial graph, train GAT-GAN, cluster the spots with mclust, and save the clustered AnnData.

```python
n_clusters = 14
output_dir = "results/mb/GAT-GAN/downstream"
os.makedirs(output_dir, exist_ok=True)

GATGAN.Cal_Spatial_Net(adata_lsi, k_cutoff=6, model="KNN")

trained_adata = GATGAN.train_GATGAN(
    adata_lsi,
    is_gpca=False,
    alpha=0,
    hidden_dims=[512, 30],
    hidden_dims_dis=[512],
    n_clusters=n_clusters,
    cy_num=30,
    gloss_weight=10
)

clustered_adata = GATGAN.mclust_R(
    trained_adata,
    used_obsm="GATGAN",
    num_cluster=n_clusters
)

clustered_adata.write_h5ad("results/mb/GAT-GAN/downstream/clustered_adata.h5ad")
```

## Evaluate the results

Compute the internal clustering metrics and the spatial autocorrelation metrics for the embeddings and cluster labels.

```python
embeddings = clustered_adata.obsm["GATGAN"]
labels = clustered_adata.obs["mclust"].astype("category").cat.codes

SC = silhouette_score(embeddings, labels)
DB = davies_bouldin_score(embeddings, labels)
CH = calinski_harabasz_score(embeddings, labels)

coords = adata_lsi.obsm["spatial"]
w = KNN.from_array(coords, k=6)
w.transform = "r"

moran_list, geary_list = [], []
for i in range(embeddings.shape[1]):
    moran = Moran(embeddings[:, i], w)
    geary = Geary(embeddings[:, i], w)
    moran_list.append(moran.I)
    geary_list.append(geary.C)
Moran_I_emb = np.mean(moran_list)
Geary_C_emb = np.mean(geary_list)

labels_np = labels.values if hasattr(labels, "values") else labels
Moran_I_label = Moran(labels_np, w).I
Geary_C_label = Geary(labels_np, w).C
```

## Visualize the results

Save the spatial clustering map.

```python
adata.obs["cluster"] = clustered_adata.obs["mclust"].values

plt.rcParams["figure.figsize"] = (3, 3)
plt.rcParams["axes.titlesize"] = 16
sc.pl.embedding(
    clustered_adata,
    basis="spatial",
    color=["mclust"],
    title=["GAT-GAN"],
    show=False,
    frameon=False
)
spatial_path = os.path.join(output_dir, "spatial.png")
plt.savefig(spatial_path, bbox_inches="tight", dpi=300)
plt.close()
```
