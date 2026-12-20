# Tutorial 9: Spatial domain identification on mouse spleen

This tutorial applies GAT-GAN to a mouse spleen section. The label column Compartment is used to compute the Adjusted Rand Index (ARI).

## Dataset

The section is the mouse spleen data, stored as an .h5ad file. The data can be downloaded from [Google Drive](https://drive.google.com/file/d/1E2I114HuWyMuZqMSqQ89tZukQIe0ZtWs/view?usp=drive_link).

```text
Data/
└── ms/
    └── mouse_spleen_dataset1.h5ad
```

## Load and preprocess the data

Disable eager execution, set the R environment, and read the data. Remove cells with missing labels and encode the labels as numeric values.

```python
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import scanpy as sc
import os
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import matplotlib.pyplot as plt

import GATGAN

np.random.seed(2024)

os.environ["R_HOME"] = r"D:\R\R-4.3.1"
os.environ["R_USER"] = r"D:\anaconda\Lib\site-packages\rpy2"

spatial_dir = os.path.join(".", "results", "ms1", "GAT-GAN")
os.makedirs(spatial_dir, exist_ok=True)

adata = sc.read_h5ad("Data/ms/mouse_spleen_dataset1.h5ad")

if "Compartment" not in adata.obs.columns:
    raise KeyError("The Compartment column was not found. Please check the column names in obs.")

true_labels_raw = adata.obs["Compartment"]

if true_labels_raw.isnull().any():
    valid_mask = ~true_labels_raw.isnull()
    adata = adata[valid_mask].copy()
    true_labels_raw = true_labels_raw[valid_mask]

le = LabelEncoder()
true_labels = le.fit_transform(true_labels_raw)
```

Apply MinMax scaling to the expression matrix.

```python
X_dense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X)
scaler = MinMaxScaler(feature_range=(0, 10))
adata.X = scaler.fit_transform(X_dense).copy()
```

## Train GAT-GAN

Build a KNN spatial graph, train GAT-GAN with 4 clusters, and cluster the spots with mclust.

```python
n_clusters = 4

GATGAN.Cal_Spatial_Net(adata, k_cutoff=50, model="KNN")

trained_adata = GATGAN.train_GATGAN(
    adata,
    is_gpca=False,
    alpha=0,
    hidden_dims=[512, 30],
    hidden_dims_dis=[512],
    n_clusters=n_clusters,
    cy_num=30,
    gloss_weight=30,
    use_lsi=False,
    n_epochs=500,
    n_epochs_2=250
)

clustered_adata = GATGAN.mclust_R(
    trained_adata,
    used_obsm="GATGAN",
    num_cluster=n_clusters
)
```

## Evaluate the results

Compute the Adjusted Rand Index against the ground-truth labels, then save the clustered AnnData.

```python
embeddings = clustered_adata.obsm["GATGAN"]
cluster_labels = clustered_adata.obs["mclust"].astype("category").cat.codes

ari = adjusted_rand_score(true_labels, cluster_labels)

clustered_adata.obs["Ground Truth"] = true_labels_raw.values

save_path = os.path.join(spatial_dir, "clustered_adata.h5ad")
clustered_adata.write_h5ad(save_path)
```

## Visualize the results

Save the spatial plot of the clustering result.

```python
plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.embedding(
    clustered_adata,
    basis="spatial",
    color=["mclust", "Ground Truth"],
    title=[f"GAT-GAN (ARI={ari:.2f})", "Ground Truth"],
    show=False,
    frameon=False
)
plt.savefig(os.path.join(spatial_dir, "spatial.png"), bbox_inches="tight", dpi=300)
plt.close()
```
