# Tutorial 10: Spatial domain identification on pig embryo

This tutorial applies GAT-GAN to a pig embryo metabolomics section.

## Dataset

The section is the pig embryo metabolomics data, stored as an .h5ad file. The data can be downloaded from [Google Drive](https://drive.google.com/file/d/1E2I114HuWyMuZqMSqQ89tZukQIe0ZtWs/view?usp=drive_link).

```text
Data/
└── pig_embryo_dataset.h5ad
```

## Load and preprocess the data

Disable eager execution, set the R environment, read the data, and select highly variable genes. Then normalize and log-transform the counts.

```python
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import scanpy as sc
import os
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from esda.moran import Moran
from esda.geary import Geary
from libpysal.weights import KNN
import matplotlib.pyplot as plt

import GATGAN

np.random.seed(2024)

os.environ["R_HOME"] = r"D:\R\R-4.3.1"
os.environ["R_USER"] = r"D:\anaconda\Lib\site-packages\rpy2"

n_clusters = 8
output_dir = os.path.join(".", "results", "pig_embryo", "GAT-GAN")
os.makedirs(output_dir, exist_ok=True)

adata = sc.read_h5ad("Data/pig_embryo_dataset.h5ad")

sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
adata = adata[:, adata.var["highly_variable"]].copy()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
```

## Train GAT-GAN

Build a radius-based spatial graph, train GAT-GAN with 8 clusters, cluster the spots with mclust, and save the clustered AnnData.

```python
GATGAN.Cal_Spatial_Net(adata, rad_cutoff=1.5, model="Radius")

trained_adata = GATGAN.train_GATGAN(
    adata,
    is_gpca=False,
    alpha=0,
    hidden_dims=[512, 30],
    hidden_dims_dis=[512],
    n_clusters=n_clusters,
    cy_num=30,
    gloss_weight=10,
    use_lsi=False,
    save_reconstrction=True
)

clustered_adata = GATGAN.mclust_R(
    trained_adata,
    used_obsm="GATGAN",
    num_cluster=n_clusters
)

save_path = os.path.join(output_dir, "clustered_adata.h5ad")
clustered_adata.write_h5ad(save_path)
```

## Evaluate the results

Compute the internal clustering metrics and the spatial autocorrelation metrics for the embeddings and cluster labels.

```python
embeddings = clustered_adata.obsm["GATGAN"]
labels = clustered_adata.obs["mclust"].astype("category").cat.codes

SC = silhouette_score(embeddings, labels)
DB = davies_bouldin_score(embeddings, labels)
CH = calinski_harabasz_score(embeddings, labels)

if "spatial" not in adata.obsm:
    raise KeyError("Missing spatial key in adata.obsm, cannot calculate spatial metrics.")

coords = adata.obsm["spatial"]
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

labels_np = labels.values if hasattr(labels, "values") else np.array(labels)
Moran_I_label = Moran(labels_np, w).I
Geary_C_label = Geary(labels_np, w).C
```

## Visualize the results

Save the spatial clustering map.

```python
plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.embedding(
    clustered_adata,
    basis="spatial",
    color=["mclust"],
    title=[f"GAT-GAN"],
    show=False,
    frameon=False
)
spatial_path = os.path.join(output_dir, "spatial.png")
plt.savefig(spatial_path, bbox_inches="tight", dpi=300)
plt.close()
```
