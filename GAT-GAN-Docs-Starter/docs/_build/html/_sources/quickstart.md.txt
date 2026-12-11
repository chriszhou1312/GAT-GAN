# Quick start

This page shows the shortest path from an `AnnData` object to GAT-GAN embeddings.

## Input requirements

Your `adata` object should contain:

- an expression matrix in `adata.X`
- spatial coordinates in `adata.obsm["spatial"]`
- optionally `adata.var["highly_variable"]` for highly variable gene selection

## Run GAT-GAN

```python
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()

import scanpy as sc

from GATGAN.utils import Cal_Spatial_Net, Stats_Spatial_Net
from GATGAN.Train_GATGAN import train_GATGAN

# 1. Build the spatial neighbor graph.
Cal_Spatial_Net(adata, rad_cutoff=150)
Stats_Spatial_Net(adata)

# 2. Train GAT-GAN.
adata = train_GATGAN(
    adata,
    n_clusters=7,
    key_added="GATGAN",
    data_type="Visium",
)

# 3. Visualize the learned domains.
labels = adata.uns["before_cluster_labels"]
adata.obs["GATGAN_domain"] = labels.astype(str)

sc.pl.spatial(
    adata,
    color="GATGAN_domain",
    spot_size=1.5,
)
```

## Outputs

After training, the following fields are available:

- `adata.obsm["GATGAN"]`: learned latent embeddings
- `adata.uns["before_cluster_labels"]`: GMM cluster labels
- `adata.uns["before_means"]`: GMM component means
- `adata.uns["before_covariances"]`: GMM component covariances
- `adata.uns["before_weights"]`: GMM mixing weights

If you need attention weights or reconstructed expression, use:

```python
adata = train_GATGAN(
    adata,
    save_attention=True,
    save_reconstrction=True,
)
```

This stores attention matrices in `adata.uns["GATGAN_attention"]` and reconstructed expression in `adata.layers["GATGAN_ReX"]`.
