# Tutorial 1: Spatial domain identification on 10X Visium

This is a starter template. Replace the placeholders below with your own reproducible example.

## Goal

Identify spatial domains on a 10X Visium section using GAT-GAN.

## Dataset

TODO: describe the dataset, download link, accession number and expected file name.

For example:

```text
Dataset: human dorsolateral prefrontal cortex Visium section
Source: TODO
File: sample.h5ad
```

## Steps

1. Load the `h5ad` file.
2. Normalize and select highly variable genes.
3. Build the spatial neighbor graph.
4. Train GAT-GAN.
5. Assign cluster labels to `adata.obs`.
6. Visualize the spatial domains.

```python
import scanpy as sc

adata = sc.read_h5ad("sample.h5ad")

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=3000)
```

```python
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()

from GATGAN.utils import Cal_Spatial_Net, Stats_Spatial_Net
from GATGAN.Train_GATGAN import train_GATGAN

Cal_Spatial_Net(adata, rad_cutoff=150)
Stats_Spatial_Net(adata)

adata = train_GATGAN(
    adata,
    n_clusters=7,
    key_added="GATGAN",
    data_type="Visium",
)

adata.obs["GATGAN_domain"] = adata.uns["before_cluster_labels"].astype(str)

sc.pl.spatial(adata, color="GATGAN_domain", spot_size=1.5)
```

## Expected output

TODO: insert the final spatial plot and a short interpretation.
