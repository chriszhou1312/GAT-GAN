# Tutorial 6: Spatial domain identification on Stereo-seq mouse olfactory bulb

This tutorial applies GAT-GAN to a Stereo-seq section of the mouse olfactory bulb. The data is built from raw count and coordinate tables rather than an .h5ad file.

## Dataset

The section is the Stereo-seq mouse olfactory bulb dataset from [SEDR](https://github.com/JinmiaoChenLab/SEDR_analyses), originally from Chen et al., *Cell* (2022). It consists of a count matrix, a spot coordinate table, and a list of barcodes kept after tissue filtering. The data can be downloaded from [Google Drive](https://drive.google.com/file/d/1FcQ3yNMCbdgsOvIz20yKcEKhj4GYfJLp/view?usp=drive_link).

```text
Data/
└── Stereo-seq_MoB/
    ├── RNA_counts.tsv
    ├── position.tsv
    └── used_barcodes.txt
```

## Load and preprocess the data

Disable eager execution, then read the count matrix and coordinates and build an AnnData object. The coordinates are placed in adata.obsm["spatial"].

```python
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

import pandas as pd
import numpy as np
import scanpy as sc
import os
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

import GATGAN

base_dir = "results/Stereo/GAT-GAN"
overview_dir = os.path.join(base_dir, "overview")
os.makedirs(overview_dir, exist_ok=True)

counts_file = os.path.join("Data/Stereo-seq_MoB/RNA_counts.tsv")
coor_file = os.path.join("Data/Stereo-seq_MoB/position.tsv")

counts = pd.read_csv(counts_file, sep="\t", index_col=0)
coor_df = pd.read_csv(coor_file, sep="\t")

counts.columns = ["Spot_" + str(x) for x in counts.columns]
coor_df.index = coor_df["label"].map(lambda x: "Spot_" + str(x))
coor_df = coor_df.loc[:, ["x", "y"]]

adata = sc.AnnData(counts.T)
adata.var_names_make_unique()

coor_df = coor_df.loc[adata.obs_names, ["y", "x"]]
adata.obsm["spatial"] = coor_df.to_numpy()
sc.pp.calculate_qc_metrics(adata, inplace=True)
```

Keep only the barcodes inside the main tissue area, then filter genes and normalize the counts.

```python
used_barcode = pd.read_csv(
    os.path.join("Data/Stereo-seq_MoB/used_barcodes.txt"), sep="\t", header=None)
used_barcode = used_barcode[0]
adata = adata[used_barcode,]

sc.pp.filter_genes(adata, min_cells=50)

sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
```

## Train GAT-GAN

Build the spatial neighbor graph, train GAT-GAN with data_type="Stereo", and cluster the spots with mclust.

```python
GATGAN.Cal_Spatial_Net(adata, rad_cutoff=50)

adata = GATGAN.train_GATGAN(
    adata, is_gpca=False, alpha=0, hidden_dims=[512, 30],
    hidden_dims_dis=[512], n_clusters=7,
    cy_num=30, gloss_weight=1000, data_type="Stereo")

    adata = GATGAN.mclust_R(adata, used_obsm="GATGAN", num_cluster=adata.uns["n_clusters"])
    adata.obs["mclust"] = adata.obs["mclust"].astype("category")
```

## Visualize the results

Plot the spatial map of the identified domains and save it to the output directory.

```python
plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.embedding(adata, basis="spatial", color="mclust", s=6, show=False, title="GAT-GAN")
ax = plt.gca()
ax.set_title("GAT-GAN", fontsize=16, pad=10)
for spine in ["top", "right", "left", "bottom"]:
    ax.spines[spine].set_visible(False)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticks([])
ax.set_yticks([])

leg = ax.get_legend()
if leg is not None:
    leg.remove()

handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels,
          bbox_to_anchor=(0.5, 0.02),
          loc="upper center",
          ncol=4,
          frameon=False,
          columnspacing=0.8,
          fontsize=14)

plt.savefig(os.path.join(overview_dir, "GATGAN_Stereo-seq_MoB_clusters.png"),
            dpi=300, bbox_inches="tight")
plt.close()
```
