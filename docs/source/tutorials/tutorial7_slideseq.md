# Tutorial 7: Spatial domain identification on Slide-seqV2 mouse olfactory bulb

This tutorial applies GAT-GAN to a Slide-seqV2 section of the mouse olfactory bulb. The data is built from raw count and bead location tables rather than an `.h5ad` file.

## Dataset

The section is the Slide-seqV2 mouse olfactory bulb data (Puck_200127_15) from Stickels et al., *Nature Biotechnology* (2020), also used in the STAGATE tutorials. It consists of a count matrix, a bead location table, and a list of barcodes kept after tissue filtering.

```text
Data/
└── Slide-seqV2_MOB/
    ├── Puck_200127_15.digital_expression.txt
    ├── Puck_200127_15_bead_locations.csv
    └── used_barcodes.txt
```

## Load and preprocess the data

Disable eager execution, then read the count matrix and bead locations and build an `AnnData` object. The coordinates are placed in `adata.obsm["spatial"]`.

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

output_dir = os.path.join(".", "results", "Slide-seqV2_MOB", "GATGAN")
os.makedirs(output_dir, exist_ok=True)

input_dir = "Data/Slide-seqV2_MOB"
counts_file = os.path.join(input_dir, "Puck_200127_15.digital_expression.txt")
coor_file = os.path.join(input_dir, "Puck_200127_15_bead_locations.csv")

counts = pd.read_csv(counts_file, sep="\t", index_col=0)
coor_df = pd.read_csv(coor_file)
coor_df.set_index("barcode", inplace=True)

adata = sc.AnnData(counts.T)
adata.var_names_make_unique()
coor_df = coor_df.loc[adata.obs_names, ["xcoord", "ycoord"]]
adata.obsm["spatial"] = coor_df.to_numpy()

sc.pp.calculate_qc_metrics(adata, inplace=True)
```

Keep only the barcodes inside the main tissue area, then filter genes and normalize the counts.

```python
used_barcode = pd.read_csv(
    os.path.join(input_dir, "used_barcodes.txt"), sep="\t", header=None)
used_barcode = used_barcode[0]
adata = adata[used_barcode,]

sc.pp.filter_genes(adata, min_cells=50)

sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
```

## Train GAT-GAN

Build the spatial neighbor graph, train GAT-GAN with `data_type="Slide-seq"`, and cluster the spots with `mclust`.

```python
GATGAN.Cal_Spatial_Net(adata, rad_cutoff=50)

adata = GATGAN.train_GATGAN(
    adata, is_gpca=False, alpha=0, hidden_dims=[512, 30],
    hidden_dims_dis=[512], n_clusters=7,
    cy_num=30, gloss_weight=1000, data_type="Slide-seq")

adata = GATGAN.mclust_R(adata, used_obsm="GATGAN", num_cluster=adata.uns["n_clusters"])

sc.pp.neighbors(adata, use_rep="GATGAN")
sc.tl.umap(adata)
```

## Visualize the results

Flip the spatial coordinates, convert the cluster labels to a categorical variable, and save the spatial map.

```python
adata.obsm["spatial"] = adata.obsm["spatial"] * (-1)
adata.obs["mclust"] = adata.obs["mclust"].astype("category")

plt.rcParams["figure.figsize"] = (3, 3)
sc.pl.embedding(adata, basis="spatial", color="mclust", s=6, show=False,
                title="GAT-GAN (Slide-seqV2 MoB)")
ax = plt.gca()
ax.title.set_fontsize(21)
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
          fontsize=18)

plt.savefig(os.path.join(output_dir, "GATGAN_Slide-seqV2_MoB_clusters.png"),
            dpi=300, bbox_inches="tight")
plt.close()
```
