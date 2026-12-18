# Tutorial 5: Spatial domain identification on osmFISH

This tutorial applies GAT-GAN to the osmFISH mouse somatosensory cortex dataset. The analysis is driven by command-line arguments; see [Run the script](#run-the-script) for the parameters.

## Dataset

The section is the osmFISH mouse somatosensory cortex dataset from Codeluppi et al., *Nature Methods* (2018). It is provided as an `.h5ad` file, with the manual annotation stored in `adata.obs["Region"]`.

```text
Data/
└── osmFISH_cortex.h5ad
```

## Load and preprocess the data

Disable eager execution, then read the input file and place the spatial coordinates in `adata.obsm["spatial"]`. Observations labeled `Excluded` in `Region` are removed.

```python
import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
tf.compat.v1.disable_eager_execution()

import scanpy as sc
import GATGAN


def main(args):
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    input_file = args.input_file
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    adata = sc.read(input_file)

    if "Region" in adata.obs.columns:
        if "Excluded" in adata.obs["Region"].unique():
            adata = adata[adata.obs["Region"] != "Excluded"].copy()

    if "X" in adata.obs.columns and "Y" in adata.obs.columns:
        adata.obsm["spatial"] = adata.obs[["X", "Y"]].values
    else:
        if "spatial" in adata.obsm:
            adata.obs["X"] = adata.obsm["spatial"][:, 0]
            adata.obs["Y"] = adata.obsm["spatial"][:, 1]
        else:
            raise ValueError("Spatial coordinate information not found")

    gt_label = "Region"
```

Select highly variable genes, then normalize and log-transform the counts.

```python
    n_top_genes = min(args.n_top_genes, adata.n_vars)
    if n_top_genes > 0:
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
```

## Train GAT-GAN

Build the spatial neighbor graph, train GAT-GAN, and cluster the spots with `mclust`.

```python
    GATGAN.Cal_Spatial_Net(adata, rad_cutoff=args.rad_cutoff)
    GATGAN.Stats_Spatial_Net(adata)

    adata = GATGAN.train_GATGAN(
        adata,
        is_gpca=args.is_gpca,
        alpha=args.alpha,
        hidden_dims=args.hidden_dims,
        hidden_dims_dis=args.hidden_dims_dis,
        n_clusters=args.n_clusters,
        cy_num=args.cy_num,
        gloss_weight=args.gloss_weight)

    adata = GATGAN.mclust_R(adata, used_obsm="GATGAN", num_cluster=args.n_clusters)
```

## Evaluate the clustering

Compute ARI against the `Region` labels.

```python
    if "mclust" in adata.obs.columns:
        from sklearn.metrics.cluster import adjusted_rand_score
        try:
            ARI = adjusted_rand_score(adata.obs[gt_label].values, adata.obs["mclust"].values)
        except Exception:
            ARI = adjusted_rand_score(adata.obs[gt_label].astype(str).values,
                                      adata.obs["mclust"].astype(str).values)
        print(f"ARI = {ARI:.4f}")
    else:
        ARI = None
```

## Visualize the results

Save spatial maps of the manual annotation and the predicted domains.

```python
    if gt_label in adata.obs.columns:
        GATGAN.plot_map(
            adata=adata,
            save_path=output_dir,
            data_name=f"{gt_label}_GroundTruth",
            ARI=None,
            color=gt_label,
            size=args.point_size,
            legend_loc="on data",
            legend_fontsize="xx-small",
            dpi=300)

    if "mclust" in adata.obs.columns and ARI is not None:
        GATGAN.plot_map(
            adata=adata,
            save_path=output_dir,
            data_name="GAT-GAN_mclust",
            ARI=ARI,
            color="mclust",
            size=args.point_size,
            legend_loc="on data",
            legend_fontsize="xx-small",
            dpi=300)

    print("Processing complete. Output directory:", output_dir)
```

## Run the script

The arguments and their default values are defined below.

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run GAT-GAN on osmFISH data")
    parser.add_argument("--input_file", type=str,
                        default=os.path.join("Data", "osmFISH_cortex.h5ad"))
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join("Results", "osmFISH", "GATGAN"))
    parser.add_argument("--n_clusters", type=int, default=11)
    parser.add_argument("--n_top_genes", type=int, default=3000)
    parser.add_argument("--rad_cutoff", type=float, default=500.0)
    parser.add_argument("--is_gpca", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--hidden_dims", nargs="+", type=int, default=[512, 30])
    parser.add_argument("--hidden_dims_dis", nargs="+", type=int, default=[512])
    parser.add_argument("--cy_num", type=int, default=30)
    parser.add_argument("--gloss_weight", type=float, default=1000.0)
    parser.add_argument("--point_size", type=float, default=20)
    parser.add_argument("--cmap", type=str, default="tab20")

    args = parser.parse_args()
    main(args)
```

Run with the default parameters:

```bash
python run_osmFISH.py
```

Or override parameters on the command line:

```bash
python run_osmFISH.py --input_file Data/osmFISH_cortex.h5ad --n_clusters 11 --rad_cutoff 500
```
