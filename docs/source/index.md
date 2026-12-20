# GAT-GAN

GAT-GAN is designed for spatial domain identification, batch effect correction and denoising of spatial omics data.

```{toctree}
:maxdepth: 1
:caption: Documentation

installation
quickstart
tutorials/tutorial1_visium
tutorials/tutorial2_parameter_selection
tutorials/tutorial3_breast_cancer
tutorials/tutorial4_starmap
tutorials/tutorial5_osmfish
tutorials/tutorial6_stereo_seq
tutorials/tutorial7_slideseq
tutorials/tutorial8_mouse_brain_epigenomics
tutorials/tutorial9_mouse_spleen
tutorials/tutorial10_pig_embryo
tutorials/tutorial11_batch_effect
api
```

![GAT-GAN overview](https://raw.githubusercontent.com/chriszhou1312/GAT-GAN/main/overview_gatgan.jpg)

## Overview

GAT-GAN learns distribution-aware low-dimensional latent embeddings by combining a Graph Attention Network (GAT) with Generative Adversarial Networks (GAN). It first employs a graph attention auto-encoder to adaptively learn edge weights of spatial neighbor graphs and aggregate neighborhood features to obtain initial spot representations. Built upon a Gaussian Mixture Model (GMM), the adversarial module further refines latent embeddings by enforcing them to match cluster-specific Gaussian prior distributions.

The learned embeddings and reconstructed omics profiles can be used for spatial domain identification, visualization, spatial trajectory inference, differential analysis, batch integration, data denoising and tumor heterogeneity exploration.

## Citation

