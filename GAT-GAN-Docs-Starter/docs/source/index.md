# GAT-GAN

GAT-GAN is designed for spatial domain identification, batch effect correction and denoising of multimodal spatial omics data.

![GAT-GAN overview](https://raw.githubusercontent.com/chriszhou1312/GAT-GAN/main/overview_gatgan.jpg)

## Overview

GAT-GAN learns distribution-aware low-dimensional latent embeddings by combining a Graph Attention Network (GAT) with Generative Adversarial Networks (GAN). It first employs a graph attention auto-encoder to adaptively learn edge weights of spatial neighbor graphs and aggregate neighborhood features to obtain initial spot representations. Built upon a Gaussian Mixture Model (GMM), the adversarial module further refines latent embeddings by enforcing them to match cluster-specific Gaussian prior distributions.

The learned embeddings and reconstructed omics profiles can be used for spatial domain identification, visualization, spatial trajectory inference, differential analysis, batch integration, data denoising and tumor heterogeneity exploration.

```{toctree}
:maxdepth: 1
:caption: Documentation

installation
quickstart
tutorials/tutorial1_visium
api
```

## Citation

TODO: add the paper citation here. For example:

> Author et al. Title. *Journal* (Year). DOI.
