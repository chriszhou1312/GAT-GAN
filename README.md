# GAT-GAN

![](overview_gatgan.jpg)

## Overview
GAT‑GAN is designed for spatial domain identification, batch effect correction and denoising multi‑modal spatial omics data.

GAT‑GAN learns distribution‑aware low‑dimensional latent embeddings by combining Graph Attention Network (GAT) with Generative Adversarial Networks (GAN). It first employs a graph attention auto‑encoder to adaptively learn edge weights of spatial neighbor graphs and aggregate neighborhood features to obtain initial spot representations. Built upon Gaussian Mixture Model (GMM), the adversarial module further refines latent embeddings by enforcing them to match cluster‑specific Gaussian prior distributions, which optimizes the assignment of ambiguous boundary “hard points” and yields more compact, well‑separated clusters in latent space. The learned latent embeddings and reconstructed omics profiles can be applied to downstream tasks including spatial domain identification, visualization, spatial trajectory inference, differential analysis, batch integration, data denoising and tumor heterogeneity exploration.

## Software dependencies
- Python >= [版本]
- [依赖包 1]
- [依赖包 2]
- [依赖包 3]

## Installation
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
