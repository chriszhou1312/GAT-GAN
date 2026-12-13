# GAT-GAN

![](overview_gatgan.jpg)

## Overview
GAT‑GAN is designed for spatial domain identification, batch effect correction and denoising multi‑modal spatial omics data.

GAT‑GAN learns distribution‑aware low‑dimensional latent embeddings by combining Graph Attention Network (GAT) with Generative Adversarial Networks (GAN). It first employs a graph attention auto‑encoder to adaptively learn edge weights of spatial neighbor graphs and aggregate neighborhood features to obtain initial spot representations. Built upon Gaussian Mixture Model (GMM), the adversarial module further refines latent embeddings by enforcing them to match cluster‑specific Gaussian prior distributions, which optimizes the assignment of ambiguous boundary “hard points” and yields more compact, well‑separated clusters in latent space. The learned latent embeddings and reconstructed omics profiles can be applied to downstream tasks including spatial domain identification, visualization, spatial trajectory inference, differential analysis, batch integration, data denoising and tumor heterogeneity exploration.

## Getting started
For the step-by-step tutorial, please refer to:
https://gat-gan.readthedocs.io/en/latest/

## requirements
You'll need to install the following packages in order to run the codes.
* tensorflow==2.10.0
* numpy==1.26.4
* scanpy==1.10.3
* anndata==0.10.5.post1
* pandas==2.2.3
* scipy==1.10.1
* scikit-learn==1.5.1
* tqdm==4.66.5
* matplotlib==3.8.4
* rpy2==3.5.11

## Installation
```bash
git clone https://github.com/chriszhou1312/GAT-GAN.git
cd GAT-GAN
pip install -r requirements.txt

