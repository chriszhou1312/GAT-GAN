# Installation

GAT-GAN uses Python 3.10, TensorFlow 2.10, Scanpy and an R dependency for `mclust`.

## 1. Create a conda environment

```bash
conda create -n gatgan python=3.10
conda activate gatgan
```

## 2. Install R and mclust

`GATGAN/GATGAN.py` calls the R package `mclust` through `rpy2`.

```bash
conda install -c conda-forge r-base=4.3.1 r-mclust
```

If `rpy2` cannot find R, set `R_HOME` before importing GAT-GAN, for example:

```bash
export R_HOME=/path/to/lib/R
```

## 3. Install Python dependencies

Add a `requirements.txt` file to the root of your GAT-GAN repository if it does not exist yet, then run:

```bash
pip install -r requirements.txt
```

The starter `requirements.txt` included with this scaffold contains the pip-installable dependencies listed in your README. `r-base` is intentionally not included because it should be installed through conda or the system package manager.

## 4. TensorFlow 1 compatibility

The current code imports `tensorflow.compat.v1` and uses graph-mode placeholders and sessions. In your own analysis script, disable eager execution before importing GAT-GAN:

```python
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
```

## 5. Verify the installation

```bash
python -c "import scanpy, anndata, tensorflow, rpy2; print('OK')"
```
