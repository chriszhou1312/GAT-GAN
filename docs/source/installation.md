# Installation

## Software dependencies

GAT-GAN uses Python 3.10, TensorFlow 2.10, Scanpy and an R dependency for `mclust`. We recommend using a separate conda environment and running on Linux.

Create and activate the environment:

```bash
conda create -n gatgan python=3.10
conda activate gatgan
```

`GATGAN/GATGAN.py` calls the R package `mclust` through `rpy2`. Install R and `mclust`:

```bash
conda install -c conda-forge r-base=4.3.1 r-mclust
```

If `rpy2` cannot find R, set `R_HOME` before importing GAT-GAN, for example:

```bash
export R_HOME=/path/to/lib/R
```

On Windows, use `set R_HOME=C:\path\to\R` instead.

## Installation

Download the GAT-GAN code from [GitHub](https://github.com/chriszhou1312/GAT-GAN) and install the Python dependencies from the `requirements.txt` file in the repository root:

```bash
git clone https://github.com/chriszhou1312/GAT-GAN.git
cd GAT-GAN
pip install -r requirements.txt
```

GAT-GAN imports `tensorflow.compat.v1` and uses graph-mode placeholders and sessions. Disable eager execution before importing GAT-GAN in your analysis script:

```python
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
```

To verify the installation, run:

```bash
python -c "import scanpy, anndata, tensorflow, rpy2; print('OK')"
```
