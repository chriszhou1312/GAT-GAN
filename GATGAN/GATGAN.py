import tensorflow.compat.v1 as tf
import scipy.sparse as sp
import numpy as np
from .model import GATGAN_Network
from tqdm import tqdm
import rpy2.robjects as robjects
import rpy2.robjects.numpy2ri
import scanpy as sc

rpy2.robjects.numpy2ri.activate()
robjects.r.library("mclust")

# Set global random seeds
np.random.seed(2024)
tf.set_random_seed(2024)

def mclust_centroids_and_labels(data, num_clusters, modelNames='EEE', random_seed=2024):
    robjects.r['set.seed'](random_seed)
    rmclust = robjects.r['Mclust']

    # Perform Mclust clustering
    mclust_res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(data), num_clusters, modelNames)

    # Get cluster labels
    cluster_labels = np.array(mclust_res.rx2('classification')) - 1
    cluster_labels = cluster_labels.astype(int)

    # Get Mclust parameters
    model_params = mclust_res.rx2('parameters')

    # ---- Means ----
    means = np.array(model_params.rx2('mean'))
    means = means.T  # (n_components, n_dim)

    # ---- Covariance matrix ----
    sigma_r = model_params.rx2('variance').rx2('sigma')  # R array
    sigma_all = np.array(sigma_r).astype(float)

    # If covariance matrix is a 3D structure, it is (n_dim, n_dim, n_components)
    if sigma_all.ndim == 3:
        covariances = np.transpose(sigma_all, (2, 0, 1)).copy()
    # If there is only one component, shape=(n_dim, n_dim)
    else:
        covariances = sigma_all.reshape(1, sigma_all.shape[0], sigma_all.shape[1]).copy()

    n_components = covariances.shape[0]
    n_dim = covariances.shape[1]

    eigenvalues = np.zeros((n_components, n_dim), dtype=float)

    for i in range(n_components):
        cov_i = np.array(covariances[i], dtype=float, copy=True)
        # Symmetric matrix eigenvalues via eigvalsh, then reversed to descending order
        eigvals = np.linalg.eigvalsh(cov_i)[::-1]
        eigenvalues[i] = eigvals

    eigenvalues = eigenvalues[0:1]

    weights = np.array(model_params.rx2('pro'))

    return cluster_labels, means, covariances, weights, eigenvalues

def batch_sample_means_covariances(cluster_labels, means, covariances, weights, num_samples, n_dim, cy_num):

    sample_means = means[cluster_labels]  # shape: (num_samples, n_dim)
    sample_covariances = covariances[cluster_labels]  # shape: (num_samples, n_dim, n_dim)

    # Flatten covariance matrices to (num_samples, n_dim*n_dim) to accelerate sampling (avoid processing one by one)
    flat_cov = sample_covariances.reshape(num_samples, -1)

    # Batch generate samples from standard normal distribution, sample three times
    normal_samples = np.random.randn(num_samples, cy_num, n_dim)  # shape: (num_samples, 50, n_dim)

    # Construct final samples using means and covariances
    samples = np.empty((num_samples, n_dim), dtype=np.float32)
    for i in range(num_samples):
        cov_matrix = flat_cov[i].reshape(n_dim, n_dim)
        # Sample three times and take the mean
        transformed_samples = np.dot(normal_samples[i], cov_matrix.T) + sample_means[i]  # shape: (50, n_dim)

        samples[i, :] = np.mean(transformed_samples, axis=0)

    return samples


class GATGAN():

    def __init__(self, Z, hidden_dims, hidden_dims_dis, alpha, n_epochs=500, n_epochs_2=250, lr=0.001,
                 lr1=0.0001,
                 gradient_clipping=5, nonlinear=True, weight_decay=0.0001,
                 random_seed=2024, features_weight=200, gcn_weight=10, cluster_weight=50000, gloss_weight=1, cy_num=5, dis_num = 4, n_clusters=7, data_type="Visium"):
        np.random.seed(random_seed)
        tf.set_random_seed(random_seed)
        self.lr = lr
        self.lr1 = lr1
        self.n_epochs = n_epochs
        self.n_epochs_2 = n_epochs_2
        self.gradient_clipping = gradient_clipping
        self.build_placeholders()
        self.alpha = alpha
        self.GATGAN_Network = GATGAN_Network(hidden_dims, hidden_dims_dis, alpha, nonlinear, weight_decay,
                         features_weight=features_weight, gcn_weight=gcn_weight, cluster_weight=cluster_weight, gloss_weight=gloss_weight)
        self.g_loss, self.d_loss, self.Loss, self.loss, self.H, self.C, self.ReX = self.GATGAN_Network(self.A, self.prune_A,
                                                                                             self.X,
                                                                                             self.real_distribution)
        self.optimize(self.loss)
        self.optimize_1(self.d_loss)
        self.optimize_2(self.Loss)
        self.build_session()
        self.n_code = hidden_dims[-1]
        self.Z = Z
        self.cy_num = cy_num
        self.dis_num = dis_num
        self.n_clusters = n_clusters
        self.data_type = data_type

    def build_placeholders(self):
        self.A = tf.sparse_placeholder(dtype=tf.float32)
        self.prune_A = tf.sparse_placeholder(dtype=tf.float32)
        self.X = tf.placeholder(dtype=tf.float32)
        self.real_distribution = tf.placeholder(dtype=tf.float32)

    def build_session(self, gpu=True):
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        if gpu == False:
            config.intra_op_parallelism_threads = 0
            config.inter_op_parallelism_threads = 0
        self.session = tf.Session(config=config)
        self.session.run([tf.global_variables_initializer(), tf.local_variables_initializer()])

    def optimize(self, loss):
        optimizer = tf.train.AdamOptimizer(learning_rate=self.lr)

        # Merge encoder and decoder variables
        trainable_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='AE')

        # Compute and clip gradients
        gradients, variables = zip(*optimizer.compute_gradients(loss, var_list=trainable_vars))
        gradients, _ = tf.clip_by_global_norm(gradients, self.gradient_clipping)

        # Apply gradient updates
        self.train_op = optimizer.apply_gradients(zip(gradients, trainable_vars))

    def optimize_1(self, d_loss):
        optimizer = tf.train.AdamOptimizer(learning_rate=self.lr1)

        # Merge encoder and decoder variables
        trainable_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='discriminator')

        # Compute and clip gradients
        gradients, variables = zip(*optimizer.compute_gradients(d_loss, var_list=trainable_vars))
        gradients, _ = tf.clip_by_global_norm(gradients, self.gradient_clipping)

        # Apply gradient updates
        self._train_d_op = optimizer.apply_gradients(zip(gradients, trainable_vars))

    def optimize_2(self, Loss):
        optimizer = tf.train.AdamOptimizer(learning_rate=self.lr)
        trainable_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='AE')
        # Compute and clip gradients
        gradients, variables = zip(*optimizer.compute_gradients(Loss, var_list=trainable_vars))
        gradients, _ = tf.clip_by_global_norm(gradients, self.gradient_clipping)

        # Apply gradient updates
        self.train_Op = optimizer.apply_gradients(zip(gradients, trainable_vars))

    def __call__(self, A, prune_A, X):
        # Initialize array for storing sampling results
        num_samples = self.Z.shape[0]  # Get the number of rows in Z
        n_dim = self.n_code  # Get the last number of hidden_dims

        for epoch in tqdm(range(self.n_epochs)):
            loss = self.run_epoch(A, prune_A, X)

        test_z, _, _ = self.infer(A, prune_A, X)
        self.test_z = test_z

        if self.data_type == "Stereo":

            # Use scanpy for Louvain clustering
            adata_louvain = sc.AnnData(test_z)
            sc.pp.neighbors(adata_louvain)  # Build neighbor graph
            sc.tl.louvain(adata_louvain, resolution=1)  # Perform Louvain clustering

            n_clusters = len(adata_louvain.obs['louvain'].unique())
        elif self.data_type == "Slide-seq":
            # For Slide-seq data, use Louvain clustering with resolution 0.5
            adata_louvain = sc.AnnData(test_z)
            sc.pp.neighbors(adata_louvain)
            sc.tl.louvain(adata_louvain, resolution=0.5)
            n_clusters = len(adata_louvain.obs['louvain'].unique())
        else:
            n_clusters = self.n_clusters

        cluster_labels, means, covariances, weights, eigenvalues = mclust_centroids_and_labels(test_z,
                                                                            num_clusters=n_clusters,
                                                                            modelNames='EEE',
                                                                            random_seed=42)

        for epoch in tqdm(range(self.n_epochs_2)):

            real_sample = batch_sample_means_covariances(cluster_labels, means, covariances, weights, num_samples, n_dim, self.cy_num)

            for i in range(self.dis_num):
                # train discriminator
                _, d_loss = self.session.run(
                    [self._train_d_op, self.d_loss],
                    feed_dict={self.A: A,
                               self.prune_A: prune_A,
                               self.X: X,
                               self.real_distribution: real_sample})

            loss, _ = self.session.run([self.Loss, self.train_Op],
                                       feed_dict={self.A: A,
                                                  self.prune_A: prune_A,
                                                  self.X: X})
        return (n_clusters, eigenvalues,
                cluster_labels, means, covariances, weights)


    def run_epoch(self, A, prune_A, X):
        loss, _ = self.session.run([self.loss, self.train_op],
                                   feed_dict={self.A: A,
                                              self.prune_A: prune_A,
                                              self.X: X})
        return loss

    def infer(self, A, prune_A, X):
        H, C, ReX = self.session.run([self.H, self.C, self.ReX],
                                     feed_dict={self.A: A,
                                                self.prune_A: prune_A,
                                                self.X: X})

        return H, self.Combine_Atten_l(C), ReX

    def Combine_Atten_l(self, input):
        if self.alpha == 0:
            return [sp.coo_matrix((input[layer][1], (input[layer][0][:, 0], input[layer][0][:, 1])),
                                  shape=(input[layer][2][0], input[layer][2][1])) for layer in input]
        else:
            Att_C = [sp.coo_matrix((input['C'][layer][1], (input['C'][layer][0][:, 0], input['C'][layer][0][:, 1])),
                                   shape=(input['C'][layer][2][0], input['C'][layer][2][1])) for layer in input['C']]
            Att_pruneC = [sp.coo_matrix(
                (input['prune_C'][layer][1], (input['prune_C'][layer][0][:, 0], input['prune_C'][layer][0][:, 1])),
                shape=(input['prune_C'][layer][2][0], input['prune_C'][layer][2][1])) for layer in input['prune_C']]
            return [self.alpha * Att_pruneC[layer] + (1 - self.alpha) * Att_C[layer] for layer in input['C']]
