import numpy as np
import scipy.sparse as sp
from .GATGAN import GATGAN
import tensorflow.compat.v1 as tf
import pandas as pd
import scanpy as sc
import torch
from scipy.sparse import csgraph
from scipy.sparse import issparse

# Set global random seeds
np.random.seed(2024)
tf.set_random_seed(2024)
torch.manual_seed(2024)

# Modify code to use save/load functionality
def train_GATGAN(adata, is_gpca = True, hidden_dims=[440, 180, 30], hidden_dims_dis=[180, 440], alpha=0, n_epochs=500, n_epochs_2=250, lr=0.0001, lr1=0.0001, key_added='GATGAN',
                gradient_clipping=5, nonlinear=True, weight_decay=0.0001,
                random_seed=2024, pre_labels=None, pre_resolution=0.2,
                save_attention=False, save_reconstrction=False, features_weight=1, cluster_weight=10000, gloss_weight=50, gcn_weight=0,
                n_comps=1000, cy_num=49, dis_num = 4, n_clusters = 7, data_type='Visium', use_lsi=False):
    """Train GAT-GAN model, supporting loading/saving X, G1, G_tf and Z."""

    # Computation process of original X, G1, G_tf and Z
    if use_lsi and 'X_lsi' in adata.obsm:
        X = pd.DataFrame(adata.obsm['X_lsi'].copy(), index=adata.obs.index)
    else:
        # Original logic: highly variable gene selection
        if 'highly_variable' in adata.var.columns:
            adata_Vars = adata[:, adata.var['highly_variable']]
        else:
            adata_Vars = adata

        X_mat = adata_Vars.X
        if hasattr(X_mat, "toarray"):
            X_data = X_mat.toarray()
        else:
            X_data = X_mat
        X = pd.DataFrame(X_data, index=adata_Vars.obs.index, columns=adata_Vars.var.index)

    cells = np.array(X.index)
    cells_id_tran = dict(zip(cells, range(cells.shape[0])))

    if 'Spatial_Net' not in adata.uns.keys():
        raise ValueError("Spatial_Net does not exist! Please run Cal_Spatial_Net first!")

    Spatial_Net = adata.uns['Spatial_Net']
    G_df = Spatial_Net.copy()
    G_df['Cell1'] = G_df['Cell1'].map(cells_id_tran)
    G_df['Cell2'] = G_df['Cell2'].map(cells_id_tran)

    G = sp.coo_matrix((np.ones(G_df.shape[0]), (G_df['Cell1'], G_df['Cell2'])), shape=(adata.n_obs, adata.n_obs))
    G_tf = prepare_graph_data(G)

    if is_gpca:
        if issparse(X):
            X = X.todense()
        graphL = csgraph.laplacian(G, normed=False)
        G_pca = sp.eye(adata.shape[0]) + 0.5 * graphL
        if issparse(G_pca):
            Ginv = np.array(np.linalg.inv(G_pca.todense()))
        else:
            Ginv = np.array(np.linalg.inv(G_pca))

        # Calculate mean and standard deviation
        mean = np.mean(X, axis=0)  # Calculate mean by column
        std = np.std(X, axis=0)  # Calculate standard deviation by column
        x_gpca = (X - mean) / std

        C = np.dot(np.dot(x_gpca.T, Ginv), x_gpca)
        lambdas, W = np.linalg.eigh(C)
        W = W[:, ::-1]
        W = W[:, :n_comps]
        Z = np.dot(np.dot(Ginv, x_gpca), W)
        X = pd.DataFrame(Z, index=adata_Vars.obs.index)
        adata.obsm['X_gpca'] = X

    trainer = GATGAN(X, hidden_dims=[X.shape[1]] + hidden_dims, hidden_dims_dis=[hidden_dims[-1]] + hidden_dims_dis, alpha=alpha,
                    n_epochs=n_epochs, n_epochs_2=n_epochs_2, lr=lr, lr1=lr1, gradient_clipping=gradient_clipping,
                    nonlinear=nonlinear, weight_decay=weight_decay,
                    random_seed=random_seed, features_weight = features_weight, gcn_weight = gcn_weight, cluster_weight = cluster_weight, gloss_weight = gloss_weight, cy_num=cy_num, dis_num = dis_num, n_clusters=n_clusters, data_type=data_type)
    if alpha == 0:
        (n_clusters, eigenvalues, cluster_labels,
         means, covariances, weights) = trainer(G_tf, G_tf, X)
        adata.uns['before_eigenvalues']    = eigenvalues
        adata.uns['before_cluster_labels'] = cluster_labels
        adata.uns['before_means']          = means
        adata.uns['before_covariances']    = covariances
        adata.uns['before_weights']        = weights
        adata.uns['before_test_z']         = trainer.test_z
        embeddings, attentions, ReX = trainer.infer(G_tf, G_tf, X)
    else:
        G_df = Spatial_Net.copy()
        if pre_labels==None:
            sc.tl.pca(adata, svd_solver='arpack')
            sc.pp.neighbors(adata)
            sc.tl.louvain(adata, resolution=pre_resolution, key_added='expression_louvain_label')
            pre_labels = 'expression_louvain_label'
        prune_G_df = prune_spatial_Net(G_df, adata.obs[pre_labels])
        prune_G_df['Cell1'] = prune_G_df['Cell1'].map(cells_id_tran)
        prune_G_df['Cell2'] = prune_G_df['Cell2'].map(cells_id_tran)
        prune_G = sp.coo_matrix((np.ones(prune_G_df.shape[0]), (prune_G_df['Cell1'], prune_G_df['Cell2'])))
        prune_G_tf = prepare_graph_data(prune_G)
        prune_G_tf = (prune_G_tf[0], prune_G_tf[1], G_tf[2])
        trainer(G_tf, prune_G_tf, X)
        (n_clusters, eigenvalues, cluster_labels,
         means, covariances, weights) = trainer(G_tf, prune_G_tf, X)
        adata.uns['before_eigenvalues'] = eigenvalues
        adata.uns['before_cluster_labels'] = cluster_labels
        adata.uns['before_means'] = means
        adata.uns['before_covariances'] = covariances
        adata.uns['before_weights'] = weights
        adata.uns['before_test_z'] = trainer.test_z
        embeddings, attentions, ReX = trainer.infer(G_tf, prune_G_tf, X)

    adata.uns['n_clusters'] = n_clusters
    print(f"Determined number of clusters: {n_clusters}")

    cell_reps = pd.DataFrame(embeddings)
    cell_reps.index = cells

    adata.obsm[key_added] = cell_reps.loc[adata.obs_names, ].values
    if save_attention:
        adata.uns['GATGAN_attention'] = attentions
    if save_reconstrction:
        ReX = pd.DataFrame(ReX, index=X.index, columns=X.columns)
        ReX[ReX<0] = 0
        adata.layers['GATGAN_ReX'] = ReX.values
    return adata


def prune_spatial_Net(Graph_df, label):
    print('------Pruning the graph...')
    print('%d edges before pruning.' %Graph_df.shape[0])
    pro_labels_dict = dict(zip(list(label.index), label))
    Graph_df['Cell1_label'] = Graph_df['Cell1'].map(pro_labels_dict)
    Graph_df['Cell2_label'] = Graph_df['Cell2'].map(pro_labels_dict)
    Graph_df = Graph_df.loc[Graph_df['Cell1_label']==Graph_df['Cell2_label'],]
    print('%d edges after pruning.' %Graph_df.shape[0])
    return Graph_df


def prepare_graph_data(adj):
    num_nodes = adj.shape[0]
    adj = adj + sp.eye(num_nodes)# self-loop
    if not sp.isspmatrix_coo(adj):
        adj = adj.tocoo()
    adj = adj.astype(np.float32)
    indices = np.vstack((adj.col, adj.row)).transpose()
    return (indices, adj.data, adj.shape)