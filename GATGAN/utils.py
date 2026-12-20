import numpy as np
import pandas as pd
import sklearn.neighbors
import ot
from scipy.spatial import distance
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def Cal_Spatial_Net(adata, rad_cutoff=None, k_cutoff=None, model='Radius', verbose=True):
    """\
    Construct the spatial neighbor network.

    Parameters
    ----------
    adata
        AnnData object of scanpy package.
    rad_cutoff
        radius cutoff when model='Radius'
    k_cutoff
        The number of nearest neighbors when model='KNN'
    model
        The network construction model. When model=='Radius', the spot is connected to spots whose distance is less than rad_cutoff. When model=='KNN', the spot is connected to its first k_cutoff nearest neighbors.

    Returns
    -------
    The spatial networks are saved in adata.uns['Spatial_Net']
    """

    assert(model in ['Radius', 'KNN'])
    if verbose:
        print('------Calculating spatial graph...')
    coor = pd.DataFrame(adata.obsm['spatial'])
    coor.index = adata.obs.index
    coor.columns = ['imagerow', 'imagecol']

    if model == 'Radius':
        nbrs = sklearn.neighbors.NearestNeighbors(radius=rad_cutoff).fit(coor)
        distances, indices = nbrs.radius_neighbors(coor, return_distance=True)
        KNN_list = []
        for it in range(indices.shape[0]):
            KNN_list.append(pd.DataFrame(zip([it]*indices[it].shape[0], indices[it], distances[it])))

    if model == 'KNN':
        nbrs = sklearn.neighbors.NearestNeighbors(n_neighbors=k_cutoff+1).fit(coor)
        distances, indices = nbrs.kneighbors(coor)
        KNN_list = []
        for it in range(indices.shape[0]):
            KNN_list.append(pd.DataFrame(zip([it]*indices.shape[1],indices[it,:], distances[it,:])))

    KNN_df = pd.concat(KNN_list)
    KNN_df.columns = ['Cell1', 'Cell2', 'Distance']

    Spatial_Net = KNN_df.copy()
    Spatial_Net = Spatial_Net.loc[Spatial_Net['Distance']>0,]
    id_cell_trans = dict(zip(range(coor.shape[0]), np.array(coor.index), ))
    Spatial_Net['Cell1'] = Spatial_Net['Cell1'].map(id_cell_trans)
    Spatial_Net['Cell2'] = Spatial_Net['Cell2'].map(id_cell_trans)
    if verbose:
        print('The graph contains %d edges, %d cells.' %(Spatial_Net.shape[0], adata.n_obs))
        print('%.4f neighbors per cell on average.' %(Spatial_Net.shape[0]/adata.n_obs))

    adata.uns['Spatial_Net'] = Spatial_Net


def Stats_Spatial_Net(adata):
    Num_edge = adata.uns['Spatial_Net']['Cell1'].shape[0]
    Mean_edge = Num_edge/adata.shape[0]
    plot_df = pd.value_counts(pd.value_counts(adata.uns['Spatial_Net']['Cell1']))
    plot_df = plot_df/adata.shape[0]
    fig, ax = plt.subplots(figsize=[3,2])
    plt.ylabel('Percentage')
    plt.xlabel('')
    plt.title('Number of Neighbors (Mean=%.2f)'%Mean_edge)
    ax.bar(plot_df.index, plot_df)


def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='GATGAN', random_seed=2024):
    """\
    Clustering using the mclust algorithm.
    The parameters are the same as those in the R package mclust.
    """

    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    robjects.r.library("mclust")

    import rpy2.robjects.numpy2ri
    rpy2.robjects.numpy2ri.activate()
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    rmclust = robjects.r['Mclust']

    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])

    # Map labels to consecutive integers 0, 1, ..., K-1.
    unique_labels = np.unique(mclust_res)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    mclust_res = np.array([label_map[x] for x in mclust_res])

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')

    # Extract the Gaussian mixture parameters from the R result.
    parameters = res.rx2('parameters')

    # Cluster means, shape (n_clusters, n_dim).
    means = np.array(parameters.rx2('mean'))
    means = means.T   # R returns (n_dim, n_clusters); transpose to (n_clusters, n_dim).

    # Covariance matrices.
    sigma_r = parameters.rx2('variance').rx2('sigma')
    sigma_all = np.array(sigma_r).astype(float)

    # For a 3D array (n_dim, n_dim, n_components), reshape to (n_components, n_dim, n_dim).
    if sigma_all.ndim == 3:
        covariances = np.transpose(sigma_all, (2, 0, 1)).copy()
    # With a single component the shape is (n_dim, n_dim).
    else:
        covariances = sigma_all.reshape(1, sigma_all.shape[0], sigma_all.shape[1]).copy()

    # Mixing proportions.
    weights = np.array(parameters.rx2('pro'))

    # Eigenvalues of each covariance matrix.
    n_components = covariances.shape[0]
    n_dim = covariances.shape[1]
    eigenvalues = np.zeros((n_components, n_dim), dtype=float)

    for i in range(n_components):
        cov_i = np.array(covariances[i], dtype=float, copy=True)
        # eigvalsh is for symmetric matrices and returns ascending real eigenvalues.
        eigvals = np.linalg.eigvalsh(cov_i)
        eigvals = eigvals[::-1]   # descending order
        eigenvalues[i] = eigvals

    # Keep only the first component, consistent with the original implementation.
    eigenvalues = eigenvalues[0:1]

    # Save the results to adata.uns.
    adata.uns['after_eigenvalues']    = eigenvalues
    adata.uns['after_means']          = means
    adata.uns['after_covariances']    = covariances
    adata.uns['after_weights']        = weights
    adata.uns['after_cluster_labels'] = np.array(mclust_res, dtype=int)

    # Optional spatial refinement of the mclust labels.
    # new_type = refine_label(adata, key='mclust')
    # adata.obs['mclust'] = new_type

    # adj_2d = distance.cdist(adata.obsm['spatial'], adata.obsm['spatial'], 'euclidean')
    # refined_pred = refine(sample_id=adata.obs.index.tolist(),
    #                       pred=adata.obs['mclust'].tolist(), dis=adj_2d, shape="hexagon")
    # adata.obs['mclust'] = refined_pred

    return adata


def plot_gaussian_distribution(embeddings, means, covariances, labels=None,
                               title="", save_path=None, n_std=2.0):
    """
    Plot a 2D scatter of cell embeddings together with a covariance ellipse
    for each Gaussian cluster.

    embeddings:   (n_samples, 2)      cell embeddings
    means:        (n_clusters, 2)     cluster means
    covariances:  (n_clusters, 2, 2)  cluster covariance matrices
    labels:       (n_samples,)        optional cluster label per cell
    n_std:        number of standard deviations shown for the ellipses, default 2 (~95%)
    """
    fig, ax = plt.subplots(figsize=(5, 6))

    n_clusters = means.shape[0]
    cmap = plt.cm.tab10
    colors = cmap(np.linspace(0, 1, max(n_clusters, 10)))[:n_clusters]

    # Scatter plot.
    if labels is not None:
        labels = np.asarray(labels)
        means_arr = np.asarray(means).reshape(-1, 2)
        unique_labels = np.unique(labels)

        # For each label, find the means row closest to its centroid.
        # This index determines the color of both the scatter and the ellipse.
        label_to_k = {}
        for lab in unique_labels:
            centroid = embeddings[labels == lab].mean(axis=0)
            dists = ((means_arr - centroid) ** 2).sum(axis=1)
            label_to_k[lab] = int(np.argmin(dists))

        for lab in unique_labels:
            k = label_to_k[lab]
            mask = (labels == lab)
            ax.scatter(embeddings[mask, 0], embeddings[mask, 1],
                       s=8, color=colors[k], alpha=0.5,
                       label=f"Cluster {k}")
    else:
        ax.scatter(embeddings[:, 0], embeddings[:, 1],
                   s=8, color='gray', alpha=0.3)

    # Gaussian ellipses.
    lambda1_list, lambda2_list = [], []
    for k in range(n_clusters):
        mu = np.asarray(means[k]).flatten()[:2]
        cov = np.asarray(covariances[k])
        if cov.ndim != 2 or cov.shape[0] < 2:
            continue
        cov = cov[:2, :2]

        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]

        lambda1_list.append(vals[0])
        lambda2_list.append(vals[1])

        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 2 * n_std * np.sqrt(np.maximum(vals, 0))

        ell = Ellipse(xy=mu, width=width, height=height, angle=angle,
                      edgecolor=colors[k], facecolor='none',
                      lw=2.5, zorder=4)
        ax.add_patch(ell)
        ax.scatter(mu[0], mu[1], color=colors[k], s=140, marker='X',
                   edgecolor='black', linewidths=0.8, zorder=5)

    ax.set_aspect('auto')
    if len(lambda1_list) > 0:
        ax.set_title(
            f"{title} ($\\lambda_1$={np.mean(lambda1_list):.3f}, "
            f"$\\lambda_2$={np.mean(lambda2_list):.3f})",
            fontsize=18
        )
    else:
        ax.set_title(title, fontsize=18)
    ax.set_xlabel("Dimension 1", fontsize=12)
    ax.set_ylabel("Dimension 2", fontsize=12)
    ax.legend(fontsize=8, loc='best', framealpha=0.85)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def refine_label(adata, radius=50, key='label'):
    """Refine cluster labels by majority vote over spatial neighbors."""
    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values

    # Calculate pairwise spatial distances.
    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')

    n_cell = distance.shape[0]

    for i in range(n_cell):
        vec = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh + 1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)

    new_type = [str(i) for i in list(new_type)]

    return new_type


def refine(sample_id, pred, dis, shape="hexagon"):
    """Refine labels by replacing a spot's label with its neighboring majority when dominant."""
    refined_pred = []
    pred = pd.DataFrame({"pred": pred}, index=sample_id)
    dis_df = pd.DataFrame(dis, index=sample_id, columns=sample_id)
    if shape == "hexagon":
        num_nbs = 6
    elif shape == "square":
        num_nbs = 4
    else:
        print("Shape not recognized, shape='hexagon' for Visium 151673, 'square' for ST 151673.")
    for i in range(len(sample_id)):
        index = sample_id[i]
        dis_tmp = dis_df.loc[index, :].sort_values()
        nbs = dis_tmp[0:num_nbs + 1]
        nbs_pred = pred.loc[nbs.index, "pred"]
        self_pred = pred.loc[index, "pred"]
        v_c = nbs_pred.value_counts()
        if (v_c.loc[self_pred] < num_nbs / 2) and (np.max(v_c) > num_nbs / 2):
            refined_pred.append(v_c.idxmax())
        else:
            refined_pred.append(self_pred)
    return refined_pred
