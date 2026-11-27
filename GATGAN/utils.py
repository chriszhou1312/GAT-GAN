import pandas as pd
import numpy as np
import sklearn.neighbors
import ot
from scipy.spatial import distance
import scanpy as sc
import torch
from sklearn.neighbors import NearestNeighbors
import os
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
from collections import Counter



def Cal_Spatial_Net(adata, rad_cutoff=None, k_cutoff=None, model='Radius', verbose=True):
    """\
    Construct the spatial neighbor networks.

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


def Cal_Spatial_Net_3D(adata, rad_cutoff_2D, rad_cutoff_Zaxis,
                       key_section='Section_id', section_order=None, verbose=True):
    """\
    Construct the spatial neighbor networks.

    Parameters
    ----------
    adata
        AnnData object of scanpy package.
    rad_cutoff_2D
        radius cutoff for 2D SNN construction.
    rad_cutoff_Zaxis
        radius cutoff for 2D SNN construction for consturcting SNNs between adjacent sections.
    key_section
        The columns names of section_ID in adata.obs.
    section_order
        The order of sections. The SNNs between adjacent sections are constructed according to this order.
    
    Returns
    -------
    The 3D spatial networks are saved in adata.uns['Spatial_Net'].
    """
    adata.uns['Spatial_Net_2D'] = pd.DataFrame()
    adata.uns['Spatial_Net_Zaxis'] = pd.DataFrame()
    num_section = np.unique(adata.obs[key_section]).shape[0]
    if verbose:
        print('Radius used for 2D SNN:', rad_cutoff_2D)
        print('Radius used for SNN between sections:', rad_cutoff_Zaxis)
    for temp_section in np.unique(adata.obs[key_section]):
        if verbose:
            print('------Calculating 2D SNN of section ', temp_section)
        temp_adata = adata[adata.obs[key_section] == temp_section, ]
        Cal_Spatial_Net(
            temp_adata, rad_cutoff=rad_cutoff_2D, verbose=False)
        temp_adata.uns['Spatial_Net']['SNN'] = temp_section
        if verbose:
            print('This graph contains %d edges, %d cells.' %
                  (temp_adata.uns['Spatial_Net'].shape[0], temp_adata.n_obs))
            print('%.4f neighbors per cell on average.' %
                  (temp_adata.uns['Spatial_Net'].shape[0]/temp_adata.n_obs))
        adata.uns['Spatial_Net_2D'] = pd.concat(
            [adata.uns['Spatial_Net_2D'], temp_adata.uns['Spatial_Net']])
    for it in range(num_section-1):
        section_1 = section_order[it]
        section_2 = section_order[it+1]
        if verbose:
            print('------Calculating SNN between adjacent section %s and %s.' %
                  (section_1, section_2))
        Z_Net_ID = section_1+'-'+section_2
        temp_adata = adata[adata.obs[key_section].isin(
            [section_1, section_2]), ]
        Cal_Spatial_Net(
            temp_adata, rad_cutoff=rad_cutoff_Zaxis, verbose=False)
        spot_section_trans = dict(
            zip(temp_adata.obs.index, temp_adata.obs[key_section]))
        temp_adata.uns['Spatial_Net']['Section_id_1'] = temp_adata.uns['Spatial_Net']['Cell1'].map(
            spot_section_trans)
        temp_adata.uns['Spatial_Net']['Section_id_2'] = temp_adata.uns['Spatial_Net']['Cell2'].map(
            spot_section_trans)
        used_edge = temp_adata.uns['Spatial_Net'].apply(
            lambda x: x['Section_id_1'] != x['Section_id_2'], axis=1)
        temp_adata.uns['Spatial_Net'] = temp_adata.uns['Spatial_Net'].loc[used_edge, ]
        temp_adata.uns['Spatial_Net'] = temp_adata.uns['Spatial_Net'].loc[:, [
            'Cell1', 'Cell2', 'Distance']]
        temp_adata.uns['Spatial_Net']['SNN'] = Z_Net_ID
        if verbose:
            print('This graph contains %d edges, %d cells.' %
                  (temp_adata.uns['Spatial_Net'].shape[0], temp_adata.n_obs))
            print('%.4f neighbors per cell on average.' %
                  (temp_adata.uns['Spatial_Net'].shape[0]/temp_adata.n_obs))
        adata.uns['Spatial_Net_Zaxis'] = pd.concat(
            [adata.uns['Spatial_Net_Zaxis'], temp_adata.uns['Spatial_Net']])
    adata.uns['Spatial_Net'] = pd.concat(
        [adata.uns['Spatial_Net_2D'], adata.uns['Spatial_Net_Zaxis']])
    if verbose:
        print('3D SNN contains %d edges, %d cells.' %
            (adata.uns['Spatial_Net'].shape[0], adata.n_obs))
        print('%.4f neighbors per cell on average.' %
            (adata.uns['Spatial_Net'].shape[0]/adata.n_obs))

def Stats_Spatial_Net(adata):
    import matplotlib.pyplot as plt
    Num_edge = adata.uns['Spatial_Net']['Cell1'].shape[0]
    Mean_edge = Num_edge/adata.shape[0]
    plot_df = pd.value_counts(pd.value_counts(adata.uns['Spatial_Net']['Cell1']))
    plot_df = plot_df/adata.shape[0]
    fig, ax = plt.subplots(figsize=[3,2])
    plt.ylabel('Percentage')
    plt.xlabel('')
    plt.title('Number of Neighbors (Mean=%.2f)'%Mean_edge)
    ax.bar(plot_df.index, plot_df)


def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='STAGATE', random_seed=2024):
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

    # print('看一看adata.obsm[used_obsm]：', adata.obsm[used_obsm])

    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])

    # 把标签映射到 0, 1, 2, ..., K-1 连续整数
    unique_labels = np.unique(mclust_res)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    mclust_res = np.array([label_map[x] for x in mclust_res])

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')

    # ====================== 从 R 结果中提取参数 ======================
    parameters = res.rx2('parameters')

    # ---- 均值 (n_clusters, n_dim) ----
    means = np.array(parameters.rx2('mean'))
    means = means.T   # R 返回的是 (n_dim, n_clusters)，转置后为 (n_clusters, n_dim)

    # ---- 协方差矩阵 ----
    sigma_r = parameters.rx2('variance').rx2('sigma')
    sigma_all = np.array(sigma_r).astype(float)

    # 若为 3 维结构 (n_dim, n_dim, n_components) → 转成 (n_components, n_dim, n_dim)
    if sigma_all.ndim == 3:
        covariances = np.transpose(sigma_all, (2, 0, 1)).copy()
    # 只有一个 component 时 shape=(n_dim, n_dim)
    else:
        covariances = sigma_all.reshape(1, sigma_all.shape[0], sigma_all.shape[1]).copy()

    # ---- 权重 (混合比例) ----
    weights = np.array(parameters.rx2('pro'))

    # ====================== 计算特征值 ======================
    n_components = covariances.shape[0]
    n_dim = covariances.shape[1]
    eigenvalues = np.zeros((n_components, n_dim), dtype=float)

    for i in range(n_components):
        cov_i = np.array(covariances[i], dtype=float, copy=True)
        # 用 eigvalsh：对称矩阵专用，返回升序实特征值
        eigvals = np.linalg.eigvalsh(cov_i)
        # 降序，和 STAGATE.py 里的顺序保持一致
        eigvals = eigvals[::-1]
        eigenvalues[i] = eigvals

    # 只保留第一个 component，与原代码一致（否则去掉这一行）
    eigenvalues = eigenvalues[0:1]

    # ====================== 保存到 adata.uns ======================
    adata.uns['after_eigenvalues']    = eigenvalues
    adata.uns['after_means']          = means
    adata.uns['after_covariances']    = covariances
    adata.uns['after_weights']        = weights
    adata.uns['after_cluster_labels'] = np.array(mclust_res, dtype=int)

    # print(f"已存储特征值到adata.uns['after_eigenvalues']中，形状: {eigenvalues.shape}")
    # print(f"after特征值矩阵预览:")
    # print(eigenvalues)

    # new_type = refine_label(adata, key='mclust')
    # adata.obs['mclust'] = new_type

    # adj_2d = distance.cdist(adata.obsm['spatial'], adata.obsm['spatial'], 'euclidean')
    # refined_pred = refine(sample_id=adata.obs.index.tolist(),
    #                       pred=adata.obs['mclust'].tolist(), dis=adj_2d, shape="hexagon")
    # adata.obs['mclust'] = refined_pred

    return adata

def binary_search_sigma(dist_row, target_perplexity=30.0, tol=1e-5):
    # dist_row: (N,) 当前点到所有点的距离平方
    # 返回最佳 σ^2
    low, high = 1e-20, 1e5
    for _ in range(50):
        sigma = (low + high) / 2
        P_cond = torch.exp(-dist_row / (2 * sigma))
        P_cond[dist_row == 0] = 0
        sum_P = P_cond.sum()
        H = torch.log(sum_P) + (dist_row * P_cond).sum() / (2*sigma*sum_P)
        perp = torch.exp(H)
        if perp > target_perplexity:
            high = sigma
        else:
            low = sigma
    return sigma


def compute_kld_and_jsd(X_df, Z_df, target_perplexity):
    # 将 DataFrame 转为 float32 tensor
    X = torch.tensor(X_df.values, dtype=torch.float32)
    Z = torch.tensor(Z_df, dtype=torch.float32)

    sum_X = torch.sum(X * X, dim=1, keepdim=True)  # (N,1)
    D2 = sum_X + sum_X.t() - 2 * (X @ X.t())  # (N,N) 距离的平方
    N = X.shape[0]
    P = torch.zeros((N, N))
    for i in range(N):
        sigma2 = binary_search_sigma(D2[i], target_perplexity=target_perplexity)
        Pi = torch.exp(-D2[i] / (2 * sigma2))
        Pi[i] = 0
        P[i] = Pi / Pi.sum()
    # 对称化
    P = (P + P.t()) / (2 * N)

    sum_Z = torch.sum(Z * Z, dim=1, keepdim=True)
    num = 1 / (1 + (sum_Z + sum_Z.t() - 2 * (Z @ Z.t())))
    num.fill_diagonal_(0)
    Q = num / num.sum()
    eps = 1e-12
    kl_div = torch.sum(P * torch.log((P + eps) / (Q + eps)))

    # 计算JS散度
    M = 0.5 * (P + Q)
    js_div = 0.5 * (torch.sum(P * torch.log((P + eps)/(M + eps))) +
                    torch.sum(Q * torch.log((Q + eps)/(M + eps))))
    # 计算Hellinger距离（平均所有样本对的Hellinger距离）
    sqrt_P = torch.sqrt(P + eps)
    sqrt_Q = torch.sqrt(Q + eps)
    hellinger = torch.sqrt(0.5 * torch.sum((sqrt_P - sqrt_Q) ** 2)).item()

    return kl_div.item(), js_div.item(), hellinger



# def compute_hellinger(P, Q, epsilon=1e-12):
#     """
#     计算Hellinger距离（批量处理）
#     """
#     sqrt_P = torch.sqrt(P + epsilon)
#     sqrt_Q = torch.sqrt(Q + epsilon)
#     return torch.sqrt(0.5 * torch.sum((sqrt_P - sqrt_Q) ** 2, dim=1)).mean().item()
#
#
# def compute_wasserstein(X_high, X_low):
#     """
#     使用POT库计算Wasserstein距离（需先安装`pip install pot`）
#     """
#     from ot import emd2
#     # 将数据转换为概率分布（归一化）
#     a = np.ones(X_high.shape[0]) / X_high.shape[0]
#     b = np.ones(X_low.shape[0]) / X_low.shape[0]
#
#     # 计算距离矩阵
#     M = distance.cdist(X_high, X_low, metric='sqeuclidean')
#     return emd2(a, b, M)


def neighborhood_preservation_score(X_high, X_low, k=15):
    """
    计算高维空间和低维空间的邻域保持率（基于Jaccard相似度）
    :param X_high: 高维特征矩阵（如原始PCA或GPCA）
    :param X_low: 低维嵌入矩阵（如STAGATE）
    :param k: 邻居数量
    :return: 平均Jaccard相似度
    """
    # 计算高维空间的k近邻
    nbrs_high = NearestNeighbors(n_neighbors=k + 1).fit(X_high)
    _, indices_high = nbrs_high.kneighbors(X_high)

    # 计算低维空间的k近邻
    nbrs_low = NearestNeighbors(n_neighbors=k + 1).fit(X_low)
    _, indices_low = nbrs_low.kneighbors(X_low)

    jaccard_scores = []
    for i in range(X_high.shape[0]):
        # 排除自身（索引0）
        set_high = set(indices_high[i][1:])  # 高维邻居（排除自身）
        set_low = set(indices_low[i][1:])  # 低维邻居（排除自身）

        # 计算Jaccard相似度
        intersection = len(set_high & set_low)
        union = len(set_high | set_low)
        jaccard = intersection / union if union != 0 else 0
        jaccard_scores.append(jaccard)

    return np.mean(jaccard_scores)


def refine_label(adata, radius=50, key='label'):
    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values

    # calculate distance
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
    # adata.obs['label_refined'] = np.array(new_type)

    return new_type

def refine(sample_id, pred, dis, shape="hexagon"):
    refined_pred = []
    pred = pd.DataFrame({"pred": pred}, index=sample_id)
    dis_df = pd.DataFrame(dis, index=sample_id, columns=sample_id)
    if shape == "hexagon":
        num_nbs = 6
    elif shape == "square":
        num_nbs = 4
    else:
        print("Shape not recongized, shape='hexagon' for Visium 151673, 'square' for ST 151673.")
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

def priori_cluster(adata, n_domains=15, cluster_type='leiden', increment=0.01):
    """
    If we have the number of clusters
    :param adata: [AnnaData matrix]
    :param n_domains: numbers of clusters[int]
    :param cluster_type: methods for clustering
    :param increment: increment[int]
    :return: resolution[int]
    """
    if cluster_type == 'leiden':
        print('Please waiting, calculating best resolution...')
        for res in sorted(list(np.arange(0.1, 2.5, increment)), reverse=True):
            sc.tl.leiden(adata, random_state=0, resolution=res)
            count_unique_leiden = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
            if count_unique_leiden == n_domains:
                break
        print("Best resolution: ", res)
    elif cluster_type == 'louvain':
        print('Please waiting, calculating best resolution...')
        for res in sorted(list(np.arange(0.2, 2.5, increment)), reverse=True):
            sc.tl.louvain(adata, random_state=0, resolution=res)
            count_unique_louvain = len(pd.DataFrame(adata.obs['louvain']).louvain.unique())
            if count_unique_louvain == n_domains:
                break
        print("Best resolution: ", res)
    return res

def block_diag_sparse(*arrs):
    """将多个稀疏张量拼接成块对角矩阵"""
    bad_args = [k for k in range(len(arrs))
                if not (isinstance(arrs[k], torch.Tensor) and arrs[k].ndim == 2)]
    if bad_args:
        raise ValueError("Arguments must be 2D tensors: %s" % bad_args)

    list_shapes = [a.shape for a in arrs]
    list_indices = [a.coalesce().indices().clone() for a in arrs]
    list_values = [a.coalesce().values().clone() for a in arrs]

    r_offset = 0
    c_offset = 0
    for i in range(len(arrs)):
        list_indices[i][0, :] += r_offset
        list_indices[i][1, :] += c_offset
        r_offset += list_shapes[i][0]
        c_offset += list_shapes[i][1]

    indices = torch.cat(list_indices, dim=1)
    values = torch.cat(list_values)
    shape = torch.tensor(list_shapes).sum(dim=0).tolist()

    return torch.sparse_coo_tensor(indices, values, shape)


def combine_graph_dicts(graph_dict1, graph_dict2):
    """合并两个图字典为块对角形式"""
    combined_adj_norm = block_diag_sparse(
        graph_dict1['adj_norm'],
        graph_dict2['adj_norm']
    )
    combined_adj_label = block_diag_sparse(
        graph_dict1['adj_label'],
        graph_dict2['adj_label']
    )

    return {
        "adj_norm": combined_adj_norm,
        "adj_label": combined_adj_label,
        "norm_value": (graph_dict1['norm_value'] + graph_dict2['norm_value']) / 2
    }

def plot_gaussian_distribution(embeddings, means, covariances, labels=None,
                               title="", save_path=None, n_std=2.0):
    """
    2D 平面上画：细胞嵌入散点 + 每个高斯簇的协方差椭圆。

    embeddings:   (n_samples, 2)      细胞嵌入
    means:        (n_clusters, 2)     每个簇的均值
    covariances:  (n_clusters, 2, 2)  每个簇的协方差
    labels:       (n_samples,)        每个细胞的簇标签（可选）
    n_std:        椭圆显示几个标准差，默认 2 (~95%)
    """
    fig, ax = plt.subplots(figsize=(5, 6))

    n_clusters = means.shape[0]
    cmap = plt.cm.tab10
    colors = cmap(np.linspace(0, 1, max(n_clusters, 10)))[:n_clusters]

    # ---- 1. 散点 ----
    if labels is not None:
        labels = np.asarray(labels)
        means_arr = np.asarray(means).reshape(-1, 2)
        unique_labels = np.unique(labels)

        # 对每个簇标签，找到与它质心最接近的 means 行索引 k，
        # 该 k 同时决定散点和椭圆使用的颜色，从而保证二者一致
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

    # ---- 2. 高斯椭圆 ----
    lambda1_list, lambda2_list = [], []          # ← 新增：收集特征值
    for k in range(n_clusters):
        mu = np.asarray(means[k]).flatten()[:2]
        cov = np.asarray(covariances[k])
        if cov.ndim != 2 or cov.shape[0] < 2:
            continue
        cov = cov[:2, :2]

        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]

        lambda1_list.append(vals[0])             # ← 新增
        lambda2_list.append(vals[1])             # ← 新增

        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 2 * n_std * np.sqrt(np.maximum(vals, 0))

        ell = Ellipse(xy=mu, width=width, height=height, angle=angle,
                      edgecolor=colors[k], facecolor='none',
                      lw=2.5, zorder=4)
        ax.add_patch(ell)
        ax.scatter(mu[0], mu[1], color=colors[k], s=140, marker='X',
                   edgecolor='black', linewidths=0.8, zorder=5)

    ax.set_aspect('auto')
    # ---- 仅改这一处标题 ----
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
