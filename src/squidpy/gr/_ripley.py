"""Functions for point patterns spatial statistics."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scanpy import logging as logg
from scipy.spatial import ConvexHull, Delaunay
from sklearn.neighbors import KDTree, NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from spatialdata import SpatialData

from squidpy._compat import old_positionals
from squidpy._constants._pkg_constants import Key
from squidpy._docs import d
from squidpy._utils import NDArrayA, RNGLike, SeedLike, deprecated_randomness_param
from squidpy._validators import normalize_choice
from squidpy.gr._utils import _assert_categorical_obs, _assert_spatial_basis, _save_data, extract_adata_if_sdata

__all__ = ["ripley"]


@d.dedent
@old_positionals(
    "cluster_key",
    "mode",
    "spatial_key",
    "metric",
    "n_neigh",
    "n_simulations",
    "n_observations",
    "max_dist",
    "n_steps",
    "seed",
    "copy",
)
@deprecated_randomness_param
def ripley(
    adata: AnnData | SpatialData,
    *,
    cluster_key: str,
    mode: Literal["F", "G", "L"] = "F",
    spatial_key: str = Key.obsm.spatial,
    metric: str = "euclidean",
    n_neigh: int = 2,
    n_simulations: int = 100,
    n_observations: int = 1000,
    max_dist: float | None = None,
    n_steps: int = 50,
    rng: SeedLike | RNGLike | None = None,
    copy: bool = False,
    table_key: str | None = None,
) -> dict[str, pd.DataFrame | NDArrayA]:
    r"""
    Calculate various Ripley's statistics for point processes.

    %(seed_versionchanged)s

    %(rng_versionchanged)s

    According to the `'mode'` argument, it calculates one of the following Ripley's statistics:
    `'F'`, `'G'` or `'L'` statistics.

    `'F'`, `'G'` are defined as:

    .. math::

        F(t),G(t)=P( d_{i,j} \le t )

    Where :math:`d_{i,j}` represents:

        - distances from random reference points to the cluster for `'F'`.
        - distances from the cells of the other clusters to the cluster for `'G'`.

    The simulations of each cluster place as many points as the cluster has uniformly in the convex hull
    of all cells, and measure them the same way.

    `'L'` we first need to compute :math:`K(t)`, which is defined as:

    .. math::

        K(t) = \frac{1}{\lambda} \sum_{i \ne j} \frac{I(d_{i,j}<t)}{n}


    and then we apply a variance-stabilizing transformation:

    .. math::

        L(t) = (\frac{K(t)}{\pi})^{1/2}


    Parameters
    ----------
    %(adata)s
    %(table_key)s
    %(cluster_key)s
    mode
        Which Ripley's statistic to compute.
    %(spatial_key)s
    metric
        Which metric to use for computing distances.
        For available metrics, check out :class:`sklearn.metrics.DistanceMetric`.
        For Ripley's L specifically, only metrics supported by :class:`sklearn.neighbors.KDTree`
        are valid (see its ``valid_metrics`` attribute).
    n_neigh
        Number of neighbors to consider for the KNN graph.
    n_simulations
        How many simulations to run for computing p-values.
    n_observations
        Number of random reference points for `'F'`. Not used by `'G'` and `'L'`.
    max_dist
        Maximum distances for the support. If `None`, `max_dist=`:math:`\sqrt{area \over 2}`.
    n_steps
        Number of steps for the support.
    %(rng)s
    %(copy)s

    Returns
    -------
    %(ripley_stat_returns)s

    References
    ----------
    For reference, check out
    `Wikipedia <https://en.wikipedia.org/wiki/Spatial_descriptive_statistics#Ripley's_K_and_L_functions>`_
    or :cite:`Baddeley2015-lm`.
    """
    adata = extract_adata_if_sdata(adata, table_key=table_key)
    _assert_categorical_obs(adata, key=cluster_key)
    _assert_spatial_basis(adata, key=spatial_key)
    coordinates = adata.obsm[spatial_key]
    clusters = adata.obs[cluster_key].values

    mode = normalize_choice(mode, ("F", "G", "L"), name="mode")

    # prepare support
    hull = ConvexHull(coordinates)
    area = hull.volume
    if max_dist is None:
        max_dist = (area / 2) ** 0.5
    support = np.linspace(0, max_dist, n_steps)

    # prepare labels
    le = LabelEncoder().fit(clusters)
    cluster_idx = le.transform(clusters)
    n_clusters = le.classes_.shape[0]

    start = logg.info(
        f"Calculating Ripley's {mode} statistic for `{n_clusters}` clusters and `{n_simulations}` simulations"
    )
    ref_rng, *cluster_rngs = np.random.default_rng(rng).spawn(n_clusters + 1)
    # F: one set of reference points, shared by every cluster and every simulation
    ref_points = _ppp(hull, n_simulations=1, n_observations=n_observations, rng=ref_rng) if mode == "F" else None

    def statistic(pattern: NDArrayA, query: NDArrayA) -> NDArrayA:
        if mode == "L":
            return _l_function(pattern, support, area, metric)[1]
        tree = NearestNeighbors(metric=metric, n_neighbors=n_neigh).fit(pattern)
        distances, _ = tree.kneighbors(ref_points if mode == "F" else query)
        return _f_g_function(distances, support)[1]

    obs_arr = np.empty((n_clusters, n_steps))
    sims = np.empty((n_clusters, n_simulations, n_steps))
    for c in range(n_clusters):
        pattern, query = coordinates[cluster_idx == c], coordinates[cluster_idx != c]
        obs_arr[c] = statistic(pattern, query)
        # null: complete spatial randomness with as many points as the cluster, measured like the cluster
        for s, sim_rng in enumerate(cluster_rngs[c].spawn(n_simulations)):
            random_s = _ppp(hull, n_simulations=1, n_observations=len(pattern), rng=sim_rng).reshape(-1, 2)
            sims[c, s] = statistic(random_s, query)

    # the observation counts as one of the n_simulations + 1 patterns in both tails
    greater = 1 + (sims >= obs_arr[:, None]).sum(axis=1)
    less = 1 + (sims <= obs_arr[:, None]).sum(axis=1)
    pvalues = np.minimum(greater, less) / (n_simulations + 1)

    bins = support
    obs_df = _reshape_res(obs_arr.T, columns=le.classes_, index=bins, var_name=cluster_key)
    sims_df = pd.concat(
        [
            _reshape_res(sims[c].T, columns=np.arange(n_simulations), index=bins, var_name="simulations").assign(
                **{cluster_key: name}
            )
            for c, name in enumerate(le.classes_)
        ],
        ignore_index=True,
    )
    sims_df[cluster_key] = pd.Categorical(sims_df[cluster_key], categories=le.classes_)

    res = {f"{mode}_stat": obs_df, "sims_stat": sims_df, "bins": bins, "pvalues": pvalues}

    if copy:
        logg.info("Finish", time=start)
        return res

    _save_data(adata, attr="uns", key=Key.uns.ripley(cluster_key, mode), data=res, time=start)


def _reshape_res(results: NDArrayA, columns: NDArrayA | list[str], index: NDArrayA, var_name: str) -> pd.DataFrame:
    df = pd.DataFrame(results, columns=columns, index=index)
    df.index.set_names(["bins"], inplace=True)
    df = df.melt(var_name=var_name, value_name="stats", ignore_index=False)
    df[var_name] = df[var_name].astype("category")
    df.reset_index(inplace=True)
    return df


def _f_g_function(distances: NDArrayA, support: NDArrayA) -> tuple[NDArrayA, NDArrayA]:
    counts, bins = np.histogram(distances, bins=support)
    fracs = np.cumsum(counts) / distances.size
    return bins, np.concatenate((np.zeros((1,), dtype=float), fracs))


def _l_function(points: NDArrayA, support: NDArrayA, area: float, metric: str) -> tuple[NDArrayA, NDArrayA]:
    if metric not in KDTree.valid_metrics:
        raise ValueError(f"Unsupported metric '{metric}'. Ripley's L supports {KDTree.valid_metrics}")
    # Ripley's K(d) is the number of ordered point pairs within distance d. `two_point_correlation`
    # computes exactly that (cumulatively over `support`, in a single tree pass) without
    # materializing the O(m^2) pairwise distances.
    tree = KDTree(points, metric=metric)
    # `two_point_correlation` counts ordered pairs incl. the `m` self-matches at distance 0;
    # subtracting `m` gives ordered non-self pairs.
    # `dualtree=True` has been observed to be roughly 2x faster than the single-tree default.
    num_points = points.shape[0]
    n_ordered_pairs_less_than_d = tree.two_point_correlation(points, support, dualtree=True) - num_points
    # the intensity is that of the point pattern itself (one cluster or one simulation),
    # so that K(d) = pi * d^2 under complete spatial randomness, whatever its number of points
    intensity = num_points / area
    k_estimate = (n_ordered_pairs_less_than_d / num_points) / intensity
    l_estimate = np.sqrt(k_estimate / np.pi)
    return support, l_estimate


def _ppp(
    hull: ConvexHull,
    n_simulations: int,
    n_observations: int,
    rng: np.random.Generator,
) -> NDArrayA:
    """
    Simulate Poisson Point Process on a polygon.

    Parameters
    ----------
    hull
        Convex hull of the area of interest.
    n_simulations
        Number of simulated point processes.
    n_observations
        Number of observations to sample from each simulation.
    rng
        Independent :class:`numpy.random.Generator` used to draw the points.

    Returns
    -------
    An Array with shape ``(n_simulation, n_observations, 2)``.
    """
    vxs = hull.points[hull.vertices]
    deln = Delaunay(vxs)

    bbox = np.array([*vxs.min(0), *vxs.max(0)])
    result = np.empty((n_simulations, n_observations, 2))

    for i_sim in range(n_simulations):
        i_obs = 0
        while i_obs < n_observations:
            x, y = (
                rng.uniform(bbox[0], bbox[2]),
                rng.uniform(bbox[1], bbox[3]),
            )
            if deln.find_simplex((x, y)) >= 0:
                result[i_sim, i_obs] = (x, y)
                i_obs += 1

    return result.squeeze()
