from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.spatial import KDTree

from squidpy.gr import ripley

CLUSTER_KEY = "leiden"


def test_ripley_L_unsupported_metric_raises(adata_ripley: AnnData):
    with pytest.raises(ValueError, match="Unsupported metric"):
        ripley(adata_ripley, cluster_key=CLUSTER_KEY, mode="L", metric="cosine")


def test_ripley_G_max_dist_below_largest_distance():
    coords = np.random.default_rng(0).uniform(0, 100, size=(300, 2))
    clusters = pd.Categorical(["a"] * 100 + ["b"] * 200)
    adata = AnnData(np.zeros((300, 1)), obs={"cluster": clusters}, obsm={"spatial": coords})

    res = ripley(adata, cluster_key="cluster", mode="G", n_neigh=1, n_simulations=2, max_dist=5, n_steps=6, copy=True)

    distances, _ = KDTree(coords[:100]).query(coords[100:])
    expected = (distances[:, None] <= res["bins"]).mean(axis=0)
    assert expected[-1] < 1
    stats = res["G_stat"]
    np.testing.assert_allclose(stats.loc[stats["cluster"] == "a", "stats"], expected)


def test_ripley_F_shares_reference_points():
    coords = np.random.default_rng(0).uniform(0, 100, size=(100, 2))
    clusters = pd.Categorical(["a"] * 100 + ["b"] * 100)
    adata = AnnData(np.zeros((200, 1)), obs={"cluster": clusters}, obsm={"spatial": np.vstack([coords, coords])})

    stats = ripley(adata, cluster_key="cluster", mode="F", n_simulations=2, rng=0, copy=True)["F_stat"]

    np.testing.assert_array_equal(
        stats.loc[stats["cluster"] == "a", "stats"].to_numpy(),
        stats.loc[stats["cluster"] == "b", "stats"].to_numpy(),
    )


@pytest.mark.parametrize("mode", ["F", "G"])
def test_ripley_simulations_use_n_neigh(adata_ripley: AnnData, mode: str):
    kwargs = {"cluster_key": CLUSTER_KEY, "mode": mode, "n_simulations": 3, "n_steps": 10, "rng": 0, "copy": True}
    sims_1 = ripley(adata_ripley, n_neigh=1, **kwargs)["sims_stat"]["stats"].to_numpy()
    sims_3 = ripley(adata_ripley, n_neigh=3, **kwargs)["sims_stat"]["stats"].to_numpy()

    # pooling the 3 nearest distances shifts mass right, so the curve can only drop
    assert np.all(sims_3 <= sims_1)
    assert np.any(sims_3 < sims_1)


@pytest.mark.parametrize("mode", ["F", "G"])
def test_ripley_null_matches_cluster_size(mode: str):
    """Under complete spatial randomness each cluster lies inside its own null, whatever its size."""
    rng = np.random.default_rng(0)
    adata = AnnData(np.zeros((1000, 1)), obsm={"spatial": rng.uniform(0, 1000, size=(1000, 2))})
    adata.obs[CLUSTER_KEY] = pd.Categorical(["big"] * 900 + ["small"] * 100)

    res = ripley(adata, cluster_key=CLUSTER_KEY, mode=mode, n_neigh=1, n_simulations=39, max_dist=50, rng=0, copy=True)

    for name in ("big", "small"):
        obs = res[f"{mode}_stat"].query(f"{CLUSTER_KEY} == @name")["stats"].to_numpy()
        sims = res["sims_stat"].query(f"{CLUSTER_KEY} == @name")
        sims = sims.pivot(index="bins", columns="simulations", values="stats").to_numpy()
        # a null with the wrong number of points puts the cluster many standard deviations away
        assert np.all(np.abs(obs - sims.mean(axis=1)) <= 4 * sims.std(axis=1) + 1e-9), name


@pytest.mark.parametrize("mode", ["F", "G", "L"])
def test_ripley_modes(adata_ripley: AnnData, mode: str):
    adata = adata_ripley

    ripley(adata, cluster_key=CLUSTER_KEY, mode=mode)

    UNS_KEY = f"{CLUSTER_KEY}_ripley_{mode}"

    # assert uns
    assert UNS_KEY in adata.uns.keys()
    assert f"{mode}_stat" in adata.uns[UNS_KEY].keys()
    assert "sims_stat" in adata.uns[UNS_KEY].keys()
    assert "bins" in adata.uns[UNS_KEY].keys()
    assert "pvalues" in adata.uns[UNS_KEY].keys()

    obs_df = adata.uns[UNS_KEY][f"{mode}_stat"]
    sims_df = adata.uns[UNS_KEY]["sims_stat"]
    bins = adata.uns[UNS_KEY]["bins"]
    pvalues = adata.uns[UNS_KEY]["pvalues"]

    # assert shapes
    np.testing.assert_array_equal(adata.obs[CLUSTER_KEY].cat.categories, obs_df[CLUSTER_KEY].cat.categories)
    assert set(sims_df.columns) == {"bins", CLUSTER_KEY, "simulations", "stats"}
    assert pvalues.shape[0] == adata.obs[CLUSTER_KEY].cat.categories.shape[0]
    assert bins.shape[0] == 50


@pytest.mark.parametrize("mode", ["F", "G", "L"])
@pytest.mark.parametrize(
    "n_simulations",
    [20, 50],
)
@pytest.mark.parametrize(
    "n_observations",
    [10, 100],
)
@pytest.mark.parametrize(
    "max_dist",
    [None, 1000],
)
@pytest.mark.parametrize(
    "n_steps",
    [2, 50, 100],
)
def test_ripley_results(
    adata_ripley: AnnData, mode: str, n_simulations: int, n_observations: int, max_dist: np.float_, n_steps: int
):
    adata = adata_ripley
    n_clusters = adata.obs[CLUSTER_KEY].cat.categories.shape[0]

    res = ripley(
        adata,
        cluster_key=CLUSTER_KEY,
        mode=mode,
        n_simulations=n_simulations,
        n_observations=n_observations,
        max_dist=max_dist,
        n_steps=n_steps,
        copy=True,
    )

    obs_df = res[f"{mode}_stat"]
    sims_df = res["sims_stat"]
    bins = res["bins"]
    pvalues = res["pvalues"]

    # assert shapes
    assert obs_df.shape == (n_steps * n_clusters, 3)
    assert bins.shape == (n_steps,)
    assert sims_df.shape == (n_steps * n_simulations * n_clusters, 4)
    assert pvalues.shape == (n_clusters, n_steps)

    # assert first values is 0
    assert sims_df.bins.values[0] == 0.0
    assert sims_df.bins.values[0] == obs_df.bins.values[0]
    assert sims_df.stats.values[0] == 0.0
    assert sims_df.stats.values[0] == obs_df.stats.values[0]

    # assert n_zeros == n_clusters
    idx = np.nonzero(obs_df.bins.values)[0]
    assert idx.shape[0] == n_steps * n_clusters - n_clusters


@pytest.mark.parametrize("mode", ["F", "G", "L"])
def test_ripley_rng(adata_ripley: AnnData, mode: str):
    """Same seed reproduces simulations, different seeds change them, and simulations are not all identical."""
    adata = adata_ripley
    kw = {"cluster_key": CLUSTER_KEY, "mode": mode, "n_simulations": 20, "copy": True}

    res1 = ripley(adata, rng=np.random.default_rng(42), **kw)
    res2 = ripley(adata, rng=np.random.default_rng(42), **kw)
    res3 = ripley(adata, rng=np.random.default_rng(43), **kw)

    index = ["bins", CLUSTER_KEY]
    sims1 = res1["sims_stat"].pivot(index=index, columns="simulations", values="stats").to_numpy()
    sims2 = res2["sims_stat"].pivot(index=index, columns="simulations", values="stats").to_numpy()
    sims3 = res3["sims_stat"].pivot(index=index, columns="simulations", values="stats").to_numpy()

    # same seed -> identical simulations
    np.testing.assert_array_equal(sims1, sims2)
    # different seed -> different simulations
    assert not np.array_equal(sims1, sims3)
    # regression: simulations must not all be identical to each other
    # (previously every simulation reused the same seed and produced the same point pattern)
    assert not np.allclose(sims1, sims1[:, [0]])


def test_ripley_L_csr_is_identity():
    """Under complete spatial randomness L(d) ~ d for every cluster and for the simulations, whatever their size."""
    rng = np.random.default_rng(0)
    n = 2000
    adata = AnnData(np.zeros((n, 1)), obsm={"spatial": rng.uniform(0, 1000, size=(n, 2))})
    adata.obs[CLUSTER_KEY] = pd.Categorical(rng.choice(["a", "b"], size=n, p=[0.8, 0.2]))

    res = ripley(
        adata,
        cluster_key=CLUSTER_KEY,
        mode="L",
        n_simulations=10,
        n_observations=500,
        max_dist=100,
        n_steps=5,
        copy=True,
        rng=0,
    )
    bins = res["bins"]
    obs = res["L_stat"].pivot(index="bins", columns=CLUSTER_KEY, values="stats").to_numpy()
    sims = res["sims_stat"].groupby("bins", observed=True)["stats"].mean().to_numpy()

    # no edge correction, so L(d) is slightly below d near the border of the region
    np.testing.assert_allclose(obs[1:] / bins[1:, None], 1, atol=0.1)
    np.testing.assert_allclose(sims[1:] / bins[1:], 1, atol=0.1)


@pytest.mark.parametrize("mode", ["F", "G", "L"])
def test_ripley_pvalues_monte_carlo_bounds(adata_ripley: AnnData, mode: str):
    """The observed pattern counts as one of the `n_simulations + 1` patterns, so no p-value is below 1 / (n + 1)."""
    n_simulations = 9
    res = ripley(adata_ripley, cluster_key=CLUSTER_KEY, mode=mode, n_simulations=n_simulations, copy=True, rng=0)
    pvalues = res["pvalues"]

    assert pvalues.min() >= 1 / (n_simulations + 1)
    assert pvalues.max() <= 1
    # at distance 0 the observed and every simulated statistic are 0, i.e. all tied
    np.testing.assert_array_equal(pvalues[:, 0], 1)
