
import pytest
import numpy as np
from src.unsupervised_learning import ScratchKMeans
from src.city_grid import CityGridNetwork
from src.unsupervised_learning import cluster_city_feeders
from src.fairness_metrics import (
    compute_jains_fairness_index,
    compute_gini_coefficient,
)


def test_scratch_kmeans_clustering():
    np.random.seed(42)
    c1 = np.random.randn(20, 2) + np.array([0, 0])
    c2 = np.random.randn(20, 2) + np.array([10, 10])
    c3 = np.random.randn(20, 2) + np.array([-10, 10])
    X = np.vstack([c1, c2, c3])

    kmeans = ScratchKMeans(n_clusters=3, seed=42)
    kmeans.fit(X)
    assert kmeans.centroids_.shape == (3, 2)
    assert len(np.unique(kmeans.labels_)) == 3
    assert kmeans.inertia_ > 0.0


def test_feeder_clustering_excludes_critical_exempt_areas():
    grid = CityGridNetwork()
    result = cluster_city_feeders(grid, k_clusters=20)
    clustered_ids = set(result.feeder_profiles_df["area_id"])
    non_exempt_ids = {
        feeder.area_id for feeder in grid.feeders if not feeder.is_critical_exempt
    }

    assert result.k == len(non_exempt_ids) == 19
    assert clustered_ids == non_exempt_ids
    assert "F01_HOSP" not in clustered_ids
    assert "is_critical_flag" not in result.feature_names


def test_jains_fairness_and_gini_indices():
    perfect_equal = [3.0, 3.0, 3.0, 3.0]
    assert compute_jains_fairness_index(perfect_equal) == pytest.approx(1.0, rel=1e-3)
    assert compute_gini_coefficient(perfect_equal) == pytest.approx(0.0, abs=1e-3)

    unfair = [12.0, 0.0, 0.0, 0.0]
    assert compute_jains_fairness_index(unfair) == pytest.approx(1.0 / 4.0, rel=1e-3)
    assert compute_gini_coefficient(unfair) > 0.70
