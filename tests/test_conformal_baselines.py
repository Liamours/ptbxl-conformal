import numpy as np
import pytest

from ecgdig.models.conformal_baselines import aps_sets, cluster_classes, clustered_sets, mass_scores, raps_sets, rank_matrix, rc3p_sets


def test_mass_scores_worked_example() -> None:
    p = np.array([[0.3, 0.6, 0.1]])  # normalisasi tetap (jumlah 1); urutan teratas: kelas 1, 0, 2
    assert mass_scores(p)[0] == pytest.approx([0.9, 0.6, 1.0])
    assert mass_scores(p, lam=0.1, k_reg=1)[0] == pytest.approx([1.0, 0.6, 1.2])  # penalti 0,1·(peringkat − 1)


def _data(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(rng.beta(0.6, 1.2, size=(n, 5)), 0.01, 0.99)
    return p, rng.random((n, 5)) < p


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_pair_coverage_of_aps_raps_and_clusters_reaches_target(alpha: float) -> None:
    rng = np.random.default_rng(0)
    pc, yc = _data(6000, rng)
    pt, yt = _data(6000, rng)
    for sets in (aps_sets(pc, yc, pt, alpha), raps_sets(pc, yc, pt, alpha)):
        assert sets[yt].mean() >= 1 - alpha - 0.02  # cakupan pasangan (rekaman, kelas positif)
    h = clustered_sets(pc, yc, pt, alpha, n_clusters=2)
    lab = cluster_classes(pc, yc, 2)
    for c in np.unique(lab):
        idx = lab == c
        assert h[:, idx][yt[:, idx]].mean() >= 1 - alpha - 0.02  # cakupan tiap kelompok


def test_rank_matrix_and_rc3p_class_coverage() -> None:
    assert rank_matrix(np.array([[0.2, 0.7, 0.1]]))[0].tolist() == [2, 1, 3]
    rng = np.random.default_rng(1)
    pc, yc = _data(8000, rng)
    pt, yt = _data(8000, rng)
    h = rc3p_sets(pc, yc, pt, 0.1)
    for c in range(5):
        assert h[yt[:, c], c].mean() >= 0.9 - 0.03  # cakupan per kelas