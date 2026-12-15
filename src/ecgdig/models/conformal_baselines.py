"""Metode conformal lain sebagai pembanding ClassCover (per-class threshold, M2 di ``conformal.py``).

Semua metode memakai probabilitas p (N, K) dari model yang sama dan mengembalikan ``has1`` bool (N, K):
kelas k masuk prediction set rekaman i. Kalibrasi memakai pasangan (rekaman, kelas positif), sehingga
cakupan yang dijamin adalah P(k ∈ Γ | y_k = 1) secara rata-rata pada pasangan itu, bukan per kelas.

- ``aps_sets``    : Adaptive Prediction Sets (Romano dkk. 2020), diadaptasi ke multi-label. Skor (i, k) = massa
                    kumulatif probabilitas ternormalisasi p/Σp dari kelas teratas sampai kelas k, k termasuk
                    (versi tanpa pengacakan, sedikit konservatif).
- ``raps_sets``   : Regularized APS (Angelopoulos dkk. 2021): skor APS + λ·max(0, peringkat − k_reg);
                    λ = 0,01 dan k_reg = 1 ditetapkan sebelum percobaan, tidak disetel pada data uji.
- ``clustered_sets``: Clustered conformal (Ding dkk. 2023): kelas dikelompokkan dengan k-means pada kuantil
                    skor 1 − p kelas itu, lalu satu ambang dihitung per kelompok (2 kelompok untuk 5 kelas).

- ``rc3p_sets``  : Rank Calibrated Class-conditional CP (Shi dkk. 2024, Algoritma 1, Opsi II), diadaptasi ke multi-label: per kelas c,
                    peringkat kelas c di antara K kelas, k̂(c) = min{k : ε_c^k < α} dengan ε_c^k = bagian rekaman positif kalibrasi kelas c yang
                    peringkatnya > k, α̂_c = α − ε_c^{k̂(c)}, ambang skor 1 − p dari rekaman positif kelas c pada tingkat α̂_c; kelas c masuk
                    set bila skornya ≤ ambang dan peringkatnya ≤ k̂(c). Skor 1 − p menggantikan skor APS pada makalah.

Mondrian per kelas (Vovk 2013) dan binary relevance (Lambrou dkk. 2016) dengan skor 1 − p sama dengan M2 dan M3,
sehingga tidak dihitung lagi.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from ecgdig.models.conformal import conformal_quantile

RAPS_LAMBDA = 0.01
RAPS_K_REG = 1


def mass_scores(p: np.ndarray, lam: float = 0.0, k_reg: int = 1) -> np.ndarray:
    """Skor APS (lam = 0) atau RAPS untuk setiap (rekaman, kelas), shape (N, K)."""
    q = np.asarray(p, dtype=np.float64)
    q = q / q.sum(axis=1, keepdims=True)
    order = np.argsort(-q, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(q, order, axis=1), axis=1)
    rank = np.arange(1, q.shape[1] + 1)[None, :]
    ranked = cum + lam * np.maximum(0, rank - k_reg)
    out = np.empty_like(ranked)
    np.put_along_axis(out, order, ranked, axis=1)
    return out


def aps_sets(p_cal, y_cal, p_test, alpha: float, lam: float = 0.0, k_reg: int = 1) -> np.ndarray:
    """Himpunan APS (lam = 0) atau RAPS pada data uji; ambang dari pasangan positif kalibrasi."""
    qhat = conformal_quantile(mass_scores(p_cal, lam, k_reg)[np.asarray(y_cal).astype(bool)], alpha)
    return mass_scores(p_test, lam, k_reg) <= qhat


def raps_sets(p_cal, y_cal, p_test, alpha: float) -> np.ndarray:
    return aps_sets(p_cal, y_cal, p_test, alpha, RAPS_LAMBDA, RAPS_K_REG)


def cluster_classes(p_cal, y_cal, n_clusters: int = 2) -> np.ndarray:
    """Label kelompok (K,) dari k-means pada kuantil skor 1 − p tiap kelas (rekaman positif kalibrasi)."""
    p, yb = np.asarray(p_cal, dtype=np.float64), np.asarray(y_cal).astype(bool)
    levels = np.linspace(0.1, 0.9, 9)
    emb = np.array([np.quantile(1.0 - p[yb[:, k], k], levels) for k in range(p.shape[1])])
    return KMeans(n_clusters, n_init=10, random_state=0).fit_predict(emb)


def clustered_sets(p_cal, y_cal, p_test, alpha: float, n_clusters: int = 2) -> np.ndarray:
    """Satu ambang per kelompok kelas, dari skor 1 − p semua pasangan positif di kelompok itu."""
    p, yb = np.asarray(p_cal, dtype=np.float64), np.asarray(y_cal).astype(bool)
    lab = cluster_classes(p, yb, n_clusters)
    q = np.empty(p.shape[1])
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        q[idx] = conformal_quantile(np.concatenate([1.0 - p[yb[:, k], k] for k in idx]), alpha)
    return (1.0 - np.asarray(p_test, dtype=np.float64)) <= q[None, :]


def rank_matrix(p) -> np.ndarray:
    """Peringkat tiap kelas dalam rekaman (1 = probabilitas tertinggi), shape (N, K)."""
    order = np.argsort(-np.asarray(p, dtype=np.float64), axis=1, kind="stable")
    ranks = np.empty(order.shape, dtype=np.int64)
    np.put_along_axis(ranks, order, np.arange(1, order.shape[1] + 1)[None, :].repeat(order.shape[0], 0), axis=1)
    return ranks


def rc3p_sets(p_cal, y_cal, p_test, alpha: float) -> np.ndarray:
    """RC3P Opsi II (Shi dkk. 2024) per kelas; lihat docstring modul untuk adaptasinya ke multi-label."""
    p, yb = np.asarray(p_cal, dtype=np.float64), np.asarray(y_cal).astype(bool)
    pt = np.asarray(p_test, dtype=np.float64)
    K = p.shape[1]
    r_cal, r_test = rank_matrix(p), rank_matrix(pt)
    out = np.zeros(pt.shape, dtype=bool)
    for c in range(K):
        pos = yb[:, c]
        r = r_cal[pos, c]
        eps = np.array([(r > k).mean() for k in range(1, K + 1)])  # galat top-k kelas c, k = 1..K
        k_hat = int(np.argmax(eps < alpha)) + 1  # eps_K = 0 < alpha, jadi selalu ada
        a_hat = alpha - eps[k_hat - 1]
        q = conformal_quantile(1.0 - p[pos, c], a_hat) if a_hat > 0 else float("inf")
        out[:, c] = ((1.0 - pt[:, c]) <= q) & (r_test[:, c] <= k_hat)
    return out
