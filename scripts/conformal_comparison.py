"""Perbandingan ClassCover (per-class threshold) dengan metode conformal lain pada model utama, dari logit tersimpan.

Model utama: c0_resnet1d18_crop250_v1, 5 pelatihan (seed 42-46). Probabilitas = sigmoid(logit / T), T dari VAL_A
(sama dengan E2 dan E6). Kalibrasi di VAL_B, evaluasi di TEST. Tidak ada pelatihan ulang dan tidak ada penyetelan:
parameter RAPS dan jumlah kelompok ditetapkan di ``ecgdig.models.conformal_baselines`` sebelum percobaan.

Aturan klaim (TODO T51, ditulis 2026-10-29 sebelum hasil): terhadap metode tanpa jaminan per kelas, ClassCover lebih baik bila
interval 95% bootstrap menurut pasien dari selisih "kekurangan coverage terburuk" (metode dikurangi ClassCover) berada di atas 0,
dengan ukuran set di sampingnya; terhadap M2 selisih coverage tidak diharapkan.

Jalankan:  .venv/Scripts/python.exe scripts/conformal_comparison.py
Keluaran:  results/metrics/<run>/conformal_comparison/ dan results/metrics/tables_4dp/T11_main_conformal_comparison.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ecgdig.config import code_fingerprint
from ecgdig.eval.bootstrap import patient_bootstrap_weights, percentile_ci
from ecgdig.models.conformal import calibrate, predict_sets
from ecgdig.models.conformal_baselines import aps_sets, clustered_sets, raps_sets, rc3p_sets
from ecgdig.models.set_predictors import crc_lambda, crc_sets
from ecgdig.models.temperature import apply_temperature, fit_temperature
from ecgdig.runlog import log_test_access

RUN = "c0_resnet1d18_crop250_v1"
ROOT = Path(__file__).resolve().parents[3]
INF, MET, ANA = ROOT / "results/inferences" / RUN, ROOT / "results/metrics", ROOT / "results/analyses"
SEEDS = (42, 43, 44, 45, 46)
ALPHAS = (0.05, 0.10, 0.20)
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
BOOT_N, BOOT_SEED = 1000, 7  # sama dengan configs/stage3_c0_crop.yaml
METHODS = ("M0", "M1", "APS", "RAPS", "Clustered", "CRC", "RC3P", "M2")  # M2 = ClassCover = Mondrian = binary relevance


def sets_for(method, pA, pB, pT, yB, alpha):
    if method in ("M0", "M1", "M2"):
        if method == "M0":
            return pT >= 0.5
        return predict_sets(calibrate(method, pB, yB, alpha), pT)[0]
    if method == "APS":
        return aps_sets(pB, yB, pT, alpha)
    if method == "RAPS":
        return raps_sets(pB, yB, pT, alpha)
    if method == "Clustered":
        return clustered_sets(pB, yB, pT, alpha)
    if method == "CRC":
        return crc_sets(pT, crc_lambda(pB, yB, alpha))
    if method == "RC3P":
        return rc3p_sets(pB, yB, pT, alpha)
    raise ValueError(method)


def worst_shortfall(cov: np.ndarray, alpha: float) -> np.ndarray:
    """Kekurangan coverage terburuk di antara kelas: max_k max(0, 1 − α − cov_k); cov (..., K)."""
    return np.maximum(0.0, (1.0 - alpha) - cov).max(axis=-1)


def main() -> None:
    log_test_access(
        ANA / "TEST_ACCESS_LOG.md",
        Path(RUN + "__local"),
        "bc7ff884924c",  # experiment_hash run ini, dari results/metrics/<run>/e1/stage.json
        code_fingerprint(),
        f"perbandingan conformal lain (APS, RAPS, clustered, CRC, RC3P) pada TEST, seeds {list(SEEDS)}",
    )
    rows, boot = [], []
    ref_ids = None
    for seed in SEEDS:
        d = np.load(INF / f"seed_{seed}" / "preds.npz")
        if ref_ids is None:
            ref_ids = d["ecg_id_TEST"]
        assert np.array_equal(d["ecg_id_TEST"], ref_ids), "urutan TEST berbeda antar seed"
        T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
        pA, pB, pT = (apply_temperature(d[f"logits_{P}"], T) for P in ("VAL_A", "VAL_B", "TEST"))
        yB, yT = d["y_VAL_B"].astype(bool), d["y_TEST"].astype(bool)
        W = None
        if seed == SEEDS[0]:
            W = patient_bootstrap_weights(d["patient_id_TEST"], BOOT_N, np.random.default_rng(BOOT_SEED)).astype(np.float64)
        for alpha in ALPHAS:
            hits = {}
            for m in METHODS:
                h = sets_for(m, pA, pB, pT, yB, alpha)
                hits[m] = h
                cov = np.array([h[yT[:, k], k].mean() for k in range(len(CLASSES))])
                rows.append({"seed": seed, "alpha": alpha, "method": m, **{f"cov_{c}": cov[k] for k, c in enumerate(CLASSES)},
                             "cov_min": cov.min(), "cov_max": cov.max(), "worst_shortfall": worst_shortfall(cov, alpha),
                             "labels_per_record": h.sum(1).mean(), "empty_rate": float((h.sum(1) == 0).mean())})
            if W is None:
                continue
            def covb(h):  # (B, K) coverage per kelas pada tiap replika bootstrap
                return np.stack([(W @ (h[:, k] & yT[:, k])) / (W @ yT[:, k]) for k in range(len(CLASSES))], axis=1)
            ref = worst_shortfall(covb(hits["M2"]), alpha)
            for m in METHODS:
                if m == "M2":
                    continue
                diff = worst_shortfall(covb(hits[m]), alpha) - ref
                lo, hi = percentile_ci(diff)
                boot.append({"alpha": alpha, "method": m, "diff_mean": diff.mean(), "ci_lo": lo, "ci_hi": hi, "classcover_better": bool(lo > 0)})
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("seed", "alpha", "method")]
    summ = df.groupby(["alpha", "method"], sort=False)[num].mean().reset_index()
    # Pemeriksaan: angka yang sudah ada di tabel esai harus muncul lagi dari kode ini
    t3 = pd.read_csv(MET / "tables_4dp/T03_main_coverage_per_class.csv")
    for m, c in (("M0", "HYP"), ("M1", "HYP"), ("M2", "HYP"), ("M2", "MI")):
        ref = t3[(t3.method == m) & (t3["class"] == c) & (t3.alpha == 0.1)].coverage_mean.iloc[0]
        got = summ[(summ.alpha == 0.10) & (summ.method == m)][f"cov_{c}"].iloc[0]
        assert abs(ref - got) < 5e-4, (m, c, ref, got)
    out = MET / RUN / "conformal_comparison"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "by_seed.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(boot).to_csv(out / "bootstrap_vs_classcover.csv", index=False)
    tab = summ.merge(pd.DataFrame(boot), on=["alpha", "method"], how="left")
    tab.round(4).to_csv(MET / "tables_4dp/T11_main_conformal_comparison.csv", index=False)
    show = tab[tab.alpha == 0.10][["method", *[f"cov_{c}" for c in CLASSES], "cov_min", "worst_shortfall", "labels_per_record", "ci_lo", "ci_hi", "classcover_better"]]
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
