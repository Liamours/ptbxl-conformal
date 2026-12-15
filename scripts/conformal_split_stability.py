"""Stabilitas coverage per kelas pada split acak berulang: per-class threshold (M2) dan RC3P, model utama seed 42.

Rekaman TEST dipecah acak separuh-separuh (kalibrasi/uji) 1.000 kali, seperti E3 tetapi per rekaman agar RC3P memperoleh peringkat kelas.
Tiap metode dikalibrasi pada separuh kalibrasi dan dievaluasi pada rekaman positif separuh uji. Dilaporkan rata-rata, simpangan baku,
dan bagian split dengan coverage < 1 − α, per kelas. Tidak ada pelatihan ulang, tidak ada penyetelan.

Jalankan:  .venv/Scripts/python.exe scripts/conformal_split_stability.py
Keluaran:  results/metrics/<run>/conformal_comparison/split_stability.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ecgdig.config import code_fingerprint
from ecgdig.models.conformal import calibrate, predict_sets
from ecgdig.models.conformal_baselines import rc3p_sets
from ecgdig.models.temperature import apply_temperature, fit_temperature
from ecgdig.runlog import log_test_access

RUN, SEED, SEED_SPLIT, N_SPLITS = "c0_resnet1d18_crop250_v1", 42, 11, 1000
ROOT = Path(__file__).resolve().parents[3]
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def main() -> None:
    log_test_access(ROOT / "results/analyses/TEST_ACCESS_LOG.md", Path(RUN + "__local"), "bc7ff884924c", code_fingerprint(),
                    f"stabilitas coverage pada split acak TEST (M2 dan RC3P), seed {SEED}, {N_SPLITS} split")
    d = np.load(ROOT / "results/inferences" / RUN / f"seed_{SEED}" / "preds.npz")
    T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
    p, y = apply_temperature(d["logits_TEST"], T), d["y_TEST"].astype(bool)
    n = len(p)
    rng = np.random.default_rng(SEED_SPLIT)
    rows = []
    for alpha in (0.10, 0.20):
        cov = {m: np.empty((N_SPLITS, len(CLASSES))) for m in ("M2", "RC3P")}
        for r in range(N_SPLITS):
            perm = rng.permutation(n)
            cal, te = perm[: n // 2], perm[n // 2:]
            h = {"M2": predict_sets(calibrate("M2", p[cal], y[cal], alpha), p[te])[0], "RC3P": rc3p_sets(p[cal], y[cal], p[te], alpha)}
            for m, hm in h.items():
                cov[m][r] = [hm[y[te][:, k], k].mean() for k in range(len(CLASSES))]
        for m, c in cov.items():
            for k, name in enumerate(CLASSES):
                rows.append({"alpha": alpha, "method": m, "class": name, "mean": c[:, k].mean(), "sd": c[:, k].std(ddof=1),
                             "p_below_target": float((c[:, k] < 1 - alpha).mean()), "q05": float(np.quantile(c[:, k], .05))})
            rows.append({"alpha": alpha, "method": m, "class": "average", "mean": c.mean(), "sd": c.mean(axis=1).std(ddof=1),
                         "p_below_target": float((c.mean(axis=1) < 1 - alpha).mean()), "q05": float(np.quantile(c.mean(axis=1), .05))})
    df = pd.DataFrame(rows)
    out = ROOT / "results/metrics" / RUN / "conformal_comparison" / "split_stability.csv"
    df.round(4).to_csv(out, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
