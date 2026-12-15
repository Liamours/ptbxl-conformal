"""Sisi biaya setiap metode conformal: kelas yang dimasukkan padahal bukan diagnosis rekaman, dan ketepatan set; plus interval bootstrap coverage.

Model utama, 5 pelatihan, alpha 0,05, 0,10 dan 0,20, kalibrasi VAL_B, evaluasi TEST. Tanpa pelatihan ulang dan tanpa penyetelan.
- false_flag: rata-rata atas kelas dari bagian rekaman negatif kelas itu yang tetap memuat kelas tersebut (kelas berlebih).
- exact_set: bagian rekaman yang setnya tepat sama dengan himpunan label benar.
- singleton: bagian rekaman dengan set berisi tepat satu kelas.
- cov_ci: interval 95% bootstrap menurut pasien dari rata-rata coverage lima kelas (pelatihan pertama, alpha 0,10).

Jalankan:  .venv/Scripts/python.exe scripts/conformal_cost.py
Keluaran:  results/metrics/<run>/conformal_comparison/cost.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from conformal_comparison import ALPHAS, BOOT_N, BOOT_SEED, INF, METHODS, RUN, SEEDS, sets_for  # noqa: E402
from ecgdig.config import code_fingerprint  # noqa: E402
from ecgdig.eval.bootstrap import patient_bootstrap_weights, percentile_ci  # noqa: E402
from ecgdig.models.temperature import apply_temperature, fit_temperature  # noqa: E402
from ecgdig.runlog import log_test_access  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    log_test_access(ROOT / "results/analyses/TEST_ACCESS_LOG.md", Path(RUN + "__local"), "bc7ff884924c", code_fingerprint(),
                    f"sisi biaya metode conformal dan interval bootstrap pada TEST, seeds {list(SEEDS)}")
    rows = []
    for seed in SEEDS:
        d = np.load(INF / f"seed_{seed}" / "preds.npz")
        T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
        pA, pB, pT = (apply_temperature(d[f"logits_{P}"], T) for P in ("VAL_A", "VAL_B", "TEST"))
        yB, yT = d["y_VAL_B"].astype(bool), d["y_TEST"].astype(bool)
        W = patient_bootstrap_weights(d["patient_id_TEST"], BOOT_N, np.random.default_rng(BOOT_SEED)).astype(np.float64) if seed == SEEDS[0] else None
        for alpha in ALPHAS:
            for m in METHODS:
                h = sets_for(m, pA, pB, pT, yB, alpha)
                ff = float(np.mean([h[~yT[:, k], k].mean() for k in range(5)]))
                row = {"seed": seed, "alpha": alpha, "method": m, "false_flag": ff, "exact_set": float((h == yT).all(1).mean()),
                       "singleton": float((h.sum(1) == 1).mean()), "cov_avg": float(np.mean([h[yT[:, k], k].mean() for k in range(5)]))}
                if W is not None and alpha == 0.10:
                    avg = np.mean([(W @ (h[:, k] & yT[:, k])) / (W @ yT[:, k]) for k in range(5)], axis=0)
                    row["cov_ci_lo"], row["cov_ci_hi"] = percentile_ci(avg)
                rows.append(row)
        print("seed", seed, flush=True)
    df = pd.DataFrame(rows)
    num = ["false_flag", "exact_set", "singleton", "cov_avg"]
    s = df.groupby(["alpha", "method"], sort=False)[num].mean().reset_index()
    ci = df[df.seed == SEEDS[0]][["alpha", "method", "cov_ci_lo", "cov_ci_hi"]].dropna()
    s = s.merge(ci, on=["alpha", "method"], how="left")
    s.round(4).to_csv(ROOT / "results/metrics" / RUN / "conformal_comparison" / "cost.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
