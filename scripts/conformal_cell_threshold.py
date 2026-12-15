"""Kepekaan hitungan "sel di bawah batas" terhadap pilihan batas dan ukuran sel minimum, untuk semua metode.

Sel = (kelas, kelompok jenis kelamin, usia atau kualitas sinyal) pada TEST, model utama, 5 pelatihan, alpha 0,10, kalibrasi bersama (marginal).
Batas 0,85 tidak memiliki dasar statistik, sehingga dilaporkan:
 (1) sebaran coverage sel (minimum, persentil 10 dan 25, median),
 (2) hitungan sel di bawah batas 0,80, 0,85, 0,88, 0,90 dan ukuran sel minimum 10, 20, 30, 50 rekaman positif uji,
 (3) hitungan sel yang coverage-nya lebih rendah dari target 0,9 secara bermakna (uji binomial satu sisi, p < 0,05, terhadap Binomial(m, 0,9));
     karena sel yang tepat pada target pun ditandai dengan peluang 5%, banyak sel yang diharapkan ditandai karena kebetulan = 0,05 × jumlah sel.
Tanpa pelatihan ulang dan tanpa penyetelan.

Jalankan:  .venv/Scripts/python.exe scripts/conformal_cell_threshold.py
Keluaran:  results/metrics/c0_resnet1d18_crop250_v1/conformal_comparison/{cells_all,cell_threshold_sweep}.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from conformal_comparison import CLASSES, METHODS, RUN, SEEDS, sets_for  # noqa: E402
from ecgdig.config import code_fingerprint  # noqa: E402
from ecgdig.data.ptbxl import age_band, load_metadata  # noqa: E402
from ecgdig.models.temperature import apply_temperature, fit_temperature  # noqa: E402
from ecgdig.runlog import log_test_access  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RAW = Path("C:/researches/research-ecg-digitization/datasets/ptb-xl")
OUT = ROOT / "results/metrics" / RUN / "conformal_comparison"
A = 0.10


def main() -> None:
    log_test_access(ROOT / "results/analyses/TEST_ACCESS_LOG.md", Path(RUN + "__local"), "bc7ff884924c", code_fingerprint(),
                    "kepekaan batas sel subgrup untuk semua metode conformal pada TEST")
    meta = load_metadata(RAW)
    raw = pd.read_csv(RAW / "ptbxl_database.csv", index_col="ecg_id")
    qc = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
    noisy = (raw[qc].notna() & (raw[qc].astype(str).apply(lambda s: s.str.strip()) != "")).any(axis=1)
    rows = []
    for seed in SEEDS:
        d = np.load(ROOT / "results/inferences" / RUN / f"seed_{seed}" / "preds.npz")
        T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
        pA, pB, pT = (apply_temperature(d[f"logits_{P}"], T) for P in ("VAL_A", "VAL_B", "TEST"))
        yB, yT = d["y_VAL_B"].astype(bool), d["y_TEST"].astype(bool)
        ids = d["ecg_id_TEST"]
        g = {"sex": meta.loc[ids, "sex"].astype(int).astype(str).to_numpy(), "age": np.array([age_band(a, [50, 65, 80]) for a in meta.loc[ids, "age"]]),
             "quality": np.where(noisy.loc[ids].to_numpy(), "noisy", "clean")}
        for m in METHODS:
            h = sets_for(m, pA, pB, pT, yB, A)
            for var, lab in g.items():
                for grp in sorted(set(lab)):
                    inT = lab == grp
                    for k, name in enumerate(CLASSES):
                        pos = yT[:, k] & inT
                        if pos.sum() >= 10:
                            x = int(h[pos, k].sum()); mm = int(pos.sum())
                            rows.append({"seed": seed, "method": m, "variable": var, "group": grp, "class": name, "n_pos": mm, "coverage": x / mm,
                                         "p_low": float(stats.binom.cdf(x, mm, 1 - A))})
        print("seed", seed, flush=True)
    cells = pd.DataFrame(rows)
    cells.round(4).to_csv(OUT / "cells_all.csv", index=False)
    flag = cells.assign(flag=cells.p_low < 0.05).groupby(["method", "variable", "group", "class"]).agg(n_pos=("n_pos", "first"), coverage=("coverage", "mean"), flag_share=("flag", "mean")).reset_index()
    flag.round(4).to_csv(ROOT / "results/metrics/tables_4dp/T12_main_cell_significance.csv", index=False)  # read by the deck (limit slide)
    out = []
    for minpos in (10, 20, 30, 50):
        c = cells[cells.n_pos >= minpos]
        for m, v in c.groupby("method"):
            per = v.groupby(["variable", "group", "class"]).agg(cov=("coverage", "mean"), p=("p_low", "mean")).reset_index()  # mean of 5 trainings per cell
            row = {"min_pos": minpos, "method": m, "cells": len(per), "cov_min": per["cov"].min(), "cov_p10": per["cov"].quantile(.1), "cov_p25": per["cov"].quantile(.25), "cov_median": per["cov"].median()}
            for t in (0.80, 0.85, 0.88, 0.90):
                row[f"below_{int(t * 100)}"] = int((per["cov"] < t).sum())
            row["signif_low"] = round(float((v["p_low"] < 0.05).groupby([v.variable, v.group, v["class"]]).mean().sum()), 2)  # cells flagged, mean over the 5 trainings
            row["chance_expected"] = round(0.05 * len(per), 2)
            out.append(row)
    sw = pd.DataFrame(out).round(4)
    sw.to_csv(OUT / "cell_threshold_sweep.csv", index=False)
    print(sw[sw.min_pos == 30].to_string(index=False))
    print(sw[sw.method.isin(["M2", "RC3P", "APS"])].to_string(index=False))


if __name__ == "__main__":
    main()
