"""Analisis tambahan yang pada ClassCover (M2) sudah ada (E2 pada empat model, E5 kalibrator, E4 subgrup), dijalankan untuk semua metode.

A. Empat model (logit tersimpan, semua pelatihan yang ada): rata-rata coverage lima kelas, selisih coverage terbesar-terkecil antar kelas,
   ukuran set, alpha 0,10.
B. Kalibrator post-hoc (none, temp, temp_k, platt, isotonic, hist; fit VAL_A) pada model utama: rata-rata coverage dan ukuran set tiap metode.
C. Subgrup (jenis kelamin, usia, kualitas sinyal) pada model utama: coverage rata-rata lima kelas di tiap kelompok dengan kalibrasi bersama (marginal)
   dan dengan kalibrasi khusus kelompok (VAL_B kelompok itu); sel (kelas, kelompok) dengan ≥ 30 rekaman positif uji; jumlah sel di bawah 0,85.
Tanpa pelatihan ulang dan tanpa penyetelan.

Jalankan:  .venv/Scripts/python.exe scripts/conformal_extra.py
Keluaran:  results/metrics/c0_resnet1d18_crop250_v1/conformal_comparison/{models,calibrators,subgroups_full}.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from conformal_comparison import CLASSES, METHODS, RUN, SEEDS, sets_for  # noqa: E402
from ecgdig.config import code_fingerprint  # noqa: E402
from ecgdig.data.ptbxl import age_band, load_metadata  # noqa: E402
from ecgdig.models.calibrators import Calibrator  # noqa: E402
from ecgdig.models.temperature import apply_temperature, fit_temperature  # noqa: E402
from ecgdig.runlog import log_test_access  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RAW = Path("C:/researches/research-ecg-digitization/datasets/ptb-xl")
OUT = ROOT / "results/metrics" / RUN / "conformal_comparison"
MODELS = ("c0_resnet1d18_crop250_v1", "c0_resnet1d18_100hz_v1", "c0_resnet1d18_w16_v1", "feat194_logreg_v1")
A = 0.10


def load(model, seed):
    d = np.load(ROOT / "results/inferences" / model / f"seed_{seed}" / "preds.npz")
    return d, d["y_VAL_B"].astype(bool), d["y_TEST"].astype(bool)


def cov_of(h, yT):
    return np.array([h[yT[:, k], k].mean() for k in range(5)])


def main() -> None:
    log_test_access(ROOT / "results/analyses/TEST_ACCESS_LOG.md", Path(RUN + "__local"), "bc7ff884924c", code_fingerprint(),
                    "analisis tambahan semua metode conformal (empat model, kalibrator, subgrup) pada TEST")
    # A
    rows = []
    for model in MODELS:
        seeds = sorted(int(p.name.split("_")[1]) for p in (ROOT / "results/inferences" / model).glob("seed_*"))
        for seed in seeds:
            d, yB, yT = load(model, seed)
            T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
            pA, pB, pT = (apply_temperature(d[f"logits_{P}"], T) for P in ("VAL_A", "VAL_B", "TEST"))
            for m in METHODS:
                h = sets_for(m, pA, pB, pT, yB, A)
                c = cov_of(h, yT)
                rows.append({"model": model, "seed": seed, "method": m, "cov_avg": c.mean(), "cov_gap": c.max() - c.min(), "set_size": h.sum(1).mean()})
        print("A", model, flush=True)
    df = pd.DataFrame(rows)
    df.groupby(["model", "method"], sort=False)[["cov_avg", "cov_gap", "set_size"]].mean().round(4).reset_index().to_csv(OUT / "models.csv", index=False)
    # B
    rows = []
    for seed in SEEDS:
        d, yB, yT = load(RUN, seed)
        zA, yA = d["logits_VAL_A"], d["y_VAL_A"].astype(np.float64)
        for cm in ("none", "temp", "temp_k", "platt", "isotonic", "hist"):
            cal = Calibrator(cm).fit(zA, yA, n_bins=15)
            pA, pB, pT = cal.transform(zA), cal.transform(d["logits_VAL_B"]), cal.transform(d["logits_TEST"])
            for m in METHODS:
                h = sets_for(m, pA, pB, pT, yB, A)
                rows.append({"calibrator": cm, "method": m, "seed": seed, "cov_avg": cov_of(h, yT).mean(), "set_size": h.sum(1).mean()})
        print("B seed", seed, flush=True)
    pd.DataFrame(rows).groupby(["calibrator", "method"], sort=False)[["cov_avg", "set_size"]].mean().round(4).reset_index().to_csv(OUT / "calibrators.csv", index=False)
    # C
    meta = load_metadata(RAW)
    raw = pd.read_csv(RAW / "ptbxl_database.csv", index_col="ecg_id")
    qc = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
    noisy = (raw[qc].notna() & (raw[qc].astype(str).apply(lambda s: s.str.strip()) != "")).any(axis=1)

    def groups(ids):
        return {"sex": meta.loc[ids, "sex"].astype(int).astype(str).to_numpy(),
                "age": np.array([age_band(a, [50, 65, 80]) for a in meta.loc[ids, "age"]]),
                "quality": np.where(noisy.loc[ids].to_numpy(), "noisy", "clean")}
    rows = []
    for seed in SEEDS:
        d, yB, yT = load(RUN, seed)
        T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
        pA, pB, pT = (apply_temperature(d[f"logits_{P}"], T) for P in ("VAL_A", "VAL_B", "TEST"))
        gB, gT = groups(d["ecg_id_VAL_B"]), groups(d["ecg_id_TEST"])
        marg = {m: sets_for(m, pA, pB, pT, yB, A) for m in METHODS}
        for var in gT:
            for grp in sorted(set(gT[var])):
                inB, inT = gB[var] == grp, gT[var] == grp
                for m in METHODS:
                    hg = sets_for(m, pA, pB[inB], pT, yB[inB], A)
                    for k, name in enumerate(CLASSES):
                        pos = yT[:, k] & inT
                        if pos.sum() >= 30:
                            rows.append({"seed": seed, "variable": var, "group": grp, "class": name, "method": m, "n_pos": int(pos.sum()),
                                         "cov_marginal": marg[m][pos, k].mean(), "cov_group_calibrated": hg[pos, k].mean()})
        print("C seed", seed, flush=True)
    sub = pd.DataFrame(rows).groupby(["variable", "group", "class", "method"], sort=False).mean(numeric_only=True).reset_index().drop(columns="seed")
    sub.round(4).to_csv(OUT / "subgroups_full.csv", index=False)
    summ = sub.groupby("method").agg(cells=("cov_marginal", "size"), marg_avg=("cov_marginal", "mean"), marg_below85=("cov_marginal", lambda v: int((v < .85).sum())),
                                     grp_avg=("cov_group_calibrated", "mean"), grp_below85=("cov_group_calibrated", lambda v: int((v < .85).sum())))
    print(summ.round(4).to_string())
    print(pd.read_csv(OUT / "models.csv").pivot(index="method", columns="model", values="cov_avg").round(4).to_string())
    print(pd.read_csv(OUT / "models.csv").pivot(index="method", columns="model", values="set_size").round(4).to_string())
    print(pd.read_csv(OUT / "calibrators.csv").pivot(index="method", columns="calibrator", values="cov_avg").round(4).to_string())


if __name__ == "__main__":
    main()
