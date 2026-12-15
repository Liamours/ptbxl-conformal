"""Perincian setiap metode conformal pada tingkat yang sama dengan ClassCover (per-class threshold, M2): model utama, seed 42 kecuali dinyatakan lain.

B. Stabilitas coverage per kelas pada 1.000 split acak separuh-separuh rekaman TEST (rata-rata, simpangan baku, bagian split di bawah target).
C. Uji Wilcoxon berpasangan ukuran prediction set tiap metode terhadap M2, per rekaman TEST, alpha 0,10.
D. Coverage per kelompok usia dan jenis kelamin (aturan T07: kelompok dengan ≥ 30 rekaman positif uji), kalibrasi di VAL_B seperti E4.
Tidak ada pelatihan ulang dan tidak ada penyetelan.

Jalankan:  .venv/Scripts/python.exe scripts/conformal_detail.py
Keluaran:  results/metrics/<run>/conformal_comparison/{split_stability,paired_set_size,subgroups}.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from conformal_comparison import CLASSES, METHODS, RUN, sets_for  # noqa: E402
from ecgdig.config import code_fingerprint  # noqa: E402
from ecgdig.data.ptbxl import age_band, load_metadata  # noqa: E402
from ecgdig.models.temperature import apply_temperature, fit_temperature  # noqa: E402
from ecgdig.runlog import log_test_access  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RAW = Path("C:/researches/research-ecg-digitization/datasets/ptb-xl")
OUT = ROOT / "results/metrics" / RUN / "conformal_comparison"
SEED, SEED_SPLIT, N_SPLITS = 42, 11, 1000


def main() -> None:
    log_test_access(ROOT / "results/analyses/TEST_ACCESS_LOG.md", Path(RUN + "__local"), "bc7ff884924c", code_fingerprint(),
                    f"perincian metode conformal (split acak, Wilcoxon, subgrup) pada TEST, seed {SEED}")
    d = np.load(ROOT / "results/inferences" / RUN / f"seed_{SEED}" / "preds.npz")
    T = fit_temperature(d["logits_VAL_A"], d["y_VAL_A"])
    pA, pB, pT = (apply_temperature(d[f"logits_{P}"], T) for P in ("VAL_A", "VAL_B", "TEST"))
    yB, yT = d["y_VAL_B"].astype(bool), d["y_TEST"].astype(bool)
    n = len(pT)

    # B. split acak (kalibrasi dan uji dari TEST)
    rng = np.random.default_rng(SEED_SPLIT)
    perms = [rng.permutation(n) for _ in range(N_SPLITS)]
    rows = []
    for alpha in (0.10, 0.20):
        cov = {m: np.empty((N_SPLITS, 5)) for m in METHODS}
        for r, perm in enumerate(perms):
            cal, te = perm[: n // 2], perm[n // 2:]
            for m in METHODS:
                h = sets_for(m, None, pT[cal], pT[te], yT[cal], alpha)
                cov[m][r] = [h[yT[te][:, k], k].mean() for k in range(5)]
        for m, c in cov.items():
            avg = c.mean(axis=1)
            for k, name in enumerate(CLASSES):
                rows.append({"alpha": alpha, "method": m, "class": name, "mean": c[:, k].mean(), "sd": c[:, k].std(ddof=1), "p_below_target": float((c[:, k] < 1 - alpha).mean())})
            rows.append({"alpha": alpha, "method": m, "class": "average", "mean": avg.mean(), "sd": avg.std(ddof=1), "p_below_target": float((avg < 1 - alpha).mean())})
        print("split alpha", alpha, flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "split_stability.csv", index=False)

    # C. Wilcoxon berpasangan ukuran set terhadap M2, alpha 0,10
    sz = {m: sets_for(m, pA, pB, pT, yB, 0.10).sum(1).astype(float) for m in METHODS}
    rows = []
    for m in METHODS:
        if m == "M2":
            continue
        diff = sz[m] - sz["M2"]
        p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        rows.append({"method": m, "mean_diff_vs_M2": diff.mean(), "p_wilcoxon": p})
    pd.DataFrame(rows).round(6).to_csv(OUT / "paired_set_size.csv", index=False)

    # D. subgrup usia dan jenis kelamin
    meta = load_metadata(RAW)
    rows = []
    for var in ("sex", "age"):
        g = meta.loc[d["ecg_id_TEST"], "sex"].astype(int).astype(str).to_numpy() if var == "sex" else np.array([age_band(a, [50, 65, 80]) for a in meta.loc[d["ecg_id_TEST"], "age"]])
        for grp in sorted(set(g)):
            inT = g == grp
            for m in METHODS:
                h = sets_for(m, pA, pB, pT, yB, 0.10)
                for k, name in enumerate(CLASSES):
                    pos = yT[:, k] & inT
                    if pos.sum() >= 30:
                        rows.append({"variable": var, "group": grp, "class": name, "method": m, "n_pos": int(pos.sum()), "coverage": h[pos, k].mean()})
    sub = pd.DataFrame(rows)
    sub.round(4).to_csv(OUT / "subgroups.csv", index=False)
    s = sub.groupby("method").agg(cells=("coverage", "size"), mean_cov=("coverage", "mean"), below_85=("coverage", lambda v: int((v < .85).sum())))
    print(s.round(4)); print(pd.DataFrame(rows[:0]))
    print(pd.read_csv(OUT / "split_stability.csv").query("`class`=='average'").to_string(index=False))
    print(pd.read_csv(OUT / "paired_set_size.csv").to_string(index=False))


if __name__ == "__main__":
    main()
