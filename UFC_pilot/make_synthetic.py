# Data SINTETIS hanya untuk menguji kode. Hasilnya TIDAK bermakna ilmiah.
import numpy as np, pandas as pd
rng = np.random.default_rng(0); nF = 300; N = 3000
F = pd.DataFrame({"name": [f"Fighter {i}" for i in range(nF)], "age": rng.normal(30, 4, nF), "h": rng.normal(176, 8, nF), "reach": rng.normal(180, 9, nF),
                  "wt": rng.normal(170, 25, nF), "abs": rng.gamma(4, 1, nF), "sig": rng.gamma(5, 1, nF), "head_abs": rng.gamma(3, 1, nF)})
rows = []; dates = pd.date_range("2010-01-01", "2021-12-31", periods=N)
for i in range(N):
    a, b = rng.choice(nF, 2, replace=False); A, B = F.loc[a], F.loc[b]
    z = -1.2 + 0.25 * (A["abs"] + B["abs"] - 8) + 0.02 * (A["age"] + B["age"] - 60)
    ko = rng.random() < 1 / (1 + np.exp(-z)); win_by = "KO/TKO" if ko else rng.choice(["Decision - Unanimous", "Submission", "Decision - Split"])
    r = {"R_fighter": A["name"], "B_fighter": B["name"], "date": dates[i], "win_by": win_by, "weight_class": rng.choice(["Lightweight", "Welterweight", "Heavyweight"]),
         "no_of_rounds": rng.choice([3, 5], p=[.9, .1]), "title_bout": bool(rng.random() < .05), "finish_round": rng.integers(1, 4), "total_fight_time_secs": rng.integers(60, 900)}
    for P, X in (("R_", A), ("B_", B)):
        r[P + "age"] = X["age"]; r[P + "Height_cms"] = X["h"]; r[P + "Reach_cms"] = X["reach"]; r[P + "Weight_lbs"] = X["wt"]
        r[P + "wins"] = rng.integers(0, 20); r[P + "losses"] = rng.integers(0, 10); r[P + "avg_SIG_STR_landed"] = X["sig"]
        r[P + "avg_opp_SIG_STR_landed"] = X["abs"] + rng.normal(0, .3); r[P + "avg_opp_HEAD_landed"] = X["head_abs"] + rng.normal(0, .3); r[P + "Stance"] = rng.choice(["Orthodox", "Southpaw"])
        if rng.random() < .1: r[P + "avg_opp_SIG_STR_landed"] = np.nan
    rows.append(r)
pd.DataFrame(rows).to_csv("data/synthetic.csv", index=False); print("ok")
