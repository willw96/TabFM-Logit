"""
RUMBoost (Salvade and Hillel, Transportation Research Part C, 2025) as a baseline, with
the authors' package (github.com/big-ucl/rumboost, commit 068070f, lightgbm 4.5.0).
Every utility is a sum of boosted trees, monotone in cost, time and the other
attributes with a known sign.

Variants
    rumboost     one ensemble per alternative, depth-1 trees, no interactions. The
                 authors' default settings (learning rate 0.1, up to 3,000 rounds,
                 stop after 100 rounds without a better validation NLL).
    rumboost_fe  the authors' functional effect model: the same attribute ensembles
                 plus, per alternative, an unrestricted ensemble on the person's
                 characteristics. That ensemble is tuned by random search in the
                 authors' ranges on validation NLL, once per dataset.

Each utility sees its own alternative's attributes and all personal covariates, so
the model uses the same information as the foundation models. As in the logit,
annual-pass holders face zero cost on train and Swissmetro. The package has no
availability masks. As the authors do, training keeps only rows with every
alternative available, and prediction gives unavailable alternatives zero
probability. Ten training-bootstrap replicates with the indices of the paper's runs.
The number of rounds is chosen on validation, then the model is refitted with it.

    python -m tabfm_logit.run_rumboost --variant rumboost --dataset swissmetro_resp --seeds 0-9 --jobs 6
    python -m tabfm_logit.run_rumboost --variant rumboost_fe --dataset swissmetro_resp --tune 30 --jobs 6
"""
import argparse
import contextlib
import copy
import io
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tabfm_logit.audit import audit, compute_monotonicity, CONFIGS  # noqa: E402
from tabfm_logit.data import load_splits, get_Xy, DATASET_FEATURES  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rumboost"
SPEC = {
    "s": ([{"TRAIN_TT": -1, "TRAIN_COST": -1, "TRAIN_HE": -1}, {"SM_TT": -1, "SM_COST": -1, "SM_HE": -1},
           {"CAR_TT": -1, "CAR_CO": -1}], ["AGE", "INCOME", "GA", "LUGGAGE", "PURPOSE"]),
    "l": ([{"dur_walking": -1, "distance": -1}, {"dur_cycling": -1, "distance": -1},
           {"dur_pt_total": -1, "cost_transit": -1, "distance": -1},
           {"dur_driving": -1, "cost_driving": -1, "distance": -1}],
          ["age", "female", "driving_license", "car_ownership"]),
    "i": ([{f"price{k}": -1, f"function{k}": 1, f"label{k}": 1} for k in (1, 2, 3)],
          ["age", "education", "Female", "secbehav", "cond_SbD", "cond_info_label_high", "cond_Graded_D",
           "cond_Graded_A", "cond_Graded_G", "cond_info_label_low"]),
}


def frame(ds, X):
    d = pd.DataFrame(X, columns=DATASET_FEATURES[ds]).astype(float)
    if ds[0] == "s":
        d["TRAIN_COST"], d["SM_COST"] = d.TRAIN_CO * (1 - d.GA), d.SM_CO * (1 - d.GA)
    return d


def available(ds, X):
    if ds[0] != "s":
        return np.ones((len(X), len(SPEC[ds[0]][0])), bool)
    return frame(ds, X)[["TRAIN_AV", "SM_AV", "CAR_AV"]].to_numpy() > 0


def structure(ds, variant, fe=None):
    base = {"monotone_constraints_method": "advanced", "learning_rate": 0.1, "num_threads": 1, "verbosity": -1, "seed": 0}
    attrs, person = SPEC[ds[0]]

    def additive(k, v):
        return {"utility": [k], "variables": list(v), "shared": False,
                "boosting_params": {**base, "max_depth": 1, "monotone_constraints": list(v.values()),
                                    "interaction_constraints": [[i] for i in range(len(v))]}}
    if variant == "rumboost":
        return [additive(k, {**v, **{p: 0 for p in person}}) for k, v in enumerate(attrs)]
    out = []
    for k, v in enumerate(attrs):
        out += [additive(k, v), {"utility": [k], "variables": person, "shared": False,
                                 "boosting_params": {**base, "monotone_constraints": [0] * len(person), **fe}}]
    return out


def fit(ds, variant, X, y, Xv=None, yv=None, rounds=3000, fe=None):
    from rumboost.rumboost import rum_train
    keep = available(ds, X).all(1)
    J, s = len(SPEC[ds[0]][0]), structure(ds, variant, fe)
    spec = {"general_params": {"num_classes": J, "verbosity": -1, "num_iterations": rounds, "num_threads": 1,
                               "early_stopping_round": 100 if Xv is not None else None,
                               "max_booster_to_update": len(s)}, "rum_structure": copy.deepcopy(s)}
    data = lambda X, y: lgb.Dataset(frame(ds, X), label=y, free_raw_data=False, params={"verbosity": -1})  # noqa: E731
    valid = None
    if Xv is not None:
        k = available(ds, Xv).all(1)
        valid = [data(Xv[k], yv[k])]
    with contextlib.redirect_stdout(io.StringIO()):
        return rum_train(data(X[keep], y[keep]), spec, valid_sets=valid)


def predictor(ds, model):
    """Probabilities with unavailable alternatives set to zero."""
    def predict(X):
        d = frame(ds, X)
        U = np.zeros((len(d), len(SPEC[ds[0]][0]))) + np.asarray(model.asc)
        for s, b in zip(model.rum_structure, model.boosters):
            U[:, s["utility"][0]] += b.predict(d[s["variables"]], raw_score=True, num_iteration=-1)
        return softmax(np.where(available(ds, X), U, -np.inf), axis=1)
    return predict


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


def flat_share(predict, ds, X, frac):
    """Share of audited rows whose probability does not move at all."""
    X, out = np.asarray(X, dtype=np.float32), []
    p = predict(X)
    for col, alt in CONFIGS[ds].cost_alt_pairs:
        m = (p[:, alt] > 0.01) & (X[:, col] > 0)
        Z = X.copy()
        Z[:, col] += frac * (X[:, col].max() - X[:, col].min())
        out.append((np.abs(predict(Z)[m, alt] - p[m, alt]) < 1e-12).mean())
    return float(np.mean(out))


def data(ds):
    S = load_splits(ds)
    return S, [get_Xy(s, DATASET_FEATURES[ds]) for s in S]


def replicate(a):
    ds, variant, seed, fe = a
    S, ((X, y), (Xv, yv), (Xt, yt)) = data(ds)
    i = np.random.RandomState(seed).choice(len(y), len(y))
    t = time.time()
    best = fit(ds, variant, X[i], y[i], Xv, yv, fe=fe).best_iteration
    m = fit(ds, variant, X[i], y[i], rounds=best, fe=fe)
    f = predictor(ds, m)
    p, pv = f(Xt), f(Xv)
    cfg = CONFIGS[ds]
    ids = S[2][cfg.subject_col].values if cfg.is_panel else None
    r = {"variant": variant, "dataset": ds, "seed": seed, "rounds": best, "fe_params": fe,
         "test_accuracy": float((p.argmax(1) == yt).mean()), "test_nll": nll(p, yt), "val_nll": nll(pv, yv),
         "audit": audit(f, ds, Xt, subject_ids=ids),
         "monotone_10pct": float(np.mean([compute_monotonicity(f, Xt, c, k, 0.10)["monotonicity_rate"] for c, k in cfg.cost_alt_pairs])),
         "flat_1pct": flat_share(f, ds, Xt, 0.01), "flat_10pct": flat_share(f, ds, Xt, 0.10), "seconds": round(time.time() - t)}
    stem = f"{variant}_{ds}_seed{seed}"
    (OUT / f"{stem}.json").write_text(json.dumps(r, indent=2, default=lambda x: float(x) if hasattr(x, "item") else x))
    for k, q, l in (("val", pv, yv), ("test", p, yt)):
        np.savez(ROOT / "results" / "predictions" / f"{stem}_{k}.npz", probs=q.astype(np.float32), labels=l.astype(np.int64))
    return seed, r["test_accuracy"], r["test_nll"], best, r["seconds"]


def trial(a):
    ds, k = a
    _, ((X, y), (Xv, yv), _) = data(ds)
    g = np.random.default_rng(1000 + k)
    u = lambda lo, hi: float(np.exp(g.uniform(lo, hi)))  # noqa: E731
    fe = {"num_leaves": int(g.integers(2, 101)), "min_gain_to_split": u(-9.21, 1.61), "min_sum_hessian_in_leaf": u(0, 4.6),
          "min_data_in_leaf": int(g.integers(1, 201)), "bagging_fraction": float(g.uniform(0.5, 1)),
          "bagging_freq": int(g.choice([0, 1, 5, 10])), "feature_fraction": float(g.uniform(0.5, 1)),
          "lambda_l1": u(-9.21, 2.30), "lambda_l2": u(-9.21, 2.30), "max_bin": int(g.integers(100, 501))}
    t = time.time()
    m = fit(ds, "rumboost_fe", X, y, Xv, yv, fe=fe)
    return float(m.best_score), int(m.best_iteration), fe, round(time.time() - t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["rumboost", "rumboost_fe"])
    p.add_argument("--dataset", required=True, choices=list(CONFIGS))
    p.add_argument("--seeds", default="0-9")
    p.add_argument("--tune", type=int, default=30)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in (a.seeds.split("-") * 2)[:2])
    with ProcessPoolExecutor(a.jobs) as ex:
        fe = None
        if a.variant == "rumboost_fe":
            f = OUT / f"rumboost_fe_{a.dataset}_tuning.json"
            if not f.exists():
                T = sorted(ex.map(trial, [(a.dataset, k) for k in range(a.tune)]), key=lambda r: r[0])
                f.write_text(json.dumps([{"val_nll": r[0], "rounds": r[1], "params": r[2], "seconds": r[3]} for r in T], indent=2))
                print(f"{a.dataset} tuning: best val NLL {T[0][0]:.4f}, worst {T[-1][0]:.4f}", flush=True)
            fe = json.loads(f.read_text())[0]["params"]
        todo = [s for s in range(lo, hi + 1) if not (OUT / f"{a.variant}_{a.dataset}_seed{s}.json").exists()]
        for r in ex.map(replicate, [(a.dataset, a.variant, s, fe) for s in todo]):
            print(f"{a.variant} {a.dataset} seed {r[0]}: accuracy {100 * r[1]:.2f}  NLL {r[2]:.4f}  rounds {r[3]}  {r[4]}s", flush=True)
