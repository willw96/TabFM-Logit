"""
Predicted probabilities q from foundation models released after the paper's two
runs (mitra_runner.py, tabpfn_runner.py), with the paper's protocol. TabFM-Logit
only needs these probabilities, so adding a model means adding one function here.

Models
    mitra1icl   Mitra, in context only (the paper's runs use AutoGluon's default
                fine-tuning)                           autogluon.tabular[mitra]==1.5.0
    mitra2icl   Mitra v2, in context only              autogluon.tabular[mitra]==1.5.0
    tabpfn35    TabPFN-3.5, public weights after accepting their license
                                                       tabpfn==10.4.0
    tabpfn4     TabPFN-4, hosted by Prior Labs         tabpfn-client==0.11.6
                SENDS features and training labels to their servers and needs an
                account. Log in once with
                python -c "import tabpfn_client; tabpfn_client.interactive_login()"

To add a model, write a function that returns fit(X, y) -> predict(Q), where
predict gives an (N, K) array of probabilities, and register it in MODELS.

Protocol: seven fits per dataset. Training rows are predicted out of fold (context:
the other four folds plus validation). Test and validation rows are predicted by one
fit on train plus validation. One more fit on the training rows alone scores the
validation rows out of context, as a check. Files:
    results/predictions/{model}_{tag}_{dataset}_{train,val,test}.npz, _info.json
with tag gxfit5 where folds are grouped by person and xfit5 otherwise.

Folds on IoT-Wearables: the paper's folds can split one subject's rows, which is
harmless for its models. Stronger models recognize returning subjects (TabPFN-4: 77%
out of fold against 68% on test), so use --group-folds there for new models.

--resume keeps every finished step in results/predictions/parts/ and continues from
the last one. TABPFN_WEIGHTS=/path uses local weights, TABPFN_DEVICE=cpu|mps|cuda sets
the device, GPU_SHARE=0.25 leaves most of a Mac's GPU to other programs, and
TABPFN_KV_CACHE=1 lowers memory use on LPMC. Mitra gives wrong results now and then
on a Mac's GPU, so it runs on the CPU there. TabPFN-3.5 is fine on it: repeating one
call on LPMC changed 4 of 12,163 rows and no predicted choice.

The Mitra v2 row in the README comes from runs without fixed seeds, so a rerun differs
slightly.

Usage:
    python -m tabfm_logit.fm.new_model --model tabpfn35 --dataset swissmetro_resp --audit --resume
    python -m tabfm_logit.fm.new_model --model tabpfn35 --dataset iot_wearables --group-folds --audit
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tabfm_logit.data import load_splits, get_Xy, DATASET_FEATURES, GROUP_COL, LOADERS  # noqa: E402

SEED = 42
PRED_DIR = ROOT / "results" / "predictions"


def mitra_icl(repo, support=8192):
    """Mitra's classifier with zero gradient steps and every row available as
    context. AutoGluon caps the rows seen per forward pass at 8,192, drawn at
    random for each block of 1,024 queries."""
    def fit(X, y):
        import random
        import torch
        from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier
        # Mitra draws its feature order and input transforms from these generators
        # and does not seed them itself.
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        class Classifier(MitraClassifier):
            def _create_config(self, *a, **k):
                cfg, net = super()._create_config(*a, **k)
                cfg.hyperparams["max_samples_support"] = support
                return cfg, net

        clf = Classifier(hf_model=repo, fine_tune=False, n_estimators=1,
                         device="cuda" if torch.cuda.is_available() else "cpu", verbose=False)
        # The validation arguments are only scored, never used, when fine_tune=False.
        clf.fit(X, y, X_val=X[:64], y_val=y[:64])

        def predict(Q):
            # The same random context rows for every call keep that noise out of the audit.
            for t in clf.trainers:
                t.rng = np.random.RandomState(SEED)
            return clf.predict_proba(Q)
        return predict
    return fit


def tabpfn_local(version):
    def fit(X, y):
        import torch
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        device = os.environ.get("TABPFN_DEVICE") or (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        extra = {}
        if os.environ.get("TABPFN_WEIGHTS"):
            extra["model_path"] = os.environ["TABPFN_WEIGHTS"]
        if os.environ.get("TABPFN_KV_CACHE"):
            extra["fit_mode"] = "fit_with_cache"
        clf = TabPFNClassifier.create_default_for_version(
            ModelVersion(version), device=device, random_state=SEED, n_estimators=4,
            ignore_pretraining_limits=True, **extra)
        clf.fit(X, y)
        return clf.predict_proba
    return fit


def tabpfn_hosted(version):
    """Runs on Prior Labs' servers. The context is uploaded once per fit and
    cached there, so later predictions are charged at the lower cached rate."""
    def fit(X, y):
        from tabpfn_client import TabPFNClassifier
        from tabpfn_client.constants import ModelVersion
        clf = TabPFNClassifier.create_default_for_version(
            ModelVersion(version), random_state=SEED, n_estimators=4, fit_mode="fit_with_cache")
        clf.fit(X, y)
        return clf.predict_proba
    return fit


MODELS = {
    "mitra1icl": mitra_icl("autogluon/mitra-classifier"),
    "mitra2icl": mitra_icl("autogluon/mitra-classifier-2"),
    "tabpfn35": tabpfn_local("v3.5"),
    "tabpfn4": tabpfn_hosted("v4"),
}


def _free_memory():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run(model, dataset, out=PRED_DIR, group_folds=False, audit_raw=False, resume=False, overwrite=False, max_rows=None):
    feats = DATASET_FEATURES[dataset]
    group_col = GROUP_COL.get(dataset) or ("subject" if group_folds and dataset == "iot_wearables" else None)
    if group_folds and not group_col:
        raise SystemExit(f"--group-folds: {dataset} is a row-level split")
    splits = load_splits(dataset)
    if max_rows:
        splits = [s.sample(min(len(s), max_rows), random_state=0).reset_index(drop=True) for s in splits]
    tr, _, te = splits
    (X_tr, y_tr), (X_vl, y_vl), (X_te, y_te) = (get_Xy(s, feats) for s in splits)
    X_ctx, y_ctx = np.vstack([X_tr, X_vl]), np.concatenate([y_tr, y_vl])
    tag, K, fit = "gxfit5" if group_col else "xfit5", int(y_tr.max()) + 1, MODELS[model]
    path = {s: out / f"{model}_{tag}_{dataset}_{s}.npz" for s in ("train", "val", "test")}
    info_path = out / f"{model}_{tag}_{dataset}_info.json"
    if info_path.exists() and all(p.exists() for p in path.values()) and not overwrite:
        print(f"{model} on {dataset}: already there (--overwrite to replace)")
        return
    out.mkdir(parents=True, exist_ok=True)
    info = {"model": model, "dataset": dataset, "folds": f"grouped by {group_col}" if group_col else "stratified by choice"}
    final, t0 = [], time.time()

    def step(key, compute):
        part = out / "parts" / f"{model}_{dataset}_{key}.npy"
        if resume and part.exists():
            return np.load(part)
        q = np.asarray(compute())
        assert q.shape[1] == K and np.isfinite(q).all(), (key, q.shape)
        if resume:
            part.parent.mkdir(exist_ok=True)
            np.save(part.with_suffix(".tmp.npy"), q)
            part.with_suffix(".tmp.npy").rename(part)
        return q

    def full(Q):
        if not final:
            final.append(fit(X_ctx, y_ctx))
        return final[0](Q)

    def report(label, q, y):
        p = np.asarray(q, dtype=float)
        p = p / p.sum(1, keepdims=True)
        info[label] = {"accuracy": float((p.argmax(1) == y).mean()),
                       "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())}
        print(f"  {label:24s} accuracy {100 * info[label]['accuracy']:.2f}  NLL {info[label]['nll']:.4f}", flush=True)

    def save(split, q, y):
        np.savez(path[split], probs=np.asarray(q, dtype=np.float32), labels=y.astype(np.int64))

    print(f"{model} on {dataset}: train {len(y_tr)}  val {len(y_vl)}  test {len(y_te)}", flush=True)
    report("val out of context", step("val_out", lambda: fit(X_tr, y_tr)(X_vl)), y_vl)
    _free_memory()
    q_te, q_vl = step("test", lambda: full(X_te)), step("val_in", lambda: full(X_vl))
    save("test", q_te, y_te)
    save("val", q_vl, y_vl)
    report("val in context", q_vl, y_vl)
    report("test", q_te, y_te)

    if audit_raw:
        from tabfm_logit.audit import audit, CONFIGS
        cfg = CONFIGS[dataset]
        key = lambda Q: hashlib.sha1(Q.tobytes()).hexdigest()[:16]  # noqa: E731
        seen = {key(X_te): q_te}

        def cached(Q):
            if key(Q) not in seen:
                seen[key(Q)] = step(f"audit_{key(Q)}", lambda: full(Q))
            return seen[key(Q)]
        info["audit"] = audit(cached, dataset, X_te, subject_ids=te[cfg.subject_col].values if cfg.is_panel else None)
        print(f"  raw model monotone in cost on {100 * info['audit']['monotonicity_avg']:.1f}% of test rows", flush=True)
    final.clear()
    _free_memory()

    if group_col:
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr, groups=tr[group_col].values)
    else:
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr)
    prefix = "subjectfold" if dataset == "iot_wearables" and group_col else "fold"
    oof = np.zeros((len(y_tr), K), dtype=np.float32)
    for f, (a, b) in enumerate(folds):
        oof[b] = step(f"{prefix}{f + 1}", lambda: fit(np.vstack([X_tr[a], X_vl]), np.concatenate([y_tr[a], y_vl]))(X_tr[b]))
        _free_memory()
        print(f"  fold {f + 1}/5 done ({time.time() - t0:.0f}s)", flush=True)
    save("train", oof, y_tr)
    report("train out of fold", oof, y_tr)
    info["seconds"] = round(time.time() - t0)
    info_path.write_text(json.dumps(info, indent=2, default=lambda x: float(x) if hasattr(x, "item") else x))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--dataset", required=True, choices=list(LOADERS))
    p.add_argument("--group-folds", action="store_true", help="IoT-Wearables: group the cross-fitting folds by subject")
    p.add_argument("--audit", action="store_true", help="audit the raw model on perturbed test inputs")
    p.add_argument("--resume", action="store_true", help="keep finished steps and continue from them")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", type=Path, default=PRED_DIR)
    p.add_argument("--max-rows", type=int, default=None, help="quick test only: subsample every split (needs --out)")
    a = p.parse_args()
    if a.max_rows and a.out == PRED_DIR:
        p.error("--max-rows needs --out, so that a quick test cannot write into results/")
    job = (a.model, a.dataset, a.out, a.group_folds, a.audit, a.resume, a.overwrite, a.max_rows)
    if os.environ.get("GPU_SHARE"):
        from tabfm_logit.fm.gpu_share import GpuShare
        with GpuShare(float(os.environ["GPU_SHARE"])):
            run(*job)
    else:
        run(*job)
