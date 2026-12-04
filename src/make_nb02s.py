"""Generates Notebook 02-S (Secondary only, dataset v4): pretrained CNN baselines. Run: python make_nb02s.py
Part A = EfficientNetB0 + MobileNetV3Small (lightweight), Part B = Xception (heavyweight)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
MODULE_SRC = (HERE / "thesis_models.py").read_text(encoding="utf-8")
assert "'''" not in MODULE_SRC


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


COMMON_SETUP = r'''
import os, sys, json, time, random, warnings, hashlib
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
T0 = time.time()
SEED = 42
random.seed(SEED); np.random.seed(SEED)
IN_KAGGLE = Path("/kaggle/input").exists()
SMOKE = os.environ.get("THESIS_SMOKE") == "1"          # tiny local code test only

def walk_find(name, roots, stop_below=False):
    """Files called `name` under roots (follows symlinks: Kaggle mounts notebook outputs as links)."""
    hits = []
    for r in roots:
        for dp, dn, fn in os.walk(r, followlinks=True):
            if name in fn:
                hits.append(Path(dp) / name)
                if stop_below:
                    dn[:] = []
            dn[:] = [d for d in dn if not d.endswith(("images", "Images"))]   # skip the 66k image folders
    return hits

SEARCH = [Path("/kaggle/input")] if IN_KAGGLE else [Path(p) for p in os.environ["THESIS_SEARCH"].split(";")]
def find_dataset_root():
    for p in walk_find("build_summary.json", SEARCH, stop_below=True):
        s = json.load(open(p))
        if s.get("dataset_version") == 4 and (s.get("run_mode") == "FULL" or SMOKE):
            return p.parent
    raise FileNotFoundError("dataset v4 (FULL) not attached: + Add Input -> Your Work -> dataset-v4")
def find_nb01_root():
    hits = [p for p in walk_find("split_manifest.csv", SEARCH) if p.parent.name == "04_split"]
    assert hits, "NB01-S output not attached: + Add Input -> Your Work -> thesis-v4-nb01s"
    return hits[0].parent.parent

DATA_ROOT, NB01_ROOT = find_dataset_root(), find_nb01_root()
print("Environment:", "KAGGLE" if IN_KAGGLE else "LOCAL", "| SMOKE TEST" if SMOKE else "")
print("DATA_ROOT  :", DATA_ROOT)
print("NB01_ROOT  :", NB01_ROOT)

import tensorflow as tf, keras
gpus = tf.config.list_physical_devices("GPU")
if IN_KAGGLE and not gpus:
    raise SystemExit("No GPU found: Settings -> Accelerator -> GPU T4 x2, then run again.")
strategy = tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
if gpus:
    keras.mixed_precision.set_global_policy("mixed_float16")
REPLICAS = strategy.num_replicas_in_sync
BATCH = 32 * max(1, REPLICAS)
print(f"TF {tf.__version__} | Keras {keras.__version__} | GPUs: {len(gpus)} | replicas: {REPLICAS} | batch {BATCH}")
'''

MODULE_CELL = "MODULE_SRC = r'''" + MODULE_SRC + "'''\n" + r'''
(OUT / "thesis_models.py").write_text(MODULE_SRC, encoding="utf-8")
sys.path.insert(0, str(OUT)); sys.path.insert(0, str(NB01_ROOT / "02_preprocess"))
import importlib
import thesis_models as tm; importlib.reload(tm)
import thesis_utils as tu; importlib.reload(tu)
print("thesis_models + thesis_utils imported")
'''

DATA_CELL = r'''
# NB01-S split -> verify fingerprints -> decode every image once into RAM (~10 GB uint8 for 66k images)
split = pd.read_csv(NB01_ROOT / "04_split" / "split_manifest.csv")
split_summary = json.load(open(NB01_ROOT / "04_split" / "split_summary.json"))
fp = {s: hashlib.sha256("\n".join(sorted(split[split.split == s].rel_path)).encode()).hexdigest()[:16]
      for s in ["train", "val", "test"]}
assert fp == split_summary["fingerprints"], f"split differs from NB01-S: {fp}"
CLASSES = split_summary["classes"]; assert CLASSES == tm.CLASSES
if SMOKE:
    split = split.groupby(["split", "label"]).head(10).reset_index(drop=True)
X = tm.load_images([str(DATA_ROOT / p) for p in split.rel_path], tu.load_for_model, workers=os.cpu_count() or 4)
y = split.label_idx.values.astype("int32")
idx_train, idx_val, idx_test = (np.where(split.split == s)[0] for s in ["train", "val", "test"])
idx_pool = np.where(split.split != "test")[0]
print(f"Loaded {len(X)} images | RAM {X.nbytes / 2**30:.2f} GB | {(time.time() - T0) / 60:.1f} min")
print(pd.crosstab(split.split, split.label))
'''


def nb02s(part):
    models = {"A": '["EfficientNetB0", "MobileNetV3Small"]', "B": '["Xception"]'}[part]
    cells = [("markdown", f"""
# Notebook 02-S (part {part}) — Pretrained CNN models: tuning, training, K-fold, evaluation
**Data:** Thesis Dataset v4, Secondary only · split from NB01-S (frozen test, 5 group folds).
**Part A:** EfficientNetB0 + MobileNetV3Small (lightweight) · **Part B:** Xception (heavyweight).
Both parts are the same notebook; only `PART` differs.

| Stage | Protocol (same for every model) |
|---|---|
| Input | 224×224 RGB; training-only augmentation (flip, rotation, shift, zoom, brightness, contrast in the model + JPEG / resize / blur / noise / colour on the CPU, `tm.AUG_CFG`) |
| Training | Stage 1: backbone frozen, head 2 epochs (Adam 1e-3). Stage 2: fine-tune the unfrozen part with Adam `lr_ft` |
| Tuning | grid {{lr_ft, unfrozen fraction}} on a 30 % stratified subset of train, chosen by **validation macro-F1** |
| Final | full train split, best config, early stopping on validation macro-F1 (patience 3), best epoch restored |
| Evaluation | validation (selection) and the frozen test (reported once): accuracy, macro P/R/F1, ROC-AUC, confusion matrix, **per-source recall** |
| K-fold | 5 group folds of the train/val pool, best config, fixed epochs; each fold model is also scored on the test set |
| Efficiency | parameters, weight size, throughput, single-image latency |

**Kaggle:** GPU T4 x2 · Internet On · inputs: `dataset-v4` and `thesis-v4-nb01s` outputs. A time guard stops safely
before the 12-hour limit and every finished stage is saved immediately.
"""),
        ("code", f"# CELL 1 - CONFIG + ENVIRONMENT\nPART = \"{part}\"\nMODELS = {models}\n" + COMMON_SETUP + r'''
TUNE_GRID = [dict(lr_ft=1e-4, unfreeze_frac=0.3), dict(lr_ft=1e-4, unfreeze_frac=1.0), dict(lr_ft=3e-5, unfreeze_frac=1.0)]
LR_HEAD, HEAD_EPOCHS, DROPOUT = 1e-3, 2, 0.3
TUNE_FRAC, TUNE_FT_EPOCHS = 0.3, 4
FINAL_FT_EPOCHS, PATIENCE = 12, 3
KFOLD = 5
SESSION_HOURS, RESERVE_MIN = 11.5, 25
WEIGHTS = "imagenet"
if PART == "B":    # Xception is ~3x slower: 2 tuning configs (its earlier best + the light-model default)
    TUNE_GRID = [dict(lr_ft=3e-5, unfreeze_frac=1.0), dict(lr_ft=1e-4, unfreeze_frac=0.3)]
    FINAL_FT_EPOCHS = 10
if SMOKE:
    MODELS = MODELS[-1:]; TUNE_GRID = TUNE_GRID[:2]; HEAD_EPOCHS = 1
    TUNE_FT_EPOCHS = FINAL_FT_EPOCHS = 1; KFOLD = 2; WEIGHTS = None
DEADLINE = T0 + SESSION_HOURS * 3600 - RESERVE_MIN * 60
def minutes_left(): return (DEADLINE - time.time()) / 60
OUT = Path(f"/kaggle/working/NB02S{PART}_outputs") if IN_KAGGLE else Path(os.environ["THESIS_LOCAL_OUT"])
(OUT / "models").mkdir(parents=True, exist_ok=True)
print("PART", PART, "| models:", MODELS, "| OUT:", OUT)
'''),
        ("code", "# CELL 2 - SHARED CODE\n" + MODULE_CELL),
        ("code", "# CELL 3 - DATA\n" + DATA_CELL),
        ("markdown", "## Stage 1 — Hyper-parameter tuning (validation macro-F1)"),
        ("code", r'''
# CELL 4 - TUNING
rng = np.random.default_rng(SEED)
tune_idx = np.concatenate([rng.choice(idx_train[y[idx_train] == c], max(2, int(TUNE_FRAC * (y[idx_train] == c).sum())),
                                      replace=False) for c in range(3)])
val_data = tm.ArrayData(X, y, idx_val, BATCH)
print("tuning subset:", np.bincount(y[tune_idx]), "| validation:", np.bincount(y[idx_val]))
BEST = {}
for name in MODELS:
    mdir = OUT / "models" / name; mdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, cfg in enumerate(TUNE_GRID):
        if minutes_left() < 240:
            print(f"[{name}] tuning config {k} skipped - time"); break
        tm.free_memory()
        with strategy.scope():
            model, base, _ = tm.build_pretrained(name, DROPOUT, WEIGHTS)
        print(f"\n=== {name} | tuning {k + 1}/{len(TUNE_GRID)} {cfg} | {minutes_left():.0f} min left", flush=True)
        hist, info = tm.fit_two_stage(model, base, strategy,
                                      tm.ArrayData(X, y, tune_idx, BATCH, shuffle=True, seed=SEED + k, workers=4),
                                      val_data, y[idx_val], lr_head=LR_HEAD, lr_ft=cfg["lr_ft"],
                                      unfreeze_frac=cfg["unfreeze_frac"], head_epochs=HEAD_EPOCHS,
                                      ft_epochs=TUNE_FT_EPOCHS, patience=PATIENCE, deadline=DEADLINE)
        hist.to_csv(mdir / f"tune_{k}_history.csv", index=False)
        rows.append({"config": k, **cfg, **info}); print(rows[-1], flush=True)
        del model, base
    tune_df = pd.DataFrame(rows); tune_df.to_csv(mdir / "tuning_results.csv", index=False)
    if len(tune_df):
        b = tune_df.loc[tune_df.best_val_macro_f1.idxmax()]
        BEST[name] = {"lr_ft": float(b.lr_ft), "unfreeze_frac": float(b.unfreeze_frac),
                      "tuning_val_macro_f1": float(b.best_val_macro_f1)}
    else:
        BEST[name] = {**TUNE_GRID[0], "tuning_val_macro_f1": None, "note": "default - tuning skipped (time)"}
    print(f"[{name}] selected:", BEST[name], flush=True)
json.dump(BEST, open(OUT / f"best_configs_part{PART}.json", "w"), indent=2)
'''),
        ("markdown", "## Stage 2 — Final training, validation and frozen-test evaluation"),
        ("code", r'''
# CELL 5 - FINAL MODELS
SUMMARY = []
test_meta = split.iloc[idx_test].reset_index(drop=True)
for name in MODELS:
    mdir = OUT / "models" / name
    if minutes_left() < 60:
        print(f"[{name}] final training skipped - time"); continue
    cfg = BEST[name]
    tm.free_memory()
    with strategy.scope():
        model, base, _ = tm.build_pretrained(name, DROPOUT, WEIGHTS)
    print(f"\n=== {name} | FINAL {cfg} | {minutes_left():.0f} min left", flush=True)
    hist, info = tm.fit_two_stage(model, base, strategy,
                                  tm.ArrayData(X, y, idx_train, BATCH, shuffle=True, seed=SEED, workers=4),
                                  val_data, y[idx_val], lr_head=LR_HEAD, lr_ft=cfg["lr_ft"],
                                  unfreeze_frac=cfg["unfreeze_frac"], head_epochs=HEAD_EPOCHS,
                                  ft_epochs=FINAL_FT_EPOCHS, patience=PATIENCE, deadline=DEADLINE)
    hist.to_csv(mdir / "final_history.csv", index=False)
    tm.plot_history(hist, mdir / "final_curves.png", f"{name} - training curves")
    wpath = mdir / "final.weights.h5"; model.save_weights(wpath)
    res = {"model": name, "group": tm.SPECS[name][2], **BEST[name], **info, **tm.n_params(model),
           "weights_mb": round(wpath.stat().st_size / 2**20, 2)}
    for sname, ids in [("val", idx_val), ("test", idx_test)]:
        prob = tm.predict(model, X, ids, BATCH)
        m = tm.metrics_from_probs(y[ids], prob)
        json.dump(m, open(mdir / f"{sname}_metrics.json", "w"), indent=2)
        tm.plot_cm(m["confusion_matrix"], mdir / f"{sname}_confusion_matrix.png", f"{name} - {sname}")
        tm.plot_roc(y[ids], prob, mdir / f"{sname}_roc.png", f"{name} - {sname} ROC")
        pd.DataFrame({"rel_path": split.rel_path.values[ids], "true": y[ids], "pred": prob.argmax(1),
                      **{f"p_{c}": prob[:, i] for i, c in enumerate(CLASSES)}}).to_csv(mdir / f"{sname}_predictions.csv", index=False)
        res.update({f"{sname}_{k}": m[k] for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                  "weighted_f1", "roc_auc_ovr_macro", "log_loss"]})
        res.update({f"{sname}_f1_{c}": m["per_class"][c]["f1"] for c in CLASSES})
        if sname == "test":
            gr = tm.group_report(test_meta, y[ids], prob, ("label", "source_dataset"))
            gr.to_csv(mdir / "test_per_source.csv", index=False)
            tm.group_report(test_meta, y[ids], prob, ("label", "generator_family")).to_csv(mdir / "test_per_family.csv", index=False)
            print(gr.round(3).to_string(index=False))
    res.update(tm.measure_speed(model, X[idx_val]))
    json.dump(res, open(mdir / "summary.json", "w"), indent=2)
    SUMMARY.append(res)
    print({k: res[k] for k in ["model", "best_epoch", "val_macro_f1", "test_accuracy", "test_macro_f1",
                               "total_params", "latency_ms_batch1"]}, flush=True)
    del model, base
'''),
        ("markdown", "## Stage 3 — K-fold cross-validation (5 group folds of the train/val pool)"),
        ("code", r'''
# CELL 6 - K-FOLD (fixed epochs = final best epoch; every fold model also scored on the frozen test)
KF = {}
for name in MODELS:
    mdir = OUT / "models" / name
    srow = next((r for r in SUMMARY if r["model"] == name), None)
    ft_ep = max(1, (srow["best_epoch"] or HEAD_EPOCHS + 2) - HEAD_EPOCHS) if srow else TUNE_FT_EPOCHS
    rows = []
    for k in range(KFOLD):
        if minutes_left() < 25:
            print(f"[{name}] fold {k} skipped - time"); break
        tr = idx_pool[split.cv_fold.values[idx_pool] != k]
        ho = idx_pool[split.cv_fold.values[idx_pool] == k]
        tm.free_memory()
        with strategy.scope():
            model, base, _ = tm.build_pretrained(name, DROPOUT, WEIGHTS)
        print(f"\n=== {name} | fold {k + 1}/{KFOLD} | train {len(tr)} held-out {len(ho)} | ft epochs {ft_ep} | "
              f"{minutes_left():.0f} min left", flush=True)
        hist, info = tm.fit_two_stage(model, base, strategy,
                                      tm.ArrayData(X, y, tr, BATCH, shuffle=True, seed=SEED + 100 + k, workers=4),
                                      lr_head=LR_HEAD, lr_ft=BEST[name]["lr_ft"], unfreeze_frac=BEST[name]["unfreeze_frac"],
                                      head_epochs=HEAD_EPOCHS, ft_epochs=ft_ep, early_stop=False, deadline=DEADLINE)
        m = tm.metrics_from_probs(y[ho], tm.predict(model, X, ho, BATCH))
        mt = tm.metrics_from_probs(y[idx_test], tm.predict(model, X, idx_test, BATCH))
        rows.append({"fold": k, "n_heldout": len(ho), "epochs": info["epochs_run"], "timed_out": info["timed_out"],
                     **{kk: m[kk] for kk in ["accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr_macro"]},
                     **{f"test_{kk}": mt[kk] for kk in ["accuracy", "macro_f1"]}})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(mdir / "kfold_results.csv", index=False)
        del model, base; tm.free_memory()
    kdf = pd.DataFrame(rows)
    if len(kdf):
        KF[name] = {"kfold_folds_done": int(len(kdf)),
                    "kfold_macro_f1_mean": float(kdf.macro_f1.mean()), "kfold_macro_f1_std": float(kdf.macro_f1.std(ddof=0)),
                    "kfold_accuracy_mean": float(kdf.accuracy.mean()), "kfold_accuracy_std": float(kdf.accuracy.std(ddof=0)),
                    "kfold_test_macro_f1_mean": float(kdf.test_macro_f1.mean()),
                    "kfold_test_macro_f1_std": float(kdf.test_macro_f1.std(ddof=0))}
        print(name, KF[name], flush=True)
'''),
        ("markdown", "## Summary"),
        ("code", r'''
# CELL 7 - SUMMARY
for r in SUMMARY:
    r.update(KF.get(r["model"], {}))
summ = pd.DataFrame(SUMMARY)
summ.to_csv(OUT / f"summary_part{PART}.csv", index=False)
json.dump({"part": PART, "models": MODELS, "best_configs": BEST, "results": SUMMARY,
           "protocol": {"tune_grid": TUNE_GRID, "lr_head": LR_HEAD, "head_epochs": HEAD_EPOCHS, "dropout": DROPOUT,
                        "tune_frac": TUNE_FRAC, "tune_ft_epochs": TUNE_FT_EPOCHS, "final_ft_epochs": FINAL_FT_EPOCHS,
                        "patience": PATIENCE, "kfold": KFOLD, "batch": BATCH, "replicas": REPLICAS,
                        "mixed_precision": bool(gpus), "selection_metric": "validation macro-F1",
                        "quality_augmentation": tm.AUG_CFG},
           "split_fingerprints": fp, "smoke_test": SMOKE, "runtime_min": round((time.time() - T0) / 60, 1),
           "versions": {"tensorflow": tf.__version__, "keras": keras.__version__}},
          open(OUT / f"summary_part{PART}.json", "w"), indent=2, default=str)
cols = [c for c in ["model", "total_params", "weights_mb", "latency_ms_batch1", "val_macro_f1", "test_accuracy",
                    "test_macro_f1", "test_roc_auc_ovr_macro", "kfold_macro_f1_mean", "kfold_macro_f1_std",
                    "kfold_test_macro_f1_mean"] if c in summ]
print(summ[cols].round(4).to_string(index=False) if len(summ) else "no finished model")
print(f"\nNOTEBOOK 02-S part {PART} COMPLETE in {(time.time() - T0) / 60:.1f} min")
'''),
    ]
    return nb(cells)


if __name__ == "__main__":
    for name, book in [("thesis-notebook-v4-02s-a-effnet-mobilenet.ipynb", nb02s("A")),
                       ("thesis-notebook-v4-02s-b-xception.ipynb", nb02s("B"))]:
        (HERE / name).write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
        print("written", name)
