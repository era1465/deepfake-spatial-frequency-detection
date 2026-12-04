"""Generates Notebook 03-S (Secondary only, dataset v4). Run: python make_nb03s.py
Part A = hybrid fusion ablation + K-fold + Grad-CAM + gate analysis + robustness + final table.
Part B = held-out-generator / shortcut protocols (proposed hybrid vs EfficientNetB0 baseline)."""
import json
from pathlib import Path
import make_nb02s as base_nb   # re-use the shared setup / module / data cells

HERE = Path(__file__).parent
nb, COMMON_SETUP, MODULE_CELL, DATA_CELL = base_nb.nb, base_nb.COMMON_SETUP, base_nb.MODULE_CELL, base_nb.DATA_CELL

CONFIG_TAIL = r'''
HYBRID_BACKBONE, HYBRID_ALPHA, HYBRID_DIM = "MobileNetV3Small", 0.75, 128
LR_HEAD, LR_FT, HEAD_EPOCHS, FT_EPOCHS, PATIENCE, DROPOUT = 1e-3, 1e-4, 2, 15, 4, 0.3
KFOLD = 5
SESSION_HOURS, RESERVE_MIN = 11.5, 30
WEIGHTS = "imagenet"
if SMOKE:
    HEAD_EPOCHS, FT_EPOCHS, KFOLD, WEIGHTS = 1, 1, 2, None
DEADLINE = T0 + SESSION_HOURS * 3600 - RESERVE_MIN * 60
def minutes_left(): return (DEADLINE - time.time()) / 60
OUT = Path(f"/kaggle/working/NB03S{PART}_outputs") if IN_KAGGLE else Path(os.environ["THESIS_LOCAL_OUT"])
for d in ["pretrained_comparison", "hybrid", "gradcam", "robustness", "protocols", "final"]:
    (OUT / d).mkdir(parents=True, exist_ok=True)

sel = json.load(open(NB01_ROOT / "03_features" / "selected_features.json"))
FREQ_MODE = sel["frequency_branch_short"]
# pre-declared NB01 rule: 3-stream (spatial + frequency + SRM) only if CNN+SRM beat CNN alone by >= 0.01 macro-F1
PROPOSED = "adaptive_srm" if sel.get("use_residual_stream") else "adaptive"
print("frequency stream:", FREQ_MODE, "| SRM stream:", sel.get("use_residual_stream"), "| PROPOSED =", PROPOSED)
NB02_SUMMARIES = [p for p in walk_find("summary_partA.json", SEARCH) + walk_find("summary_partB.json", SEARCH)]
print("NB02-S summaries:", [str(p) for p in NB02_SUMMARIES])
import matplotlib; import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
def hybrid(variant, freq=None):
    return tm.build_hybrid(variant, freq or FREQ_MODE, HYBRID_BACKBONE, HYBRID_ALPHA, HYBRID_DIM, DROPOUT, WEIGHTS)
'''


def nb03s(part):
    cells = []
    if part == "A":
        cells.append(("markdown", """
# Notebook 03-S (part A) — Gated spatial-frequency fusion: ablation, K-fold, XAI, robustness, final results
**Data:** Thesis Dataset v4 (Secondary only) · split from NB01-S · baselines from NB02-S.

**Proposed model** (pre-declared by the NB01-S rule): lightweight streams fused by a learned **gate**
1. spatial: MobileNetV3Small (α = 0.75, ImageNet) on RGB,
2. frequency: fixed transform chosen in NB01-S + small separable CNN,
3. SRM noise residual (only if NB01-S recommended it): fixed SRM high-pass filters + small CNN.
`adaptive_srm`: per-feature softmax weights over the three streams; `adaptive`: sigmoid gate between two streams.

**Ablation (same training protocol):** spatial-only · frequency-only · concat · adaptive · adaptive_srm ·
proposed with FFT instead of the selected transform. Validation selects; the frozen test is evaluated once.
**XAI:** Grad-CAM on the spatial stream + **gate weights per source / generator family** (which stream the model trusts
for which kind of fake). **Robustness:** JPEG q75, 0.5× resize, Gaussian blur on the test set.
"""))
    else:
        cells.append(("markdown", """
# Notebook 03-S (part B) — Held-out-generator and shortcut protocols (novelty N1 + N2)
Each protocol removes one subset from **training and validation** (validation must not reveal the unseen generator) and
is tested on the same frozen test split. We report overall test macro-F1, **recall on the held-out subset** (never seen
in training) and recall on the seen subsets, for the proposed gated hybrid and the EfficientNetB0 baseline.

| Protocol | Removed from training | Question |
|---|---|---|
| P1 | AI: diffusion (SFHQ-T2I, SD v1.4) | Does a GAN-trained AI detector catch diffusion faces? |
| P1b | AI: GAN | …and the reverse |
| P2 | Deepfake: RTFS uniface | Does it catch an unseen face-swap method? |
| P2b | Deepfake: reenactment (Face2Face, NeuralTextures) | …an unseen manipulation type? |
| A1 | Natural: real video frames (RTFS, FF++) | Shortcut test: without matched real frames, are real video frames called *Deepfake*? |
"""))
    cells.append(("code", f"# CELL 1 - CONFIG + ENVIRONMENT\nPART = \"{part}\"\n" + COMMON_SETUP + CONFIG_TAIL))
    cells.append(("code", "# CELL 2 - SHARED CODE\n" + MODULE_CELL))
    cells.append(("code", "# CELL 3 - DATA\n" + DATA_CELL + r'''
test_meta = split.iloc[idx_test].reset_index(drop=True)
val_data = tm.ArrayData(X, y, idx_val, BATCH)
def evaluate_and_save(model, vdir, title):
    prob = tm.predict(model, X, idx_test, BATCH)
    mt = tm.metrics_from_probs(y[idx_test], prob)
    json.dump(mt, open(vdir / "test_metrics.json", "w"), indent=2)
    tm.plot_cm(mt["confusion_matrix"], vdir / "test_confusion_matrix.png", f"{title} - frozen test")
    tm.plot_roc(y[idx_test], prob, vdir / "test_roc.png", f"{title} - test ROC")
    pd.DataFrame({"rel_path": split.rel_path.values[idx_test], "true": y[idx_test], "pred": prob.argmax(1),
                  **{f"p_{c}": prob[:, i] for i, c in enumerate(CLASSES)}}).to_csv(vdir / "test_predictions.csv", index=False)
    tm.group_report(test_meta, y[idx_test], prob, ("label", "source_dataset")).to_csv(vdir / "test_per_source.csv", index=False)
    tm.group_report(test_meta, y[idx_test], prob, ("label", "generator_family")).to_csv(vdir / "test_per_family.csv", index=False)
    return prob, mt
'''))

    if part == "A":
        cells += [
            ("markdown", "## 1. Pretrained baselines (from NB02-S)"),
            ("code", r'''
# CELL 4 - AGGREGATE NB02-S RESULTS
rows = []
for p in NB02_SUMMARIES:
    rows += json.load(open(p))["results"]
PRE = pd.DataFrame(rows).drop_duplicates("model", keep="last") if rows else pd.DataFrame()
BEST_PRE = None
if len(PRE):
    PRE = PRE.sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    PRE.to_csv(OUT / "pretrained_comparison" / "pretrained_summary.csv", index=False)
    show = [c for c in ["model", "group", "total_params", "latency_ms_batch1", "val_macro_f1", "test_accuracy",
                        "test_macro_f1", "test_roc_auc_ovr_macro", "kfold_macro_f1_mean", "kfold_macro_f1_std"] if c in PRE]
    print(PRE[show].round(4).to_string(index=False))
    BEST_PRE = PRE.iloc[0].model
    print("best pretrained by validation macro-F1:", BEST_PRE)
else:
    print("WARNING: no NB02-S summary attached - hybrid part still runs")
'''),
            ("markdown", "## 2. Hybrid variants and size"),
            ("code", r'''
# CELL 5 - VARIANTS
VARIANTS = [("spatial", FREQ_MODE), ("frequency", FREQ_MODE), ("concat", FREQ_MODE), ("adaptive", FREQ_MODE),
            ("adaptive_srm", FREQ_MODE), (PROPOSED, "FFT" if FREQ_MODE != "FFT" else "DCT")]
def vname(v, f): return v if f == FREQ_MODE else f"{v}_{f}"
sizes = {}
for v, f in VARIANTS:
    tm.free_memory()
    with strategy.scope():
        m, _, _, _ = hybrid(v, f)
    sizes[vname(v, f)] = int(m.count_params())
print("parameters:", sizes)
json.dump({"variant_params": sizes, "freq_mode": FREQ_MODE, "proposed": PROPOSED, "backbone": HYBRID_BACKBONE,
           "alpha": HYBRID_ALPHA}, open(OUT / "hybrid" / "hybrid_sizes.json", "w"), indent=2)
'''),
            ("markdown", "## 3. Ablation training (validation-based) and frozen-test evaluation"),
            ("code", r'''
# CELL 6 - TRAIN + TEST ALL VARIANTS (proposed first, so it always finishes)
HYB = {}
order = sorted(VARIANTS, key=lambda vf: vname(*vf) != PROPOSED)
for v, f in order:
    name = vname(v, f)
    vdir = OUT / "hybrid" / name; vdir.mkdir(parents=True, exist_ok=True)
    if minutes_left() < 200:            # keep time for K-fold + XAI
        print(f"[{name}] skipped - time"); continue
    tm.free_memory()
    with strategy.scope():
        model, base, _, _ = hybrid(v, f)
    print(f"\n=== hybrid {name} | params {model.count_params():,} | {minutes_left():.0f} min left", flush=True)
    hist, info = tm.fit_two_stage(model, base, strategy,
                                  tm.ArrayData(X, y, idx_train, BATCH, shuffle=True, seed=SEED, workers=4),
                                  val_data, y[idx_val], lr_head=LR_HEAD, lr_ft=LR_FT, unfreeze_frac=1.0,
                                  head_epochs=HEAD_EPOCHS, ft_epochs=FT_EPOCHS, patience=PATIENCE, deadline=DEADLINE)
    hist.to_csv(vdir / "history.csv", index=False)
    tm.plot_history(hist, vdir / "curves.png", f"Hybrid ({name}) - training curves")
    wpath = vdir / "final.weights.h5"; model.save_weights(wpath)
    mv = tm.metrics_from_probs(y[idx_val], tm.predict(model, X, idx_val, BATCH))
    _, mt = evaluate_and_save(model, vdir, f"Hybrid ({name})")
    HYB[name] = {"variant": name, "streams": v, "freq": f, **info, "total_params": int(model.count_params()),
                 "weights_mb": round(wpath.stat().st_size / 2**20, 2), **tm.measure_speed(model, X[idx_val]),
                 **{f"val_{k}": mv[k] for k in ["accuracy", "macro_f1", "roc_auc_ovr_macro"]},
                 **{f"test_{k}": mt[k] for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                "weighted_f1", "roc_auc_ovr_macro", "log_loss"]},
                 **{f"test_f1_{c}": mt["per_class"][c]["f1"] for c in CLASSES}}
    print({k: HYB[name][k] for k in ["variant", "best_epoch", "val_macro_f1", "test_macro_f1", "total_params"]}, flush=True)
    pd.DataFrame(HYB.values()).to_csv(OUT / "hybrid" / "ablation.csv", index=False)
    del model, base
abl = pd.DataFrame(HYB.values())
print(abl[["variant", "total_params", "best_epoch", "val_macro_f1", "test_accuracy", "test_macro_f1"]].round(4).to_string(index=False))
'''),
            ("markdown", "## 4. K-fold cross-validation of the proposed hybrid"),
            ("code", r'''
# CELL 7 - K-FOLD (fixed epochs = best epoch of the proposed model; each fold model also scored on the test)
rows = []
if PROPOSED in HYB:
    ft_ep = max(1, (HYB[PROPOSED]["best_epoch"] or HEAD_EPOCHS + 2) - HEAD_EPOCHS)
    for k in range(KFOLD):
        if minutes_left() < 75:
            print(f"fold {k} skipped - time"); break
        tr = idx_pool[split.cv_fold.values[idx_pool] != k]
        ho = idx_pool[split.cv_fold.values[idx_pool] == k]
        tm.free_memory()
        with strategy.scope():
            model, base, _, _ = hybrid(PROPOSED)
        print(f"\n=== {PROPOSED} | fold {k + 1}/{KFOLD} | {minutes_left():.0f} min left", flush=True)
        hist, info = tm.fit_two_stage(model, base, strategy,
                                      tm.ArrayData(X, y, tr, BATCH, shuffle=True, seed=SEED + 100 + k, workers=4),
                                      lr_head=LR_HEAD, lr_ft=LR_FT, unfreeze_frac=1.0, head_epochs=HEAD_EPOCHS,
                                      ft_epochs=ft_ep, early_stop=False, deadline=DEADLINE)
        m = tm.metrics_from_probs(y[ho], tm.predict(model, X, ho, BATCH))
        mt = tm.metrics_from_probs(y[idx_test], tm.predict(model, X, idx_test, BATCH))
        rows.append({"fold": k, "n_heldout": len(ho), "epochs": info["epochs_run"],
                     **{kk: m[kk] for kk in ["accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr_macro"]},
                     **{f"test_{kk}": mt[kk] for kk in ["accuracy", "macro_f1"]}})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "hybrid" / "kfold_proposed.csv", index=False)
        del model, base; tm.free_memory()
kdf = pd.DataFrame(rows)
if len(kdf):
    HYB[PROPOSED].update({"kfold_folds_done": int(len(kdf)), "kfold_macro_f1_mean": float(kdf.macro_f1.mean()),
                          "kfold_macro_f1_std": float(kdf.macro_f1.std(ddof=0)), "kfold_accuracy_mean": float(kdf.accuracy.mean()),
                          "kfold_test_macro_f1_mean": float(kdf.test_macro_f1.mean()),
                          "kfold_test_macro_f1_std": float(kdf.test_macro_f1.std(ddof=0))})
    print("K-fold:", {k: v for k, v in HYB[PROPOSED].items() if k.startswith("kfold")})
'''),
            ("markdown", """## 5. Explainability — Grad-CAM and gate analysis per source
Grad-CAM shows *where* the spatial stream looked (it does not prove the model's reasoning). The learned gate shows
*which stream* the proposed model relied on; averaging it per generator family / source tests whether the model uses
frequency/noise evidence more for some kinds of fakes than for others."""),
            ("code", r'''
# CELL 8 - GRAD-CAM + GATE WEIGHTS
import cv2
def overlay(img, cam):
    hm = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1]
    return np.uint8(0.55 * img + 0.45 * hm)
tm.free_memory()
with strategy.scope():
    hyb, _, hyb_cam, hyb_gate = hybrid(PROPOSED)
hyb.load_weights(OUT / "hybrid" / PROPOSED / "final.weights.h5")
pre_model = pre_cam = None
if BEST_PRE:
    hits = [p for p in walk_find("final.weights.h5", SEARCH) if p.parent.name == BEST_PRE]
    if hits:
        with strategy.scope():
            pre_model, _, pre_cam = tm.build_pretrained(BEST_PRE, DROPOUT, WEIGHTS)
        pre_model.load_weights(hits[0])

hp = tm.predict(hyb, X, idx_test, BATCH)
pred = hp.argmax(1)
fam = (test_meta.label + " / " + test_meta.generator_family).values
picks = []
for f in sorted(set(fam)):
    ids = np.where(fam == f)[0]
    ok, bad = ids[pred[ids] == y[idx_test][ids]], ids[pred[ids] != y[idx_test][ids]]
    picks += [(f, i) for i in list(ok[:2]) + list(bad[:1])]
ncol = 3 if pre_cam is not None else 2
fig, axes = plt.subplots(len(picks), ncol, figsize=(3.0 * ncol, 2.8 * len(picks)))
axes = np.atleast_2d(axes)
for r, (f, j) in enumerate(picks):
    img = X[idx_test[j]]
    axes[r, 0].imshow(img); axes[r, 0].set_title(f"{f}\ntrue {CLASSES[y[idx_test][j]]}", fontsize=7)
    cam, c, p = tm.gradcam(hyb_cam, img)
    axes[r, 1].imshow(overlay(img, cam)); axes[r, 1].set_title(f"Hybrid: {CLASSES[c]} ({p[c]:.2f})", fontsize=7)
    if pre_cam is not None:
        cam2, c2, p2 = tm.gradcam(pre_cam, img)
        axes[r, 2].imshow(overlay(img, cam2)); axes[r, 2].set_title(f"{BEST_PRE}: {CLASSES[c2]} ({p2[c2]:.2f})", fontsize=7)
    for a in axes[r]: a.axis("off")
plt.suptitle("Grad-CAM on frozen-test images (2 correct + 1 wrong per class / generator family)", fontsize=9)
plt.tight_layout(rect=[0, 0, 1, 0.99]); plt.savefig(OUT / "gradcam" / "fig_gradcam_by_family.png", dpi=150); plt.show()

g = hyb_gate.predict(tm.ArrayData(X, y, idx_test, BATCH), verbose=0)
W = g.mean(1) if g.ndim == 3 else np.stack([g.mean(1), 1 - g.mean(1)], -1)
streams = ["spatial", "frequency", "srm_residual"][:W.shape[1]]
gd = test_meta[["label", "source_dataset", "generator_family"]].copy()
for j, s_ in enumerate(streams):
    gd[f"w_{s_}"] = W[:, j]
gd["correct"] = pred == y[idx_test]
by_fam = gd.groupby(["label", "generator_family"]).agg(n=("correct", "size"), recall=("correct", "mean"),
                                                       **{f"w_{s_}": (f"w_{s_}", "mean") for s_ in streams})
by_src = gd.groupby(["label", "source_dataset"]).agg(n=("correct", "size"), recall=("correct", "mean"),
                                                     **{f"w_{s_}": (f"w_{s_}", "mean") for s_ in streams})
by_fam.to_csv(OUT / "gradcam" / "gate_by_family.csv"); by_src.to_csv(OUT / "gradcam" / "gate_by_source.csv")
print(by_fam.round(3).to_string()); print(by_src.round(3).to_string())
ax = by_fam[[f"w_{s_}" for s_ in streams]].plot(kind="barh", stacked=True, figsize=(7, 0.35 * len(by_fam) + 1.2))
ax.set_xlabel("mean gate weight (test)"); ax.set_title(f"Which stream does {PROPOSED} trust? (per generator family)")
ax.legend(fontsize=7, loc="lower right"); plt.tight_layout()
plt.savefig(OUT / "gradcam" / "fig_gate_by_family.png", dpi=200); plt.show()
'''),
            ("markdown", "## 6. Robustness to common post-processing (frozen test)"),
            ("code", r'''
# CELL 9 - JPEG q75, 0.5x down/up-scaling, Gaussian blur
def perturb(arr, kind):
    if kind == "jpeg75":
        ok, enc = cv2.imencode(".jpg", arr[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 75])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    if kind == "resize50":
        return cv2.resize(cv2.resize(arr, (112, 112), interpolation=cv2.INTER_AREA), (224, 224), interpolation=cv2.INTER_CUBIC)
    if kind == "blur1":
        return cv2.GaussianBlur(arr, (0, 0), 1.0)
    return arr
rob = []
models_to_test = {f"Hybrid ({PROPOSED})": hyb}
if pre_model is not None:
    models_to_test[BEST_PRE] = pre_model
Xr = np.empty((len(idx_test), 224, 224, 3), np.uint8)
for kind in ["clean", "jpeg75", "resize50", "blur1"]:
    for j, i in enumerate(idx_test):
        Xr[j] = perturb(X[i], kind)
    for mname, m in models_to_test.items():
        prob = m.predict(tm.ArrayData(Xr, y[idx_test], np.arange(len(Xr)), BATCH), verbose=0)
        mm = tm.metrics_from_probs(y[idx_test], prob)
        rob.append({"model": mname, "condition": kind, "macro_f1": mm["macro_f1"], "accuracy": mm["accuracy"]})
rob_df = pd.DataFrame(rob); rob_df.to_csv(OUT / "robustness" / "robustness_test.csv", index=False)
print(rob_df.pivot(index="model", columns="condition", values="macro_f1").round(4))
rob_df.pivot(index="condition", columns="model", values="macro_f1").loc[["clean", "jpeg75", "resize50", "blur1"]].plot(
    kind="bar", figsize=(6.5, 3.6), rot=0, ylabel="test macro-F1", title="Robustness to post-processing")
plt.tight_layout(); plt.savefig(OUT / "robustness" / "fig_robustness.png", dpi=200); plt.show()
del Xr
'''),
            ("markdown", "## 7. Final comparison table"),
            ("code", r'''
# CELL 10 - FINAL TABLE
final_rows = [{"model": r["model"], "type": "pretrained (" + str(r.get("group", "")) + ")", **r}
              for r in (PRE.to_dict("records") if len(PRE) else [])]
final_rows += [{"model": f"Hybrid-{v}" + (" (proposed)" if v == PROPOSED else ""), "type": "hybrid ablation", **r}
               for v, r in HYB.items()]
FINAL = pd.DataFrame(final_rows)
cols = [c for c in ["model", "type", "total_params", "weights_mb", "latency_ms_batch1", "val_macro_f1", "test_accuracy",
                    "test_macro_precision", "test_macro_recall", "test_macro_f1", "test_roc_auc_ovr_macro",
                    "test_f1_AI_Generated", "test_f1_Deepfake", "test_f1_Natural", "kfold_macro_f1_mean",
                    "kfold_macro_f1_std", "kfold_test_macro_f1_mean"] if c in FINAL]
FINAL[cols].to_csv(OUT / "final" / "final_results_table.csv", index=False)
print(FINAL[cols].round(4).to_string(index=False))
json.dump({"freq_mode": FREQ_MODE, "proposed": PROPOSED, "best_pretrained_by_val": BEST_PRE, "hybrid_sizes": sizes,
           "hybrid_results": HYB, "robustness": rob, "split_fingerprints": fp,
           "protocol": {"lr_head": LR_HEAD, "lr_ft": LR_FT, "head_epochs": HEAD_EPOCHS, "ft_epochs": FT_EPOCHS,
                        "patience": PATIENCE, "kfold": KFOLD, "backbone": HYBRID_BACKBONE, "alpha": HYBRID_ALPHA,
                        "dim": HYBRID_DIM, "selection_metric": "validation macro-F1"},
           "smoke_test": SMOKE, "runtime_min": round((time.time() - T0) / 60, 1)},
          open(OUT / "final" / "final_summary.json", "w"), indent=2, default=str)
print(f"\nNOTEBOOK 03-S part A COMPLETE in {(time.time() - T0) / 60:.1f} min")
'''),
        ]
    else:
        cells += [
            ("markdown", "## Protocol runs"),
            ("code", r'''
# CELL 4 - PROTOCOLS: proposed hybrid + EfficientNetB0, each trained without the held-out subset
PROTOCOLS = [c[len("train_"):] for c in split.columns if c.startswith("train_") and c != "train_P0_all"]
EFF_CFG = dict(lr_ft=1e-4, unfreeze_frac=0.3)
for p in walk_find("best_configs_partA.json", SEARCH):
    EFF_CFG = {k: v for k, v in json.load(open(p)).get("EfficientNetB0", EFF_CFG).items() if k in ("lr_ft", "unfreeze_frac")}
print("protocols:", PROTOCOLS, "| EfficientNetB0 config:", EFF_CFG)
MODELS_P = [("hybrid_" + PROPOSED, None), ("EfficientNetB0", EFF_CFG)]
RES = []
for prot in PROTOCOLS:
    held = split[f"heldout_{prot}"].values.astype(bool)
    tr = np.where((split.split == "train").values & ~held)[0]
    va = np.where((split.split == "val").values & ~held)[0]          # validation without the unseen subset
    te_held = held[idx_test]
    for mname, cfg in MODELS_P:
        pdir = OUT / "protocols" / prot / mname; pdir.mkdir(parents=True, exist_ok=True)
        if minutes_left() < 45:
            print(f"[{prot} / {mname}] skipped - time"); continue
        tm.free_memory()
        with strategy.scope():
            if cfg is None:
                model, base, _, _ = hybrid(PROPOSED); lr_ft, uf = LR_FT, 1.0
            else:
                model, base, _ = tm.build_pretrained(mname, DROPOUT, WEIGHTS); lr_ft, uf = cfg["lr_ft"], cfg["unfreeze_frac"]
        print(f"\n=== {prot} | {mname} | train {len(tr)} val {len(va)} | {minutes_left():.0f} min left", flush=True)
        hist, info = tm.fit_two_stage(model, base, strategy,
                                      tm.ArrayData(X, y, tr, BATCH, shuffle=True, seed=SEED, workers=4),
                                      tm.ArrayData(X, y, va, BATCH), y[va], lr_head=LR_HEAD, lr_ft=lr_ft,
                                      unfreeze_frac=uf, head_epochs=HEAD_EPOCHS, ft_epochs=FT_EPOCHS,
                                      patience=PATIENCE, deadline=DEADLINE)
        hist.to_csv(pdir / "history.csv", index=False)
        prob, mt = evaluate_and_save(model, pdir, f"{prot} - {mname}")
        pred = prob.argmax(1); yt = y[idx_test]
        r = {"protocol": prot, "model": mname, **info, "test_macro_f1": mt["macro_f1"], "test_accuracy": mt["accuracy"],
             "heldout_n": int(te_held.sum()),
             "heldout_recall": float((pred[te_held] == yt[te_held]).mean()) if te_held.any() else None,
             "seen_same_class_recall": None}
        if te_held.any():
            cls = yt[te_held][0]
            seen = (~te_held) & (yt == cls)
            r["seen_same_class_recall"] = float((pred[seen] == yt[seen]).mean())
            r["heldout_pred_share"] = {CLASSES[i]: float((pred[te_held] == i).mean()) for i in range(3)}
        RES.append(r); print(r, flush=True)
        pd.DataFrame(RES).to_csv(OUT / "protocols" / "protocol_results.csv", index=False)
        del model, base
res = pd.DataFrame(RES)
print(res.drop(columns=[c for c in ["heldout_pred_share"] if c in res]).round(4).to_string(index=False))
'''),
            ("code", r'''
# CELL 5 - FIGURE + SUMMARY
if len(res):
    piv = res.pivot(index="protocol", columns="model", values="heldout_recall")
    piv2 = res.pivot(index="protocol", columns="model", values="seen_same_class_recall")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    piv.plot(kind="barh", ax=ax[0], title="Recall on the HELD-OUT (unseen) subset"); ax[0].set_xlim(0, 1)
    piv2.plot(kind="barh", ax=ax[1], title="Recall on SEEN subsets of the same class"); ax[1].set_xlim(0, 1)
    plt.tight_layout(); plt.savefig(OUT / "protocols" / "fig_protocols.png", dpi=200); plt.show()
json.dump({"proposed": PROPOSED, "freq_mode": FREQ_MODE, "results": RES, "split_fingerprints": fp, "smoke_test": SMOKE,
           "runtime_min": round((time.time() - T0) / 60, 1)}, open(OUT / "protocols" / "protocol_summary.json", "w"),
          indent=2, default=str)
print(f"\nNOTEBOOK 03-S part B COMPLETE in {(time.time() - T0) / 60:.1f} min")
'''),
        ]
    return nb(cells)


if __name__ == "__main__":
    for name, book in [("thesis-notebook-v4-03s-a-hybrid-xai-results.ipynb", nb03s("A")),
                       ("thesis-notebook-v4-03s-b-heldout-protocols.ipynb", nb03s("B"))]:
        (HERE / name).write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
        print("written", name)
