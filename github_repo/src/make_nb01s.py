"""Generates Notebook 01-S (Secondary-only, dataset v4). Run: python make_nb01s.py"""
import json
from pathlib import Path

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": s.strip("\n")})

# =====================================================================
md(r"""
# Notebook 01-S — Read files, Audit, Preprocessing, Feature-Extraction Analysis, Source-aware Split
**Thesis:** Deepfake Image Detection Using Spatial-Frequency Feature Fusion and Explainable Deep Learning
**Data:** Thesis Dataset v4 — **Secondary data only** (no Primary image is used anywhere).

Supervisor pipeline steps covered here: **1 import libraries → 2 read files → 3 preprocessing → 4 feature extraction
→ 5 train / validation / test split (+ K-fold)**. Steps 6–8 (models, results, XAI) are in NB02-S and NB03-S.

| Section | What it does | Output folder |
|---|---|---|
| 1 | Libraries, config, find dataset v4 | – |
| 2 | Read files: manifest ↔ disk check, decode every image, SHA-256, dHash, JPEG format | `01_audit/` |
| 3 | Audit figures: class × source × generator family, samples | `01_audit/` |
| 4 | Shared preprocessing + feature module `thesis_utils.py` | `02_preprocess/` |
| 5 | Leakage control: group_id + near-duplicate grouping | `04_split/` |
| 6 | Source-aware split: frozen test, 5 group folds, held-out-generator protocols | `04_split/` |
| 7 | Feature-extraction comparison (CNN, FFT, DCT, DWT, SRM, LBP, colour) | `03_features/` |
| 8 | Shortcut audit: source probe | `03_features/` |
| 9 | Feature figures (spectra per generator family) | `03_features/` |
| 10 | Run log + README | root |

**CPU only.** The test split is frozen here and is never used for any decision.
""")

# =====================================================================
md("## 1. Libraries, configuration, dataset discovery")
code(r'''
# CELL 1 - LIBRARIES + CONFIG + DATASET v4 DISCOVERY
import os, sys, json, time, platform, hashlib, random, warnings, subprocess
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED)
T0 = time.time()
IN_KAGGLE = Path("/kaggle/input").exists()
SMOKE = os.environ.get("THESIS_SMOKE") == "1"          # local code test on a tiny dataset

def find_dataset_root():
    """Folder with build_summary.json of dataset_version 4 (Secondary only)."""
    base = Path("/kaggle/input") if IN_KAGGLE else Path(os.environ["THESIS_V4_DATA"])
    hits = []
    for dp, dn, fn in os.walk(base, followlinks=True):
        if "build_summary.json" in fn:
            s = json.load(open(Path(dp) / "build_summary.json"))
            hits.append((Path(dp), s.get("dataset_version"), s.get("run_mode")))
            dn[:] = []                                   # do not descend into the image folders
    print("dataset candidates:", hits)
    v4 = [h for h in hits if h[1] == 4]
    assert v4, "Attach the output of the dataset-v4 notebook (+ Add Input -> Your Work -> dataset-v4)"
    full = [h for h in v4 if h[2] == "FULL"]
    if not SMOKE:
        assert full, "Only a TRIAL build of dataset v4 is attached - attach the FULL run"
    return (full or v4)[0][0]

DATA_ROOT = find_dataset_root()
OUT = Path("/kaggle/working/NB01S_outputs") if IN_KAGGLE else Path(os.environ["THESIS_NB01S_OUT"])
D_AUDIT, D_PRE, D_FEAT, D_SPLIT = (OUT / d for d in ["01_audit", "02_preprocess", "03_features", "04_split"])
for d in [D_AUDIT, D_PRE, D_FEAT, D_SPLIT]:
    d.mkdir(parents=True, exist_ok=True)

CLASSES = ["AI_Generated", "Deepfake", "Natural"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 224
TEST_FOLDS = 7            # 1 of 7 stratified group folds -> frozen test (~14 %)
CV_FOLDS = 5              # K-fold on the remaining train/val pool; fold 0 = default validation fold
NEARDUP_HAMMING = 4       # dHash distance -> same group (lowered automatically if groups chain)
FEAT_PER_CLASS = 300 if SMOKE else 1500
N_WORKERS = os.cpu_count() or 4

# Held-out-generator / shortcut protocols (novelty N1, N2). Each removes one subset from TRAINING only;
# every protocol is tested on the same frozen test split, and the held-out subset is reported separately.
PROTOCOLS = {
    "P0_all":                 None,
    "P1_unseen_diffusion":    ("AI_Generated", "generator_family", "diffusion"),
    "P1b_unseen_GAN":         ("AI_Generated", "generator_family", "GAN"),
    "P2_unseen_uniface":      ("Deepfake", "source_dataset", "RTFS_uniface"),
    "P2b_unseen_reenactment": ("Deepfake", "generator_family", "reenactment"),
    "A1_no_matched_real":     ("Natural", "generator_family", "real_video"),
}

for mod in ["pywt", "skimage"]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        {"pywt": "PyWavelets", "skimage": "scikit-image"}[mod]], check=False)

summary_v4 = json.load(open(DATA_ROOT / "build_summary.json"))
print("Python      :", sys.version.split()[0], "|", platform.platform())
print("Environment :", "KAGGLE" if IN_KAGGLE else "LOCAL", "| SMOKE" if SMOKE else "")
print("DATA_ROOT   :", DATA_ROOT, "| dataset_version", summary_v4["dataset_version"], "|", summary_v4.get("run_mode"))
print("OUT         :", OUT)
print("v4 counts   :", summary_v4["secondary_counts"])
''')

# =====================================================================
md("""## 2. Read files
Every file in the manifest is opened and decoded. We record SHA-256 (exact duplicates), a perceptual dHash
(near duplicates), image size and the JPEG format (quantisation table, subsampling). Identical JPEG settings across
sources mean the file format cannot act as a class shortcut.""")
code(r'''
# CELL 2 - MANIFEST <-> DISK, DECODE, HASHES, JPEG FORMAT
man = pd.read_csv(DATA_ROOT / "manifest.csv")
man = man.rename(columns={"new_path": "rel_path", "group_id": "group0"})
assert man.rel_path.is_unique
assert set(man.label) <= set(CLASSES), set(man.label)
assert not man.rel_path.str.contains("Primary").any(), "Primary data must not be used"
on_disk = {p.relative_to(DATA_ROOT).as_posix() for p in (DATA_ROOT / "Secondary dataset").rglob("*") if p.is_file()}
missing, extra = set(man.rel_path) - on_disk, on_disk - set(man.rel_path)
print(f"manifest rows {len(man)} | files on disk {len(on_disk)} | missing {len(missing)} | not in manifest {len(extra)}")
assert not missing, list(missing)[:5]

def dhash64(img):
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)

def audit_one(rel):
    r = {"rel_path": rel, "readable": False, "width": None, "height": None, "sha256": None, "dhash": None,
         "jpeg_q0": None, "jpeg_tables": None, "bytes": None, "error": ""}
    try:
        b = (DATA_ROOT / rel).read_bytes()
        r["sha256"], r["bytes"] = hashlib.sha256(b).hexdigest(), len(b)
        with Image.open(DATA_ROOT / rel) as im:
            q = getattr(im, "quantization", None) or {}
            r["jpeg_q0"], r["jpeg_tables"] = (q[0][0] if q else None), len(q)
            im = im.convert("RGB")
            r["width"], r["height"] = im.size
            r["dhash"] = f"{dhash64(im):016x}"
        r["readable"] = True
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return r

t = time.time()
with ThreadPoolExecutor(N_WORKERS * 2) as ex:
    aud = pd.DataFrame(list(ex.map(audit_one, man.rel_path, chunksize=64)))
man = man.drop(columns=[c for c in ["dhash"] if c in man]).merge(aud, on="rel_path")
print(f"decoded {len(man)} images in {time.time() - t:.0f}s | unreadable: {(~man.readable).sum()}")
if (~man.readable).any():
    print(man.loc[~man.readable, ["rel_path", "error"]].head(20).to_string(index=False))
man = man[man.readable].reset_index(drop=True)

dups = man[man.duplicated("sha256", keep=False)]
cross = dups.groupby("sha256").label.nunique()
print("exact duplicate files:", len(dups), "| cross-class duplicate groups:", int((cross > 1).sum()))
man = man.drop_duplicates("sha256").reset_index(drop=True)     # keep one copy of an exact duplicate

fmt = man.groupby("source_dataset").agg(n=("rel_path", "size"), size=("width", lambda s: f"{s.min()}-{s.max()}"),
                                         jpeg_q0=("jpeg_q0", lambda s: sorted(s.dropna().unique().tolist())),
                                         tables=("jpeg_tables", lambda s: sorted(s.dropna().unique().tolist())),
                                         kb_median=("bytes", lambda s: round(s.median() / 1024, 1)))
print("\nFile format per source (same JPEG tables everywhere = no format shortcut):")
print(fmt.to_string())
FORMAT_UNIFORM = man.jpeg_q0.nunique() == 1 and man.jpeg_tables.nunique() == 1 and man.width.nunique() == 1
print("\nJPEG format identical across all sources:", FORMAT_UNIFORM)
fmt.to_csv(D_AUDIT / "format_by_source.csv")
man.to_csv(D_AUDIT / "inventory_audit.csv", index=False)
json.dump({"images": int(len(man)), "missing_files": len(missing), "files_not_in_manifest": len(extra),
           "exact_duplicates_removed": int(len(dups) - dups.sha256.nunique()),
           "cross_class_duplicate_groups": int((cross > 1).sum()), "jpeg_format_uniform": bool(FORMAT_UNIFORM),
           "counts": {f"{l}/{s}": int(n) for (l, s), n in man.groupby(["label", "source_dataset"]).size().items()}},
          open(D_AUDIT / "audit_summary.json", "w"), indent=2)
''')

# =====================================================================
md("## 3. Audit figures")
code(r'''
# CELL 3 - DISTRIBUTION BY SOURCE AND GENERATOR FAMILY, SAMPLE GRID
import matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 9})

fam = man.groupby(["label", "generator_family"]).size().unstack(fill_value=0).reindex(CLASSES)
ax = fam.plot(kind="bar", stacked=True, figsize=(6.5, 4), colormap="tab10")
ax.set_ylabel("Images"); ax.set_xlabel(""); ax.set_title("Dataset v4 - images per class and generator family")
ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(D_AUDIT / "fig_class_by_family.png"); plt.show()

src = man.groupby(["label", "source_dataset"]).size().reset_index(name="n")
fig, ax = plt.subplots(figsize=(8, 0.26 * len(src) + 1))
colors = {"AI_Generated": "#C44E52", "Deepfake": "#DD8452", "Natural": "#4C72B0"}
ax.barh(src.label + " / " + src.source_dataset, src.n, color=src.label.map(colors))
ax.invert_yaxis(); ax.set_xlabel("Images"); ax.set_title("Dataset v4 - images per source")
for i, v in enumerate(src.n): ax.text(v, i, f" {v}", va="center", fontsize=7)
plt.tight_layout(); plt.savefig(D_AUDIT / "fig_source_counts.png"); plt.show()
fam.to_csv(D_AUDIT / "class_by_family.csv"); src.to_csv(D_AUDIT / "class_by_source.csv", index=False)

fams = man[["label", "generator_family"]].drop_duplicates().sort_values(["label", "generator_family"]).values
fig, axes = plt.subplots(len(fams), 8, figsize=(13, 1.75 * len(fams)))
for r, (lab, fm) in enumerate(fams):
    d = man[(man.label == lab) & (man.generator_family == fm)]
    d = d.sample(8, random_state=SEED, replace=len(d) < 8)
    for k, row in enumerate(d.itertuples()):
        axes[r, k].imshow(Image.open(DATA_ROOT / row.rel_path)); axes[r, k].axis("off")
        axes[r, k].set_title(row.source_dataset[:22], fontsize=6)
    axes[r, 0].text(-0.1, 0.5, f"{lab}\n{fm}", transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(D_AUDIT / "fig_samples_by_family.png", dpi=110); plt.show()
''')

# =====================================================================
md("""## 4. Preprocessing module
Dataset v4 is already face-cropped by NB00 (YuNet, same zoom for every source, 256×256 JPEG q95).
Model input = RGB uint8 resized to 224×224 (LANCZOS). Normalisation happens inside each Keras model.
All frequency / residual feature code is written once to `thesis_utils.py` and imported by NB02-S and NB03-S.""")
code(r'''
# CELL 4 - WRITE + IMPORT thesis_utils.py
UTILS_SRC = r"""
# Shared preprocessing and hand-crafted feature functions (generated by Notebook 01-S, dataset v4).
import numpy as np, cv2
from PIL import Image

IMG_SIZE = 224

def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")

def square_resize(img, size=IMG_SIZE):
    w, h = img.size
    s = min(w, h); l, t = (w - s) // 2, (h - s) // 2
    return np.asarray(img.crop((l, t, l + s, t + s)).resize((size, size), Image.LANCZOS), dtype=np.uint8)

def load_for_model(path, size=IMG_SIZE):
    # THE function every later notebook uses to turn a file into a model input (uint8 RGB)
    return square_resize(load_rgb(path), size)

def to_gray(arr):
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)

def fft_logmag(gray):
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))

def radial_profile(mag, nbins=64):
    h, w = mag.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2)
    r = (r / r.max() * (nbins - 1)).astype(int)
    return np.bincount(r.ravel(), mag.ravel(), nbins) / np.maximum(np.bincount(r.ravel(), minlength=nbins), 1)

def feat_fft(arr):
    g = to_gray(arr)
    F = np.fft.fftshift(np.fft.fft2(g))
    prof = radial_profile(np.log1p(np.abs(F)), 64)
    p = np.abs(F) ** 2
    h, w = g.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2) / np.hypot(h / 2, w / 2)
    hf = p[r > 0.5].sum() / (p.sum() + 1e-8)
    return np.concatenate([prof, [np.log(hf + 1e-12)]]).astype(np.float32)

def feat_dct(arr):
    from scipy.fft import dctn
    g = to_gray(arr) - 128.0
    n = g.shape[0] // 8
    blocks = g[:n * 8, :n * 8].reshape(n, 8, n, 8).transpose(0, 2, 1, 3)
    c = np.abs(dctn(blocks, axes=(2, 3), norm="ortho"))
    return np.concatenate([np.log1p(c.mean((0, 1))).ravel(), np.log1p(c.std((0, 1))).ravel()]).astype(np.float32)

def feat_dwt(arr, levels=3):
    import pywt
    from scipy.stats import kurtosis
    coeffs = pywt.wavedec2(to_gray(arr) / 255.0, "haar", level=levels)
    out = []
    for lvl in coeffs[1:]:
        for band in lvl:
            b = band.ravel()
            out += [np.mean(np.abs(b)), b.std(), kurtosis(b), np.log(np.mean(b ** 2) + 1e-12)]
    return np.array(out, dtype=np.float32)

SRM_FILTERS = [
    np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], np.float32) / 4,
    np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12,
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2,
]
def srm_residuals(arr):
    g = to_gray(arr)
    return [cv2.filter2D(g, -1, f) for f in SRM_FILTERS]

def feat_residual(arr, T=3):
    from scipy.stats import kurtosis
    out = []
    for r in srm_residuals(arr):
        q = np.clip(np.round(r), -T, T).astype(int) + T
        hist = np.bincount(q.ravel(), minlength=2 * T + 1) / q.size
        out += list(hist) + [r.std(), kurtosis(r.ravel())]
    return np.array(out, dtype=np.float32)

def feat_lbp(arr):
    from skimage.feature import local_binary_pattern
    g = to_gray(arr).astype(np.uint8)
    out = []
    for P, R in [(8, 1), (16, 2)]:
        l = local_binary_pattern(g, P, R, "uniform")
        out += list(np.bincount(l.astype(int).ravel(), minlength=P + 2) / l.size)
    return np.array(out, dtype=np.float32)

def feat_colour(arr):
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    out = list(arr.reshape(-1, 3).mean(0)) + list(arr.reshape(-1, 3).std(0))
    out += list(hsv.reshape(-1, 3).mean(0)) + list(hsv.reshape(-1, 3).std(0))
    for ch, rng in [(0, 180), (1, 256), (2, 256)]:
        out += list(np.histogram(hsv[..., ch], bins=8, range=(0, rng))[0] / hsv[..., ch].size)
    return np.array(out, dtype=np.float32)

FEATURES = {
    "FFT (radial log-magnitude spectrum)": feat_fft,
    "DCT (8x8 block coefficient statistics)": feat_dct,
    "DWT (Haar 3-level sub-band statistics)": feat_dwt,
    "SRM residual (noise histograms)": feat_residual,
    "LBP (uniform texture histograms)": feat_lbp,
    "Colour statistics (RGB/HSV)": feat_colour,
}
"""
(D_PRE / "thesis_utils.py").write_text(UTILS_SRC.lstrip(), encoding="utf-8")
sys.path.insert(0, str(D_PRE))
import importlib, thesis_utils as tu
importlib.reload(tu)
for c in CLASSES:
    x = tu.load_for_model(DATA_ROOT / man[man.label == c].rel_path.iloc[0])
    assert x.shape == (IMG_SIZE, IMG_SIZE, 3) and x.dtype == np.uint8
dims = {k.split(" ")[0]: len(f(x)) for k, f in tu.FEATURES.items()}
print("thesis_utils OK | feature dims:", dims)
json.dump({"dataset": "Thesis Dataset v4 (Secondary only)", "stored_images": "256x256 JPEG q95 face crops (NB00)",
           "model_input": f"RGB uint8 {IMG_SIZE}x{IMG_SIZE}, LANCZOS resize", "face_crop": summary_v4.get("face_crop"),
           "normalisation": "inside each Keras model (do NOT divide by 255 twice)",
           "augmentation": "training only, defined in NB02-S"},
          open(D_PRE / "preprocess_config.json", "w"), indent=2)
''')

# =====================================================================
md("""## 5. Leakage control (grouping)
Images that come from the same video, the same source photo or are near-identical must stay on the same side of every
split. Start from the dataset `group_id` (frames of one video — real **and** fake — share one group; FFHQ face swaps share
the group of their FFHQ target photo) and join any two images whose dHash differs by ≤ 4 bits.""")
code(r'''
# CELL 5 - UNION-FIND GROUPING
class UF:
    def __init__(s, n): s.p = list(range(n))
    def f(s, a):
        while s.p[a] != a:
            s.p[a] = s.p[s.p[a]]; a = s.p[a]
        return a
    def u(s, a, b): s.p[s.f(a)] = s.f(b)

def popcount(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)

H = np.array([int(h, 16) for h in man.dhash], dtype=np.uint64)
t = time.time()
pair_i, pair_j, pair_d = [], [], []
for i0 in range(0, len(H), 256):
    d = popcount(H[i0:i0 + 256, None] ^ H[None, :])
    ii, jj = np.where(d <= NEARDUP_HAMMING)
    keep = ii + i0 < jj
    pair_i.append(ii[keep] + i0); pair_j.append(jj[keep]); pair_d.append(d[ii[keep], jj[keep]])
pair_i, pair_j, pair_d = np.concatenate(pair_i), np.concatenate(pair_j), np.concatenate(pair_d)
print(f"near-duplicate pairs (dHash <= {NEARDUP_HAMMING}): {len(pair_i)}  ({time.time() - t:.0f}s)")

def build_groups(thr):
    uf = UF(len(man)); first = {}
    for i, g in enumerate(man.group0.astype(str)):
        if g in first: uf.u(i, first[g])
        else: first[g] = i
    sel = pair_d <= thr
    for a, b in zip(pair_i[sel], pair_j[sel]):
        uf.u(int(a), int(b))
    return np.array([uf.f(i) for i in range(len(man))])

for thr in range(NEARDUP_HAMMING, -1, -1):          # lower the threshold if different faces chain into a giant group
    roots = build_groups(thr)
    largest = pd.Series(roots).value_counts().iloc[0]
    if largest <= max(60, 0.005 * len(man)):
        break
    print(f"  threshold {thr}: largest group {largest} -> too large (chaining), lowering")
NEARDUP_USED = thr
man["group"] = ["G" + str(r) for r in roots]
gsz = man.groupby("group").size()
xlab = man.groupby("group").label.nunique()
print(f"threshold used {NEARDUP_USED} | groups {man.group.nunique()} | largest {gsz.max()} | "
      f"groups with >1 image {(gsz > 1).sum()} | groups spanning 2+ classes {(xlab > 1).sum()}")
ex = man.loc[man.group.isin(xlab[xlab > 1].index)].groupby("group").source_dataset.agg(lambda s: " + ".join(sorted(set(s))))
print("most common cross-class group types:\n", ex.value_counts().head(8).to_string())
''')

# =====================================================================
md("""## 6. Source-aware split (supervisor step 5)
* **Test (frozen, ~14 %)** — 1 of 7 *stratified group* folds. Stratified by **class × source**, so every source is in test
  in the same proportion; grouped, so no video / photo / near-duplicate is on both sides.
* **Train / validation pool (~86 %)** — split into **5 stratified group folds** (`cv_fold` 0–4) for K-fold cross-validation.
  For a single run, fold 0 is the validation set.
* **Protocols** (novelty N1/N2): each protocol removes one subset from training only; all are tested on the same frozen
  test split and the held-out subset is reported separately (e.g. *P1*: AI class trained on GAN only → recall on
  diffusion test images).""")
code(r'''
# CELL 6 - SPLIT + PROTOCOLS
from sklearn.model_selection import StratifiedGroupKFold
strat = man.label + "|" + man.source_dataset

sg = StratifiedGroupKFold(n_splits=TEST_FOLDS, shuffle=True, random_state=SEED)
_, test_idx = next(sg.split(man, strat, man.group))
man["split"] = "train"
man.loc[test_idx, "split"] = "test"

man["cv_fold"] = -1
pool = man.index[man.split == "train"]
cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
for k, (_, f_idx) in enumerate(cv.split(man.loc[pool], strat[pool], man.loc[pool, "group"])):
    man.loc[pool[f_idx], "cv_fold"] = k
man.loc[(man.split == "train") & (man.cv_fold == 0), "split"] = "val"      # default validation fold (single runs)
man["label_idx"] = man.label.map(CLASS_TO_IDX)

for name, rule in PROTOCOLS.items():
    held = np.zeros(len(man), bool) if rule is None else ((man.label == rule[0]) & (man[rule[1]] == rule[2])).values
    man[f"heldout_{name}"] = held                      # subset this protocol never trains on
    man[f"train_{name}"] = (man.split != "test") & ~held

# --- integrity checks
assert man.groupby("group").split.apply(lambda s: s.eq("test").nunique()).max() == 1, "a group crosses train/test"
assert man[man.split != "test"].groupby("group").cv_fold.nunique().max() == 1, "a group crosses CV folds"
assert (man[man.split == "test"].cv_fold == -1).all() and (man[man.split != "test"].cv_fold >= 0).all()
src_missing = sorted(set(man.source_dataset) - set(man[man.split == "test"].source_dataset))
if src_missing:
    print("WARNING: sources with no test image:", src_missing)

def fingerprint(paths): return hashlib.sha256("\n".join(sorted(paths)).encode()).hexdigest()[:16]
fps = {s: fingerprint(man[man.split == s].rel_path) for s in ["train", "val", "test"]}
counts = pd.crosstab(man.split, man.label, margins=True)
print(counts, "\nfingerprints:", fps)
by_src = pd.crosstab([man.label, man.source_dataset], man.split)
by_src["test_%"] = (100 * by_src["test"] / by_src.sum(1)).round(1)
print("\nper source:\n", by_src.to_string())
print("\nCV folds (train+val pool):\n", pd.crosstab(man[man.split != "test"].cv_fold, man[man.split != "test"].label))

prot = []
for name, rule in PROTOCOLS.items():
    tr = man[f"train_{name}"]; te = man.split == "test"
    prot.append({"protocol": name, "held_out": "-" if rule is None else f"{rule[0]}: {rule[1]} = {rule[2]}",
                 "train_images": int(tr.sum()),
                 **{f"train_{c}": int((tr & (man.label == c)).sum()) for c in CLASSES},
                 "test_images": int(te.sum()), "heldout_test_images": int((te & man[f"heldout_{name}"]).sum())})
prot = pd.DataFrame(prot)
print("\nProtocols:\n", prot.to_string(index=False))

from sklearn.utils.class_weight import compute_class_weight
ytr = man[man.split == "train"].label_idx.values
class_weights = {int(i): float(w) for i, w in enumerate(compute_class_weight("balanced", classes=np.arange(3), y=ytr))}
print("class weights (train):", class_weights)

keep = ["rel_path", "label", "label_idx", "source_dataset", "generator_family", "group", "group0", "split", "cv_fold",
        "south_asian"] + [c for c in man.columns if c.startswith(("train_", "heldout_"))]
split_df = man[[c for c in keep if c in man.columns]]
split_df.to_csv(D_SPLIT / "split_manifest.csv", index=False)
by_src.to_csv(D_SPLIT / "split_by_source.csv"); prot.to_csv(D_SPLIT / "protocols.csv", index=False)
json.dump({"protocol": "Secondary only. Frozen test = 1/7 stratified (class x source) group fold; "
                       f"{CV_FOLDS} stratified group folds on the rest (fold 0 = validation for single runs).",
           "seed": SEED, "fingerprints": fps, "class_weights": class_weights, "classes": CLASSES,
           "neardup_hamming_used": int(NEARDUP_USED),
           "counts": {f"{a}/{b}": int(v) for (a, b), v in split_df.groupby(["split", "label"]).size().items()},
           "protocols": {k: (None if v is None else list(v)) for k, v in PROTOCOLS.items()},
           "path_root": "rel_path is relative to the dataset v4 folder (the one with build_summary.json)"},
          open(D_SPLIT / "split_summary.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(7, 3.6))
pd.crosstab(man.split, man.label).reindex(["train", "val", "test"]).plot(kind="bar", ax=ax, color=list(colors.values()))
ax.set_title("Split sizes (Secondary only, group-aware)"); ax.set_ylabel("Images"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(D_SPLIT / "fig_split_sizes.png"); plt.show()
''')

# =====================================================================
md("""## 7. Feature-extraction comparison (supervisor step 4; training pool only)
Candidate feature families are compared on the **same** images from the train/val pool (the test split is not touched).
Each family is scored with a fixed simple classifier (standardise → logistic regression, balanced) under 5-fold **group**
CV. A frozen ImageNet EfficientNetB0 embedding is the spatial reference; **CNN + X** tests whether a frequency/residual
family adds information the CNN does not have — the premise of spatial-frequency fusion.

**Selection rule (fixed before running):** frequency stream = FFT/DCT/DWT with the highest CNN+X macro-F1 (ties within
0.01 → cheaper). SRM residual stream is kept if CNN+SRM beats CNN alone by ≥ 0.01.""")
code(r'''
# CELL 7 - EXTRACT + EVALUATE FEATURE FAMILIES
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

poolm = man[man.split != "test"]
fs = pd.concat([poolm[poolm.label == c].sample(min(FEAT_PER_CLASS, (poolm.label == c).sum()), random_state=SEED)
                for c in CLASSES]).reset_index(drop=True)
print("feature-analysis sample:", fs.label.value_counts().to_dict())
with ThreadPoolExecutor(N_WORKERS) as ex:
    X_img = np.stack(list(ex.map(lambda p: tu.load_for_model(DATA_ROOT / p), fs.rel_path)))
y, groups_fs = fs.label_idx.values, fs.group.values

def extract(fn):
    with ThreadPoolExecutor(N_WORKERS) as ex:
        return np.stack(list(ex.map(fn, X_img, chunksize=32)))

feats, cost_ms = {}, {}
for name, fn in tu.FEATURES.items():
    t = time.time(); _ = [fn(x) for x in X_img[:50]]; cost_ms[name] = (time.time() - t) / 50 * 1000
    feats[name] = extract(fn)
    print(f"{name:45s} dim={feats[name].shape[1]:4d}  {cost_ms[name]:.1f} ms/img")

CNN_NAME = "CNN spatial (EfficientNetB0 ImageNet, frozen)"
try:
    import tensorflow as tf
    enc = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", pooling="avg",
                                               input_shape=(IMG_SIZE, IMG_SIZE, 3))
    t = time.time()
    feats[CNN_NAME] = enc.predict(X_img.astype("float32"), batch_size=64, verbose=0)
    cost_ms[CNN_NAME] = (time.time() - t) / len(X_img) * 1000
    print(f"{CNN_NAME:45s} dim={feats[CNN_NAME].shape[1]:4d}  {cost_ms[CNN_NAME]:.1f} ms/img")
except Exception as e:
    print("CNN embedding skipped:", type(e).__name__, str(e)[:150])

cvg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
def evaluate(X, yy=None, gg=None):
    yy = y if yy is None else yy; gg = groups_fs if gg is None else gg
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    r = cross_validate(clf, np.nan_to_num(X), yy, groups=gg, cv=cvg,
                       scoring=["f1_macro", "accuracy", "balanced_accuracy"], n_jobs=-1)
    return r["test_f1_macro"].mean(), r["test_f1_macro"].std(), r["test_accuracy"].mean(), r["test_balanced_accuracy"].mean()

rows = []
for name, X in feats.items():
    f1m, f1s, acc, _ = evaluate(X)
    rows.append({"features": name, "type": "single", "dim": X.shape[1], "macro_f1": f1m, "macro_f1_std": f1s,
                 "accuracy": acc, "ms_per_img": cost_ms[name]})
if CNN_NAME in feats:
    for name in tu.FEATURES:
        X = np.hstack([feats[CNN_NAME], feats[name]])
        f1m, f1s, acc, _ = evaluate(X)
        rows.append({"features": f"CNN + {name}", "type": "CNN + X", "dim": X.shape[1], "macro_f1": f1m,
                     "macro_f1_std": f1s, "accuracy": acc, "ms_per_img": cost_ms[CNN_NAME] + cost_ms[name]})
feat_tab = pd.DataFrame(rows).sort_values(["type", "macro_f1"], ascending=[False, False])
feat_tab.to_csv(D_FEAT / "feature_comparison.csv", index=False)
print(feat_tab.round(4).to_string(index=False))

FREQ = [k for k in tu.FEATURES if k.split(" ")[0] in ("FFT", "DCT", "DWT")]
RES = [k for k in tu.FEATURES if k.startswith("SRM")][0]
key = (lambda n: f"CNN + {n}") if CNN_NAME in feats else (lambda n: n)
score = feat_tab.set_index("features").macro_f1
cost = feat_tab.set_index("features").ms_per_img
ranked = sorted(FREQ, key=lambda n: -score[key(n)])
close = [n for n in ranked if score[key(ranked[0])] - score[key(n)] <= 0.01]
best = min(close, key=lambda n: cost[n])
cnn_alone = float(score.get(CNN_NAME, np.nan))
use_res = bool(CNN_NAME in feats and score[key(RES)] - cnn_alone >= 0.01)
selection = {"frequency_branch": best, "frequency_branch_short": best.split(" ")[0], "use_residual_stream": use_res,
             "cnn_alone_macro_f1": None if np.isnan(cnn_alone) else cnn_alone,
             "scores_used": {n: float(score[key(n)]) for n in FREQ + [RES]},
             "rule": "highest CNN+X macro-F1 among FFT/DCT/DWT (ties within 0.01 -> cheaper); "
                     "SRM stream if CNN+SRM - CNN >= 0.01",
             "evaluated_on": "train/val pool only (test untouched), 5-fold group CV, logistic regression"}
json.dump(selection, open(D_FEAT / "selected_features.json", "w"), indent=2)
print("\nSELECTED:", json.dumps(selection, indent=2))
''')

# =====================================================================
md("""## 8. Shortcut audit — source probe (novelty N2)
If a simple classifier can tell **which source** an image came from inside one class, a deep model could learn the
source instead of the manipulation. We probe this per class with the same features (5-fold group CV, balanced accuracy,
chance = 1 / number of sources). High values for *fake* sources are expected (different generators leave different
traces); the important check is the **Natural** class, where real photos vs real video frames should not be trivially
separable by colour / framing.""")
code(r'''
# CELL 8 - SOURCE PROBE
probe_rows = []
probe_feats = {k: v for k, v in feats.items() if k in (CNN_NAME, "Colour statistics (RGB/HSV)", best, RES)}
for c in CLASSES:
    m = (fs.label == c).values
    srcs = fs.loc[m, "source_dataset"]
    ok = srcs.map(srcs.value_counts()) >= 10
    if srcs[ok].nunique() < 2:
        continue
    mm = np.where(m)[0][ok.values]
    ys = pd.factorize(fs.source_dataset.values[mm])[0]
    for name, X in probe_feats.items():
        try:
            _, _, _, bacc = evaluate(X[mm], ys, groups_fs[mm])
        except ValueError as e:                    # a source with too few groups for 5 folds
            print("probe skipped", c, name, e); continue
        probe_rows.append({"class": c, "features": name, "n_sources": int(ys.max() + 1),
                           "chance": round(1 / (ys.max() + 1), 3), "balanced_acc": round(bacc, 3)})
probe = pd.DataFrame(probe_rows)
print(probe.to_string(index=False))
probe.to_csv(D_FEAT / "source_probe.csv", index=False)
if len(probe):
    pv = probe.pivot(index="features", columns="class", values="balanced_acc")
    ax = pv.plot(kind="barh", figsize=(7.5, 3.4), color=[colors[c] for c in pv.columns])
    ax.set_xlabel("balanced accuracy of predicting the SOURCE within a class"); ax.set_xlim(0, 1)
    ax.set_title("Source probe (higher = source easier to identify)")
    plt.tight_layout(); plt.savefig(D_FEAT / "fig_source_probe.png"); plt.show()
''')

# =====================================================================
md("## 9. Feature figures")
code(r'''
# CELL 9 - MEAN SPECTRA PER CLASS AND PER GENERATOR FAMILY, FEATURE EXAMPLES, COMPARISON BARS
import pywt
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for k, c in enumerate(CLASSES):
    idx = np.where(y == CLASS_TO_IDX[c])[0][:500]
    m = np.mean([tu.fft_logmag(tu.to_gray(X_img[i])) for i in idx], axis=0)
    im = axes[k].imshow(m, cmap="magma"); axes[k].set_title(f"Mean log |FFT| - {c}"); axes[k].axis("off")
    plt.colorbar(im, ax=axes[k], fraction=0.046)
fam_s = fs.label + " / " + fs.generator_family
for f in sorted(fam_s.unique()):
    idx = np.where(fam_s == f)[0][:400]
    prof = np.mean([tu.radial_profile(tu.fft_logmag(tu.to_gray(X_img[i])), 64) for i in idx], axis=0)
    axes[3].plot(np.linspace(0, 1, 64), prof, label=f, lw=1.2)
axes[3].set_xlabel("normalised frequency radius"); axes[3].set_ylabel("mean log magnitude")
axes[3].set_title("Radial spectrum per generator family"); axes[3].legend(fontsize=6)
plt.tight_layout(); plt.savefig(D_FEAT / "fig_fft_spectra.png"); plt.show()

fig, axes = plt.subplots(3, 6, figsize=(14, 7))
for r, c in enumerate(CLASSES):
    x = X_img[np.where(y == CLASS_TO_IDX[c])[0][0]]
    LL, (LH, HL, HH) = pywt.dwt2(tu.to_gray(x), "haar")
    panels = [(x, "RGB input"), (np.abs(LH), "DWT LH"), (np.abs(HL), "DWT HL"), (np.abs(HH), "DWT HH"),
              (tu.fft_logmag(tu.to_gray(x)), "log |FFT|"), (np.abs(tu.srm_residuals(x)[1]), "SRM residual")]
    for k, (img, ttl) in enumerate(panels):
        axes[r, k].imshow(img, cmap=None if k == 0 else "gray", vmax=None if k in (0, 4) else np.percentile(img, 99))
        axes[r, k].set_title(f"{c} - {ttl}" if k == 0 else ttl, fontsize=8); axes[r, k].axis("off")
plt.tight_layout(); plt.savefig(D_FEAT / "fig_feature_examples.png"); plt.show()

ft = feat_tab.sort_values("macro_f1")
fig, ax = plt.subplots(figsize=(8, 0.32 * len(ft) + 1))
ax.barh(ft.features, ft.macro_f1, xerr=ft.macro_f1_std, color=["#4C72B0" if t == "single" else "#DD8452" for t in ft.type])
ax.set_xlabel("Macro-F1 (5-fold group CV, logistic regression)"); ax.set_xlim(0, 1)
ax.set_title("Feature-extraction comparison (blue = single family, orange = CNN + family)")
for i, v in enumerate(ft.macro_f1): ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=7)
plt.tight_layout(); plt.savefig(D_FEAT / "fig_feature_comparison.png"); plt.show()
''')

# =====================================================================
md("## 10. Run log and README")
code(r'''
# CELL 10 - RUN LOG + README
import sklearn, PIL, cv2
versions = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "Pillow": PIL.__version__, "opencv": cv2.__version__}
try:
    import tensorflow as tf; versions["tensorflow"] = tf.__version__
except Exception:
    pass
run_log = {"notebook": "NB01-S read-audit-preprocess-features-split (Secondary only, dataset v4)",
           "environment": "KAGGLE" if IN_KAGGLE else "LOCAL", "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
           "runtime_min": round((time.time() - T0) / 60, 1), "data_root": str(DATA_ROOT), "versions": versions,
           "images": int(len(man)), "split_fingerprints": fps, "jpeg_format_uniform": bool(FORMAT_UNIFORM),
           "selected_features": selection,
           "source_probe": probe.to_dict("records") if len(probe) else []}
json.dump(run_log, open(OUT / "run_log.json", "w"), indent=2)
(OUT / "README.md").write_text(f"""# NB01-S outputs (Secondary only, dataset v4)
- 01_audit/      inventory_audit.csv, audit_summary.json, format_by_source.csv, figures
- 02_preprocess/ thesis_utils.py (shared code), preprocess_config.json
- 03_features/   feature_comparison.csv, selected_features.json, source_probe.csv, figures
- 04_split/      split_manifest.csv  <- NB02-S / NB03-S read this (rel_path relative to the dataset v4 folder)
                 split_summary.json (fingerprints {fps}, class weights), protocols.csv, split_by_source.csv
Columns: split = train / val / test (test frozen); cv_fold 0-4 (-1 = test);
         train_<protocol> = image may be used for training in that protocol; heldout_<protocol> = held-out subset.
Runtime: {run_log['runtime_min']} min ({run_log['environment']}).
""", encoding="utf-8")
print(json.dumps({k: v for k, v in run_log.items() if k != "source_probe"}, indent=2))
print("\nNOTEBOOK 01-S COMPLETE")
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).with_name("thesis-notebook-v4-01s-read-preprocess-features-split.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("written", out)
