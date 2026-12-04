"""Generates Notebook 00 (.ipynb): builds Thesis Dataset v4 (Secondary data only) on Kaggle. Run: python make_nb00_v4.py"""
import json
from pathlib import Path

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": s.strip("\n")})

md(r"""
# Notebook 00 — Build Thesis Dataset v4 (Secondary data only)
The thesis uses **only public (Secondary) data**. v4 keeps all of Thesis Dataset v2 and adds modern and more varied
generators / manipulations, with **source + generator metadata for every image** so later notebooks can make
source-aware and generator-held-out splits.

| Class | Source (licence) | Generator family | Framing |
|---|---|---|---|
| AI_Generated | v2: SFHQ pt1, 140K StyleGAN, TPDNE | GAN | aligned, resized |
| | StyleGAN3 fakes — troykueh (CC BY-NC-SA 4.0) | GAN | aligned, resized |
| | SFHQ-T2I: FLUX.1 schnell/dev/pro, SDXL, DALL-E 3 — selfishgene (MIT) | diffusion | YuNet crop |
| | Stable Diffusion v1.4 portraits — bwandowando (CC0) | diffusion | YuNet crop |
| Deepfake | v2: OpenForensics fakes (CC BY 4.0) | faceswap | v2 crop |
| | RTFS-10k inswapper / uniface frames — stplusplus (CC BY-SA 4.0) | faceswap | YuNet crop |
| | FaceForensics++ C23: Deepfakes, FaceSwap, FaceShifter — gradientvoyager (CC BY-NC-SA 4.0) | faceswap | given 224 crop |
| | FaceForensics++ C23: Face2Face, NeuralTextures | reenactment | given 224 crop |
| | DF40 SimSwap videos — nhalac (CC0) | faceswap | YuNet crop |
| | FFHQ face swaps (Naim & Rumee, ICCIT 2024) — syedajannatulnaim (MIT) | faceswap | aligned, resized |
| Natural | v2: FFHQ, OpenForensics real | real photo | as in v2 |
| | Unsplash portraits — subrahmanya090 (Apache-2.0) | real photo | YuNet crop |
| | RTFS-10k real target clips | real video | YuNet crop |
| | FaceForensics++ C23 original frames | real video | given 224 crop |

**Shortcut controls:** real and fake frames of the same video (RTFS, FF++ / DF40) share one `group_id`, so a video never
lands on both sides of a split and "video frame" is not a Deepfake cue. Real portrait photos (Unsplash) balance the
studio-portrait look of diffusion faces. New crops use a **1.33 ×** face box so the face fills ~75 % of the image like v2;
the last cell re-measures every source (framing audit) and saves the table + figure as evidence.

**Two run modes** (first line of CELL 1):
* `RUN_MODE = "TRIAL"` — trial run of this notebook (not the model's test set): ~30 random images per source,
  ~10–15 min; checks every input, path and step.
* `RUN_MODE = "FULL"` — the real dataset (~20k per class), ~4–5 h on CPU.

**Kaggle settings:** Accelerator **None (CPU)** · Internet **On** · Inputs (+ Add Input → Datasets, search the slug):
`<your-kaggle-username>/thesis-dataset-v2`, `selfishgene/sfhq-t2i-synthetic-faces-from-text-2-image-models`, `stplusplus/rtfs-10k`,
`gradientvoyager/faceforensics-c23-extracted-faces-100k`, `nhalac/df40-simswap`,
`syedajannatulnaim/deepfakeface-swapped-images-using-ffhq-dataset`, `subrahmanya090/face-images-high-quality-scraped-from-unsplash`,
`troykueh/real-vs-fake-faces-stylegan3`, `bwandowando/faces-dataset-using-stable-diffusion-v14`
· **Save Version → Save & Run All (Commit)**.
""")

code(r'''
# CELL 1 - CONFIG + INPUT DISCOVERY
RUN_MODE = "TRIAL"           # "TRIAL" = ~30 random images per source (quick check of this notebook)  |  "FULL" = real dataset

import os, sys, json, time, random, shutil, hashlib, re, urllib.request
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2
from PIL import Image

assert RUN_MODE in ("TRIAL", "FULL")
TEST = RUN_MODE == "TRIAL" or os.environ.get("THESIS_SMOKE") == "1"
SEED = 42
random.seed(SEED); np.random.seed(SEED)
T0 = time.time()
IMG, JPEG_Q, MIN_FACE = 256, 95, 64
MARGIN, CY_POS = 1.33, 0.53           # crop = max(w,h) x 1.33, face centre at 53 % of height -> face fills ~0.75 (v2 audit)
# per-source targets for FULL (TEST uses N_TEST for every source)
N = dict(T2I=6000, SD14=2000, SG3=3000,                                  # AI
         RTFS_FAKE=6000, FFPP_SWAP=3000, FFPP_REENACT=1000, DF40=1000, FFHQ_SWAP=2000,   # Deepfake
         RTFS_REAL_FRAMES=4, FFPP_REAL=3000, UNSPLASH=3000)               # Natural (RTFS: frames per clip)
FFPP_MAX_FRAMES_PER_VIDEO = 3
MAX_PER_YT_ID = 20
N_TEST = 30

IN_KAGGLE = Path("/kaggle/input").exists()
INP = Path("/kaggle/input") if IN_KAGGLE else Path(os.environ["THESIS_V4_INPUT"])
NAME = "Thesis Dataset v4" + (" TRIAL" if TEST else "")
OUT = (Path("/kaggle/working") if IN_KAGGLE else Path(os.environ["THESIS_V4_OUT"])) / NAME

def find_file(name):
    for dp, dn, fn in os.walk(INP, followlinks=True):
        if name in fn:
            return Path(dp) / name
    return None
def find_dir(name):
    for dp, dn, fn in os.walk(INP, followlinks=True):
        if name in dn:
            return Path(dp) / name
    return None

def parent_of(p):
    return p.parent if p else None
SRC = {"v2": parent_of(find_file("build_summary.json")),
       "t2i_csv": find_file("SFHQ_T2I_dataset.csv"),
       "rtfs": parent_of(find_file("inswapper.csv")),
       "ffpp_csv": find_file("dataset_manifest.csv"),
       "df40": find_dir("df40-simswap"),
       "ffhq_swap": find_dir("flickr_deepfake"),
       "unsplash": find_dir("face_images_scraped_from_unsplash_high_quality_with_noise"),
       "sg3": find_dir("Fake faces"),
       "sd14": find_dir("faces-dataset-using-stable-diffusion-v14")}
for k, v in SRC.items():
    print(f"{k:10s}:", v if v and Path(v).exists() else "NOT ATTACHED")
assert SRC["v2"] and json.load(open(SRC["v2"] / "build_summary.json")).get("dataset_version", 2) == 2, \
    "attach <your-kaggle-username>/thesis-dataset-v2"
MISSING = [k for k, v in SRC.items() if not (v and Path(v).exists())]
if MISSING and not TEST:
    raise SystemExit(f"FULL run needs every input - missing: {MISSING}")
N_WORKERS = os.cpu_count() or 2
def pmap(f, jobs, chunksize=8):
    # parallel on Kaggle (Linux fork: one YuNet per process); sequential on Windows (local test)
    if os.name == "nt":
        yield from map(f, jobs); return
    import multiprocessing as mp
    with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("fork")) as ex:
        yield from ex.map(f, jobs, chunksize=chunksize)
def log(*a):
    print(f"[{(time.time()-T0)/60:6.1f} min]", *a, flush=True)
def n_of(key):
    return N_TEST if TEST else N[key]
log("RUN_MODE:", RUN_MODE, "| CPU workers:", N_WORKERS, "| output:", OUT)
''')

code(r'''
# CELL 2 - YuNet FACE DETECTOR + IMAGE HELPERS
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET = (Path("/kaggle/working") if IN_KAGGLE else OUT.parent) / "face_detection_yunet_2023mar.onnx"
YUNET.parent.mkdir(parents=True, exist_ok=True)
if not YUNET.exists():
    urllib.request.urlretrieve(YUNET_URL, YUNET)
assert hashlib.sha256(YUNET.read_bytes()).hexdigest() == YUNET_SHA256, "YuNet checksum mismatch"

_DET = {}
def _det():
    if "d" not in _DET:                      # one detector per worker process
        _DET["d"] = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 5000)
    return _DET["d"]

def detect_largest(bgr):
    """Largest face (x, y, w, h) in full-image pixels, or None."""
    scale = 640.0 / max(bgr.shape[:2]) if max(bgr.shape[:2]) > 640 else 1.0
    small = cv2.resize(bgr, None, fx=scale, fy=scale) if scale != 1.0 else bgr
    d = _det(); d.setInputSize((small.shape[1], small.shape[0]))
    _, faces = d.detect(small)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda q: q[2] * q[3])
    return [v / scale for v in f[:4]]

def face_crop_rgb(rgb):
    """Square box max(w,h) x MARGIN, face centre at CY_POS -> 256 RGB uint8, or None (no face / box leaves image)."""
    box = detect_largest(np.ascontiguousarray(rgb[:, :, ::-1]))
    if box is None:
        return None
    x, y, w, h = box
    if max(w, h) < MIN_FACE:
        return None
    s = max(w, h) * MARGIN; cx, cy = x + w / 2, y + h / 2
    H, W = rgb.shape[:2]
    si = int(round(s))
    if si > min(H, W):                       # face too large for a 1.33x box -> skip (no padding)
        return None
    # keep the box size (= same zoom for every source); shift it inside the image if the face is near an edge
    l = min(max(0, int(round(cx - s / 2))), W - si)
    t = min(max(0, int(round(cy - CY_POS * s))), H - si)
    return np.asarray(Image.fromarray(rgb[t:t + si, l:l + si]).resize((IMG, IMG), Image.LANCZOS))

def resize_rgb(rgb):
    """Already face-framed source (aligned or given crop): centre square + resize; must contain a face."""
    m = min(rgb.shape[:2]); oy, ox = (rgb.shape[0] - m) // 2, (rgb.shape[1] - m) // 2
    sq = np.ascontiguousarray(rgb[oy:oy + m, ox:ox + m])
    if detect_largest(sq[:, :, ::-1].copy()) is None:
        return None
    return np.asarray(Image.fromarray(sq).resize((IMG, IMG), Image.LANCZOS))

def proc_file(args):
    key, path, mode = args
    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        return key, (face_crop_rgb(rgb) if mode == "crop" else resize_rgb(rgb))
    except Exception:
        return key, None

def read_frames(path, fracs):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    for fr in fracs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(fr * n))))
        ok, im = cap.read()
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if ok else None)
    cap.release()
    return out

def proc_video(args):
    key, path, fracs = args
    try:
        return key, [None if f is None else face_crop_rgb(f) for f in read_frames(path, fracs)]
    except Exception:
        return key, [None] * len(fracs)

def dhash(rgb):
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)

FOLDER = {"AI_Generated": "AI Generated Images", "Deepfake": "Deepfake images", "Natural": "Natural images"}
COUNT = {}
def save_row(rgb, label, source, family, group, original, **extra):
    COUNT[source] = COUNT.get(source, 0) + 1
    rel = f"Secondary dataset/{FOLDER[label]}/{label}_{source}_{COUNT[source]:05d}.jpg"
    p = OUT / rel; p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(p, quality=JPEG_Q)
    return {"new_path": rel, "label": label, "source_dataset": source, "generator_family": family,
            "group_id": group, "original": original, "dhash": dhash(rgb), **extra}

def take_files(cands, quota, label, source, family, mode, chunks=16):
    """cands: DataFrame with columns path, group, original (+ optional extra cols); keeps the first `quota` usable faces."""
    rows = []
    extra_cols = [c for c in cands.columns if c not in ("path", "group", "original")]
    info = cands.reset_index(drop=True)
    for i, img in pmap(proc_file, [(i, p, mode) for i, p in enumerate(info.path)], chunks):
        if img is None or len(rows) >= quota:
            continue
        r = info.iloc[i]
        rows.append(save_row(img, label, source, family, r.group, r.original, **{c: r[c] for c in extra_cols}))
    log(f"  {label:12s} {source:28s} {len(rows):6d} / {quota} (from {len(cands)} candidates)")
    return rows

def list_images(root, exclude=None):
    out = []
    for dp, dn, fn in os.walk(root, followlinks=True):
        if exclude and re.search(exclude, dp, re.I):
            continue
        out += [os.path.join(dp, f) for f in fn if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    return sorted(out)

ROWS = []
rng = np.random.default_rng(SEED)
log("YuNet ok | margin", MARGIN, "| face centre at", CY_POS)
''')

code(r'''
# CELL 3 - ALL v2 SECONDARY IMAGES (no Primary)
if OUT.exists():
    shutil.rmtree(OUT)
man2 = pd.read_csv(SRC["v2"] / "manifest.csv")
assert not man2.new_path.str.contains("Primary").any()
FAM2 = {"SFHQ_pt1": "GAN", "140K_StyleGAN_fake": "GAN", "TPDNE_like_1024": "GAN", "OpenForensics_fake": "faceswap",
        "FFHQ_png": "real_photo", "OpenForensics_real": "real_photo"}
old = man2.groupby("source_dataset").sample(frac=1, random_state=SEED).groupby("source_dataset").head(N_TEST) if TEST else man2
for rel in old.new_path:
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC["v2"] / rel, OUT / rel)
old = old.assign(original="v2:" + old.new_path, generator_family=old.source_dataset.map(FAM2))
old = old[["new_path", "label", "source_dataset", "generator_family", "group_id", "original", "dhash"]]
log("copied from v2:", old.source_dataset.value_counts().to_dict())
''')

code(r'''
# CELL 4 - AI_Generated: diffusion (SFHQ-T2I 5 generators, SD v1.4) + GAN (StyleGAN3)
if SRC["t2i_csv"]:
    t2i = pd.read_csv(SRC["t2i_csv"])
    idx = {os.path.basename(p): p for p in list_images(SRC["t2i_csv"].parent)}
    t2i = t2i[t2i.image_filename.isin(idx)].copy()
    SA = r"south asian|indian|bangladeshi|pakistani|sri lankan|nepali"
    t2i["south_asian"] = t2i.text_prompt.str.lower().str.contains(SA)
    t2i["r"] = rng.random(len(t2i))
    gens = sorted(t2i.model_used.unique())
    total = n_of("T2I") if not TEST else N_TEST * len(gens)
    quota = {g: total // len(gens) for g in gens}
    short = {g: max(0, quota[g] - int(0.9 * (t2i.model_used == g).sum())) for g in gens}   # DALL-E 3 is small
    big = [g for g in gens if short[g] == 0]
    for g in gens:
        quota[g] = quota[g] - short[g] + (sum(short.values()) // len(big) if g in big else 0)
    for g in gens:
        c = t2i[t2i.model_used == g].sort_values("r").head(int(1.6 * quota[g]) + 10)
        c = pd.DataFrame({"path": c.image_filename.map(idx), "group": "T2I_" + c.image_filename,
                          "original": "sfhq-t2i:" + c.image_filename, "south_asian": c.south_asian.values})
        ROWS += take_files(c, quota[g], "AI_Generated", f"SFHQ_T2I_{g}", "diffusion", "crop")

if SRC["sd14"]:
    files = [p for p in list_images(SRC["sd14"]) if "invalid" not in p.lower()]
    files = list(rng.permutation(files))
    c = pd.DataFrame({"path": files, "group": ["SD14_" + Path(p).stem for p in files],
                      "original": ["sd14:" + Path(p).name for p in files]})
    ROWS += take_files(c, n_of("SD14"), "AI_Generated", "SD_v1_4", "diffusion", "crop")

if SRC["sg3"]:
    files = list(rng.permutation(list_images(SRC["sg3"])))[: int(1.2 * n_of("SG3")) + 10]
    c = pd.DataFrame({"path": files, "group": ["SG3_" + Path(p).stem for p in files],
                      "original": ["stylegan3:" + Path(p).name for p in files]})
    ROWS += take_files(c, n_of("SG3"), "AI_Generated", "StyleGAN3", "GAN", "resize")
''')

code(r'''
# CELL 5 - DEEPFAKE + NATURAL from videos and frame datasets (RTFS-10k, FaceForensics++ C23, DF40 SimSwap)
# --- RTFS-10k: fake videos (1 frame each, inswapper/uniface 50:50) + real target clips (4 frames each)
if SRC["rtfs"]:
    R = SRC["rtfs"]
    vid_index = {os.path.basename(p): p for dp, dn, fn in os.walk(R, followlinks=True)
                 for p in [os.path.join(dp, f) for f in fn] if p.endswith(".mp4")}
    gen = pd.concat([pd.read_csv(R / "inswapper.csv"), pd.read_csv(R / "uniface.csv")], ignore_index=True)
    gen = gen[(gen.success.astype(str) == "True") & gen.filename.isin(vid_index)].copy()
    gen["yt"] = gen.video.str.rsplit("_", n=2).str[0]
    gen["r"] = rng.random(len(gen))
    gen = gen.sort_values("r").groupby("yt").head(MAX_PER_YT_ID)
    for g, gg in gen.groupby("generator"):
        q, k = (n_of("RTFS_FAKE") // 2 if not TEST else N_TEST), 0
        cand = gg.head(int(1.4 * q) + 10).reset_index(drop=True)
        jobs = [(i, vid_index[r.filename], [float(rng.uniform(0.15, 0.85))]) for i, r in cand.iterrows()]
        for i, crops in pmap(proc_video, jobs):
            if crops[0] is None or k >= q:
                continue
            k += 1; r = cand.iloc[i]
            ROWS.append(save_row(crops[0], "Deepfake", f"RTFS_{g}", "faceswap", f"RTFS_{r.yt}", f"rtfs:{r.filename}"))
        log(f"  Deepfake     RTFS_{g:23s} {k:6d} / {q}")
    vids = pd.read_csv(R / "videos.csv"); vids = vids[vids.filename.isin(vid_index)].copy()
    vids = vids.sample(frac=1, random_state=SEED)
    if TEST:
        vids = vids.head(N_TEST // 2)
    fr = [float(f) for f in np.linspace(0.15, 0.85, N["RTFS_REAL_FRAMES"] if not TEST else 2)]
    k = 0
    for fn, crops in pmap(proc_video, [(r.filename, vid_index[r.filename], fr) for r in vids.itertuples()], 4):
        yt = str(vids.loc[vids.filename == fn, "id"].iloc[0])
        for j, crop in enumerate(crops):
            if crop is not None:
                k += 1
                ROWS.append(save_row(crop, "Natural", "RTFS_real", "real_video", f"RTFS_{yt}", f"rtfs:{fn}#{j}"))
    log(f"  Natural      RTFS_real                    {k:6d}")

# --- FaceForensics++ C23 face crops (224 px, already framed): fake types + original frames
if SRC["ffpp_csv"]:
    ff = pd.read_csv(SRC["ffpp_csv"])
    ff = ff[ff.fake_type != "DeepFakeDetection"]                 # different (actor) source videos -> not used
    root = SRC["ffpp_csv"].parent
    ff["path"] = [str(root / s / t / f) for s, t, f in zip(ff.split, ff.fake_type, ff.filename)]
    ff["video"] = ff.filename.str.rsplit("_f", n=1).str[0]
    ff["r"] = rng.random(len(ff))
    ff = ff.sort_values("r").groupby("video").head(FFPP_MAX_FRAMES_PER_VIDEO)
    plan = [("Deepfakes", "faceswap", "FFPP_SWAP", 3), ("FaceSwap", "faceswap", "FFPP_SWAP", 3),
            ("FaceShifter", "faceswap", "FFPP_SWAP", 3), ("Face2Face", "reenactment", "FFPP_REENACT", 2),
            ("NeuralTextures", "reenactment", "FFPP_REENACT", 2), ("Real", "real_video", "FFPP_REAL", 1)]
    for t, fam, key, parts in plan:
        q = N_TEST if TEST else n_of(key) // parts
        d = ff[ff.fake_type == t].head(int(1.3 * q) + 10)
        c = pd.DataFrame({"path": d.path.values, "group": ("FF_" + d.source_id.astype(str).str.zfill(3)).values,
                          "original": ("ffpp:" + d.split + "/" + t + "/" + d.filename).values})
        label = "Natural" if t == "Real" else "Deepfake"
        ROWS += take_files(c, q, label, f"FFPP_{t}", fam, "resize")

# --- DF40 SimSwap videos (FaceForensics++ source ids "target_source.mp4" -> same group as FF++ target video)
if SRC["df40"]:
    vids = sorted(p for p in (os.path.join(dp, f) for dp, dn, fn in os.walk(SRC["df40"], followlinks=True) for f in fn)
                  if p.endswith(".mp4"))
    vids = list(rng.permutation(vids))
    q, k = n_of("DF40"), 0
    for p, crops in pmap(proc_video, [(p, p, [float(rng.uniform(0.15, 0.85))]) for p in vids[: int(1.4 * q) + 10]]):
        if crops[0] is None or k >= q:
            continue
        k += 1
        tgt = Path(p).stem.split("_")[0].zfill(3)
        ROWS.append(save_row(crops[0], "Deepfake", "DF40_SimSwap", "faceswap", f"FF_{tgt}", f"df40:{Path(p).name}"))
    log(f"  Deepfake     DF40_SimSwap                 {k:6d} / {q}")
''')

code(r'''
# CELL 6 - FFHQ face swaps (Deepfake) + Unsplash real portraits (Natural)
if SRC["ffhq_swap"]:
    files = list(rng.permutation(list_images(SRC["ffhq_swap"])))[: int(1.3 * n_of("FFHQ_SWAP")) + 10]
    tgt = [Path(p).stem.split("_")[-1] for p in files]                   # "source_target.jpg"
    c = pd.DataFrame({"path": files, "group": [f"FFHQ_png_{int(t):05d}" if t.isdigit() else f"FFHQSWAP_{t}" for t in tgt],
                      "original": ["ffhq-swap:" + Path(p).name for p in files]})
    ROWS += take_files(c, n_of("FFHQ_SWAP"), "Deepfake", "FFHQ_FaceSwap", "faceswap", "resize")

if SRC["unsplash"]:
    sub = sorted(d.name for d in SRC["unsplash"].iterdir() if d.is_dir())
    print("Unsplash sub-folders:", sub)
    bad = [s for s in sub if re.search(r"\b(fake|ai|generated|synthetic|deepfake)\b", s.replace("_", "-"), re.I)]
    assert not bad, f"Unsplash folders look synthetic, check before using: {bad}"
    files = list(rng.permutation(list_images(SRC["unsplash"])))[: int(2.5 * n_of("UNSPLASH")) + 10]   # many have no usable face
    c = pd.DataFrame({"path": files, "group": ["UNS_" + Path(p).stem for p in files],
                      "original": ["unsplash:" + os.path.relpath(p, SRC["unsplash"]) for p in files]})
    ROWS += take_files(c, n_of("UNSPLASH"), "Natural", "Unsplash", "real_photo", "crop")
log("new images:", len(ROWS))
''')

code(r'''
# CELL 7 - MANIFEST, DUPLICATES, SUMMARY
man = pd.concat([old, pd.DataFrame(ROWS)], ignore_index=True)
new_mask = ~man.original.str.startswith("v2:")
dup = new_mask & man.duplicated("dhash", keep="first")       # exact perceptual duplicates among new images
for rel in man.loc[dup, "new_path"]:
    (OUT / rel).unlink(missing_ok=True)
man = man[~dup].reset_index(drop=True)
man["south_asian"] = man["south_asian"].map(lambda v: v is True or v == 1) if "south_asian" in man else False
assert man.generator_family.notna().all(), man[man.generator_family.isna()].source_dataset.unique()
man.to_csv(OUT / "manifest.csv", index=False)

on_disk = sorted(p.relative_to(OUT).as_posix() for p in (OUT / "Secondary dataset").rglob("*") if p.is_file())
assert on_disk == sorted(man.new_path), "manifest and files disagree"
assert not any("Primary" in p for p in on_disk), "Primary data must not be in v4"
counts = man.label.value_counts().to_dict()
summary = {
    "dataset_version": 4, "secondary_only": True, "run_mode": RUN_MODE,
    "built_from": "Thesis Dataset v2 (Secondary) + SFHQ-T2I + SD v1.4 + StyleGAN3 + RTFS-10k + FaceForensics++ C23 "
                  "+ DF40 SimSwap + FFHQ face swaps + Unsplash portraits (built on Kaggle by Notebook 00)",
    "image_size": IMG, "jpeg_quality": JPEG_Q, "seed": SEED,
    "face_crop": f"YuNet, square box max(w,h) x {MARGIN}, face centre at {CY_POS} of height, min face {MIN_FACE}px; "
                 "aligned / pre-cropped sources: centre square + resize (face must be detected)",
    "secondary_counts": {c: int(counts.get(c, 0)) for c in ["AI_Generated", "Deepfake", "Natural"]},
    "secondary_by_source": {f"{l}/{s}": int(n) for (l, s), n in man.groupby(["label", "source_dataset"]).size().items()},
    "by_generator_family": {f"{l}/{g}": int(n) for (l, g), n in man.groupby(["label", "generator_family"]).size().items()},
    "new_duplicates_dropped": int(dup.sum()), "inputs_missing": MISSING,
    "licences": {"thesis-dataset-v2": "see v2 build_summary.json", "SFHQ-T2I": "MIT", "SD v1.4 faces": "CC0",
                 "StyleGAN3 faces": "CC BY-NC-SA 4.0", "RTFS-10k": "CC BY-SA 4.0",
                 "FaceForensics++ C23 faces": "CC BY-NC-SA 4.0 (FF++ terms of use apply)", "DF40 SimSwap": "CC0",
                 "FFHQ face swaps": "MIT", "Unsplash portraits": "Apache-2.0"},
    "notes": ["Secondary data only: no Primary image is included.",
              "Split by group_id: frames of one video (real and fake) and FFHQ swaps with their FFHQ target share a group.",
              "generator_family: GAN / diffusion / faceswap / reenactment / real_photo / real_video."]}
log(json.dumps(summary["secondary_counts"]), "\n", json.dumps(summary["by_generator_family"], indent=1))
''')

code(r'''
# CELL 8 - FRAMING AUDIT (zoom / face position must not reveal the source) + SAMPLE FIGURE
import matplotlib; import matplotlib.pyplot as plt
def measure(rel):
    bgr = cv2.imread(str(OUT / rel))
    box = detect_largest(bgr) if bgr is not None else None
    if box is None:
        return rel, np.nan, np.nan
    x, y, w, h = box
    return rel, max(w, h) / bgr.shape[0], (y + h / 2) / bgr.shape[0]
aud = pd.concat([d.sample(min(len(d), 200), random_state=0) for _, d in man.groupby("source_dataset")])
m = {r: (f, c) for r, f, c in pmap(measure, list(aud.new_path), 16)}
aud = aud.assign(face_frac=[m[r][0] for r in aud.new_path], face_cy=[m[r][1] for r in aud.new_path])
tab = aud.groupby(["label", "source_dataset"]).agg(n=("face_frac", "size"), detected=("face_frac", "count"),
                                                    face_frac_median=("face_frac", "median"),
                                                    face_cy_median=("face_cy", "median")).round(3)
tab.to_csv(OUT / "framing_audit.csv")
print(tab.to_string())
spread = float(tab.face_frac_median.max() - tab.face_frac_median.min())
summary["framing_audit"] = {"face_frac_median_range": round(spread, 3),
                            "per_source": {s: float(v) for (_, s), v in tab.face_frac_median.items()}}
if spread > 0.15:
    print(f"WARNING: face size differs by {spread:.2f} between sources - check framing_audit.csv")

order = list(tab.index.get_level_values(1))
fig, ax = plt.subplots(figsize=(13, 4))
ax.boxplot([aud[aud.source_dataset == s].face_frac.dropna() for s in order])
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order)
ax.set_ylabel("face size / image size (YuNet)"); ax.set_title(f"Framing audit per source ({NAME})")
plt.xticks(rotation=45, ha="right", fontsize=7); plt.tight_layout()
plt.savefig(OUT / "framing_audit.png", dpi=110); plt.show()

srcs = list(man.source_dataset.unique())
fig, ax = plt.subplots(len(srcs), 6, figsize=(12, 2.0 * len(srcs)))
for r, s in enumerate(srcs):
    d = man[man.source_dataset == s]
    d = d.sample(6, random_state=1, replace=len(d) < 6)
    for a, row in zip(ax[r], d.itertuples()):
        a.imshow(Image.open(OUT / row.new_path)); a.axis("off")
    ax[r][0].set_title(f"{d.label.iloc[0]} / {s}", fontsize=7, loc="left")
plt.tight_layout(); plt.savefig(OUT / "v4_samples.png", dpi=70); plt.show()

summary["runtime_min"] = round((time.time() - T0) / 60, 1)
json.dump(summary, open(OUT / "build_summary.json", "w"), indent=2)
print(f"\nNOTEBOOK 00 (v4, {RUN_MODE}) COMPLETE in {summary['runtime_min']} min -> {OUT}")
if TEST:
    print("TRIAL run OK. For the real dataset: set RUN_MODE = 'FULL' in CELL 1 and Save Version again.")
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).parent / "thesis-notebook-v4-00-build-dataset-v4.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("written", out)
