# thesis_models.py - shared model / training / evaluation code for Notebook 02 and Notebook 03.
# Written into each notebook's output folder so the exact code used is archived with the results.
import os, time, json, math, gc
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import (f1_score, accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score, roc_curve, log_loss)

CLASSES = ["AI_Generated", "Deepfake", "Natural"]
IMG = 224

# =====================================================================  data
def load_images(paths, loader, workers=8):
    """Decode every image once into a uint8 array (N,224,224,3) kept in RAM."""
    X = np.empty((len(paths), IMG, IMG, 3), np.uint8)
    def f(i):
        X[i] = loader(paths[i])
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(f, range(len(paths)), chunksize=64))
    return X


# Training-only image-quality augmentation, applied per image on the CPU (OpenCV) before the model.
# Purpose: stop the models from relying on dataset-specific capture/compression cues (domain-gap fix "C").
AUG_CFG = {
    "random_resized_crop": {"p": 0.5, "area": [0.70, 1.0], "aspect": [0.85, 1.18]},
    "jpeg_recompress":     {"p": 0.5, "quality": [45, 95]},
    "down_up_resize":      {"p": 0.3, "factor": [0.35, 0.9]},
    "gaussian_blur":       {"p": 0.25, "sigma": [0.3, 1.5]},
    "gaussian_noise":      {"p": 0.15, "std": [2.0, 8.0]},
    "colour_jitter":       {"p": 0.4, "saturation": [0.7, 1.3], "hue_shift_deg": [-8, 8]},
}


def quality_augment(img, rng, cfg=AUG_CFG):
    """One uint8 RGB (224,224,3) image -> augmented uint8 image (same size)."""
    import cv2
    out = img
    H, W = out.shape[:2]
    c = cfg["random_resized_crop"]
    if rng.random() < c["p"]:
        area = rng.uniform(*c["area"]) * H * W
        ar = math.exp(rng.uniform(math.log(c["aspect"][0]), math.log(c["aspect"][1])))
        w = int(min(W, round(math.sqrt(area * ar)))); h = int(min(H, round(math.sqrt(area / ar))))
        x0 = int(rng.integers(0, W - w + 1)); y0 = int(rng.integers(0, H - h + 1))
        out = cv2.resize(out[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_LINEAR)
    c = cfg["colour_jitter"]
    if rng.random() < c["p"]:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(*c["hue_shift_deg"]) / 2.0) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(*c["saturation"]), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    c = cfg["down_up_resize"]
    if rng.random() < c["p"]:
        f = rng.uniform(*c["factor"])
        small = cv2.resize(out, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    c = cfg["gaussian_blur"]
    if rng.random() < c["p"]:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(*c["sigma"]))
    c = cfg["gaussian_noise"]
    if rng.random() < c["p"]:
        out = np.clip(out.astype(np.float32) + rng.normal(0, rng.uniform(*c["std"]), out.shape), 0, 255).astype(np.uint8)
    c = cfg["jpeg_recompress"]
    if rng.random() < c["p"]:
        ok, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(c["quality"][0], c["quality"][1] + 1))])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(out)


class ArrayData(keras.utils.PyDataset):
    """Batches from the in-RAM array. Shuffles every epoch when shuffle=True.
    augment (default = shuffle, i.e. training data only) applies quality_augment per image."""
    def __init__(self, X, y, idx, batch=64, shuffle=False, seed=42, augment=None, **kw):
        super().__init__(**kw)
        self.X, self.y, self.b, self.shuffle = X, y, batch, shuffle
        self.augment = shuffle if augment is None else augment
        self.seed, self.epoch = seed, 0
        self.idx = np.array(idx)
        self.rng = np.random.default_rng(seed)
        if shuffle:
            self.rng.shuffle(self.idx)

    def __len__(self):
        # Training (shuffle=True) drops the last partial batch: an uneven final batch split across
        # MirroredStrategy replicas (e.g. 10 vs 9) crashes gradient all-reduce. Reshuffled each epoch,
        # so no image is permanently skipped. Evaluation keeps every image.
        if self.shuffle and len(self.idx) >= self.b:
            return len(self.idx) // self.b
        return math.ceil(len(self.idx) / self.b)

    def __getitem__(self, i):
        b = self.idx[i * self.b:(i + 1) * self.b]
        xb = self.X[b]
        if self.augment:
            r = np.random.default_rng([self.seed, self.epoch, i])   # per-batch RNG: thread-safe + reproducible
            xb = np.stack([quality_augment(im, r) for im in xb])
        return xb.astype("float32"), self.y[b]

    def on_epoch_end(self):
        self.epoch += 1
        if self.shuffle:
            self.rng.shuffle(self.idx)


# =====================================================================  layers
class Preprocess(layers.Layer):
    """Model-specific input scaling inside the graph (input = RGB 0..255)."""
    def __init__(self, mode="none", **kw):
        kw.pop("dtype", None)
        super().__init__(dtype="float32", **kw)
        self.mode = mode

    def call(self, x):
        x = tf.cast(x, "float32")
        if self.mode == "tf":
            return x / 127.5 - 1.0
        if self.mode == "caffe":
            return x[..., ::-1] - tf.constant([103.939, 116.779, 123.68])
        if self.mode == "torch":
            return (x / 255.0 - tf.constant([0.485, 0.456, 0.406])) / tf.constant([0.229, 0.224, 0.225])
        return x


def augmenter():
    """Training-only augmentation (inactive at inference)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal", dtype="float32"),
        layers.RandomRotation(0.05, dtype="float32"),
        layers.RandomTranslation(0.08, 0.08, dtype="float32"),
        layers.RandomZoom(0.15, dtype="float32"),
        layers.RandomBrightness(0.15, dtype="float32"),
        layers.RandomContrast(0.15, dtype="float32"),
    ], name="augment")


def _dct_kernels():
    k = np.zeros((8, 8, 1, 64), np.float32)
    for u in range(8):
        for v in range(8):
            cu = math.sqrt(1 / 8) if u == 0 else math.sqrt(2 / 8)
            cv = math.sqrt(1 / 8) if v == 0 else math.sqrt(2 / 8)
            for x in range(8):
                for y in range(8):
                    k[x, y, 0, u * 8 + v] = cu * cv * math.cos((2 * x + 1) * u * math.pi / 16) * \
                                             math.cos((2 * y + 1) * v * math.pi / 16)
    return k


def _haar_kernels():
    a = 0.5
    ll = [[a, a], [a, a]]; lh = [[a, a], [-a, -a]]; hl = [[a, -a], [a, -a]]; hh = [[a, -a], [-a, a]]
    return np.stack([ll, lh, hl, hh], -1).astype(np.float32)[:, :, None, :]   # (2,2,1,4)


class FrequencyTransform(layers.Layer):
    """Fixed (non-trainable) frequency representation computed on the GPU.
    DCT: 8x8 block DCT of luminance -> (28,28,64) log|coef|  (JPEG-grid coefficients)
    FFT: log-magnitude 2-D spectrum of luminance, centred, 2x avg-pooled -> (112,112,1)
    DWT: 1-level Haar wavelet of each RGB channel -> (112,112,12) sub-bands (LL,LH,HL,HH)"""
    def __init__(self, mode="DCT", **kw):
        kw.pop("dtype", None)
        super().__init__(dtype="float32", trainable=False, **kw)
        self.mode = mode
        self.dct = tf.constant(_dct_kernels())
        self.haar = tf.constant(_haar_kernels())

    def call(self, x):
        x = tf.cast(x, "float32")
        gray = tf.reduce_sum(x * tf.constant([0.299, 0.587, 0.114]), -1, keepdims=True)
        if self.mode == "DCT":
            c = tf.nn.conv2d(gray - 128.0, self.dct, strides=8, padding="VALID")
            return tf.math.log1p(tf.abs(c))
        if self.mode == "FFT":
            g = tf.cast(tf.squeeze(gray, -1) / 255.0, tf.complex64)
            mag = tf.math.log1p(tf.abs(tf.signal.fft2d(g)))
            mag = tf.roll(mag, shift=[IMG // 2, IMG // 2], axis=[1, 2])[..., None]
            return tf.nn.avg_pool2d(mag, 2, 2, "VALID")
        if self.mode == "DWT":
            x3 = x / 255.0
            return tf.concat([tf.nn.conv2d(x3[..., c:c + 1], self.haar, strides=2, padding="VALID")
                              for c in range(3)], -1)
        raise ValueError(self.mode)


SRM_KERNELS = np.stack([
    np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], np.float32) / 4,
    np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12,
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2,
], -1)[:, :, None, :]                                                    # (5,5,1,3) - same filters as NB01


class SRMResidual(layers.Layer):
    """Fixed SRM high-pass noise residuals of luminance (0..255 scale, same as NB01),
    truncated to [-T, T] and scaled to [-1, 1] -> (224,224,3)."""
    def __init__(self, T=3.0, **kw):
        kw.pop("dtype", None)
        super().__init__(dtype="float32", trainable=False, **kw)
        self.T = T
        self.k = tf.constant(SRM_KERNELS)

    def call(self, x):
        x = tf.cast(x, "float32")
        gray = tf.reduce_sum(x * tf.constant([0.299, 0.587, 0.114]), -1, keepdims=True)
        r = tf.nn.conv2d(gray, self.k, strides=1, padding="SAME")
        return tf.clip_by_value(r, -self.T, self.T) / self.T


# =====================================================================  models
SPECS = {  # name: (keras.applications constructor, input scaling, weight class)
    "Xception":         ("Xception",         "tf",    "heavyweight"),
    "ResNet50":         ("ResNet50",         "caffe", "heavyweight"),
    "DenseNet121":      ("DenseNet121",      "torch", "mid-weight"),
    "EfficientNetB0":   ("EfficientNetB0",   "none",  "lightweight"),   # rescaling built in
    "MobileNetV3Small": ("MobileNetV3Small", "none",  "lightweight"),   # include_preprocessing=True
}


def make_backbone(name, alpha=1.0, weights="imagenet"):
    fn = getattr(keras.applications, SPECS[name][0])
    kw = dict(include_top=False, weights=weights, input_shape=(IMG, IMG, 3))
    if name.startswith("MobileNetV3"):
        kw.update(alpha=alpha, include_preprocessing=True)
    return fn(**kw)


def build_pretrained(name, dropout=0.3, weights="imagenet"):
    """Backbone (frozen at start) -> GAP -> Dropout -> Dense(3). Returns (model, base, cam_model)."""
    base = make_backbone(name, weights=weights)
    base.trainable = False
    inp = keras.Input((IMG, IMG, 3), name="image")
    x = augmenter()(inp)
    x = Preprocess(SPECS[name][1], name="preprocess")(x)
    fmap = base(x, training=False)
    h = layers.GlobalAveragePooling2D(name="gap")(fmap)
    h = layers.Dropout(dropout)(h)
    out = layers.Dense(3, activation="softmax", dtype="float32", name="pred")(h)
    model = keras.Model(inp, out, name=name)
    return model, base, keras.Model(inp, [fmap, out])


def _small_cnn(f, prefix="freq", width=32, first_stride=1, n_blocks=3):
    """Lightweight stream CNN: BN -> Conv3x3 -> n x (SeparableConv stride 2 + BN + ReLU)."""
    x = layers.BatchNormalization(name=f"{prefix}_bn_in")(f)
    x = layers.Conv2D(width, 3, strides=first_stride, padding="same", activation="relu", name=f"{prefix}_conv0")(x)
    widths = [width * 2, width * 4, width * 4, width * 4][:n_blocks]
    for i, w in enumerate(widths):
        x = layers.SeparableConv2D(w, 3, strides=2, padding="same", name=f"{prefix}_sep{i}")(x)
        x = layers.BatchNormalization(name=f"{prefix}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{prefix}_relu{i}")(x)
    return x


def _freq_cnn(f, width=32):
    return _small_cnn(f, "freq", width)


def build_hybrid(variant, freq_mode="DCT", backbone="MobileNetV3Small", alpha=0.75, dim=128,
                 dropout=0.3, weights="imagenet"):
    """variant: 'spatial' | 'frequency' | 'concat' | 'adaptive' | 'adaptive_srm'.
    adaptive:     g = sigmoid(W[s;f]);  fused = g*s + (1-g)*f                (2 streams, per-feature weighting)
    adaptive_srm: w = softmax over streams of W2 relu(W1[s;f;r]);  fused = w_s*s + w_f*f + w_r*r
                  (3 streams: spatial CNN, frequency, SRM noise residual; weights sum to 1 per feature)
    Returns (model, base_or_None, cam_model_or_None, gate_model_or_None)."""
    inp = keras.Input((IMG, IMG, 3), name="image")
    xa = augmenter()(inp)
    base = fmap = s = f = r = g = None
    if variant in ("spatial", "concat", "adaptive", "adaptive_srm"):
        base = make_backbone(backbone, alpha=alpha, weights=weights)
        base.trainable = False
        xs = Preprocess(SPECS[backbone][1], name="preprocess")(xa)
        fmap = base(xs, training=False)
        s = layers.GlobalAveragePooling2D(name="spatial_gap")(fmap)
        s = layers.Dense(dim, activation="relu", name="spatial_proj")(s)
    if variant in ("frequency", "concat", "adaptive", "adaptive_srm"):
        fr = FrequencyTransform(freq_mode, name="freq_transform")(xa)
        fm = _freq_cnn(fr)
        f = layers.GlobalAveragePooling2D(name="freq_gap")(fm)
        f = layers.Dense(dim, activation="relu", name="freq_proj")(f)
    if variant == "adaptive_srm":
        rr = SRMResidual(name="srm_residual")(xa)
        rm = _small_cnn(rr, "res", width=16, first_stride=2, n_blocks=4)    # 224 -> 112 -> 56 -> 28 -> 14 -> 7
        r = layers.GlobalAveragePooling2D(name="res_gap")(rm)
        r = layers.Dense(dim, activation="relu", name="res_proj")(r)
    if variant == "spatial":
        h = s
    elif variant == "frequency":
        h = f
    elif variant == "concat":
        h = layers.Dense(dim, activation="relu", name="fusion")(layers.Concatenate()([s, f]))
    elif variant == "adaptive":
        g = layers.Dense(dim, activation="sigmoid", name="fusion_gate")(layers.Concatenate()([s, f]))
        one_minus_g = layers.Lambda(lambda t: 1.0 - t, name="one_minus_gate")(g)
        h = layers.Add(name="adaptive_fusion")([layers.Multiply()([g, s]), layers.Multiply()([one_minus_g, f])])
    elif variant == "adaptive_srm":
        z = layers.Dense(32, activation="relu", name="fusion_gate_hidden")(layers.Concatenate()([s, f, r]))
        z = layers.Reshape((dim, 3))(layers.Dense(dim * 3, name="fusion_gate_logits")(z))
        g = layers.Softmax(axis=-1, dtype="float32", name="fusion_gate")(z)              # (B, dim, 3)
        st = layers.Lambda(lambda t: tf.cast(tf.stack(t, -1), "float32"), name="stack_streams")([s, f, r])
        h = layers.Lambda(lambda t: tf.reduce_sum(t[0] * t[1], -1), name="adaptive_fusion")([g, st])
    else:
        raise ValueError(variant)
    h = layers.Dropout(dropout)(h)
    out = layers.Dense(3, activation="softmax", dtype="float32", name="pred")(h)
    model = keras.Model(inp, out, name=f"hybrid_{variant}")
    cam = keras.Model(inp, [fmap, out]) if fmap is not None else None
    gate = keras.Model(inp, g) if g is not None else None
    return model, base, cam, gate


def unfreeze(base, frac):
    """Make the top `frac` of backbone layers trainable (BatchNorm stays frozen)."""
    if base is None:
        return
    base.trainable = True
    n = len(base.layers)
    cut = int(round(n * (1 - frac)))
    for i, l in enumerate(base.layers):
        l.trainable = (i >= cut) and not isinstance(l, layers.BatchNormalization)


def n_params(model):
    tr = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    return {"total_params": int(model.count_params()), "trainable_params_now": tr}


# =====================================================================  training
class Monitor(keras.callbacks.Callback):
    """Per-epoch validation macro-F1 / loss / accuracy, best-weights keeping, early stopping, time guard."""
    def __init__(self, val_data=None, y_val=None, patience=3, deadline=None, monitor=True):
        super().__init__()
        self.val_data, self.y_val, self.patience, self.deadline = val_data, y_val, patience, deadline
        self.do_es = monitor
        self.best, self.best_w, self.best_epoch, self.wait = -1.0, None, None, 0
        self.timed_out = False

    def on_train_batch_end(self, batch, logs=None):
        if self.deadline and time.time() > self.deadline:
            self.model.stop_training = True
            self.timed_out = True

    def on_epoch_end(self, epoch, logs=None):
        if self.val_data is None or self.timed_out:
            return
        p = self.model.predict(self.val_data, verbose=0)
        pred = p.argmax(1)
        logs["val_macro_f1"] = float(f1_score(self.y_val, pred, average="macro"))
        logs["val_accuracy"] = float(accuracy_score(self.y_val, pred))
        logs["val_loss"] = float(log_loss(self.y_val, np.clip(p, 1e-7, 1), labels=[0, 1, 2]))
        if logs["val_macro_f1"] > self.best:
            self.best, self.best_epoch, self.wait = logs["val_macro_f1"], epoch + 1, 0
            self.best_w = self.model.get_weights()
        else:
            self.wait += 1
            if self.do_es and self.wait >= self.patience:
                self.model.stop_training = True


def fit_two_stage(model, base, strategy, train_data, val_data=None, y_val=None,
                  lr_head=1e-3, lr_ft=1e-4, unfreeze_frac=1.0, head_epochs=2, ft_epochs=8,
                  patience=3, deadline=None, early_stop=True, verbose=2):
    """Stage 1: backbone frozen, train head.  Stage 2: unfreeze top `unfreeze_frac`, fine-tune.
    With validation data, the weights of the best epoch (val macro-F1) are restored at the end."""
    rows, t0 = [], time.time()
    mon = Monitor(val_data, y_val, patience, deadline, monitor=early_stop)
    ep = 0
    for stage, epochs, lr in [("head", head_epochs, lr_head), ("finetune", ft_epochs, lr_ft)]:
        if epochs <= 0 or mon.timed_out:
            continue
        if stage == "finetune":
            unfreeze(base, unfreeze_frac)
            mon.wait = 0
        with strategy.scope():
            model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                          metrics=["accuracy"])
        te = time.time()
        h = model.fit(train_data, epochs=ep + epochs, initial_epoch=ep, callbacks=[mon], verbose=verbose)
        n_done = len(h.history.get("loss", []))
        for i in range(n_done):
            rows.append({"epoch": ep + i + 1, "stage": stage, "lr": lr,
                         **{k: float(v[i]) for k, v in h.history.items() if i < len(v)}})
        if n_done:
            rows[-1]["stage_minutes"] = round((time.time() - te) / 60, 2)
        ep += n_done
        if mon.timed_out:
            break
    if mon.best_w is not None:
        model.set_weights(mon.best_w)
    hist = pd.DataFrame(rows)
    info = {"epochs_run": ep, "best_epoch": mon.best_epoch, "best_val_macro_f1": None if mon.best < 0 else mon.best,
            "train_minutes": round((time.time() - t0) / 60, 2), "timed_out": mon.timed_out}
    return hist, info


# =====================================================================  evaluation
def metrics_from_probs(y, prob):
    pred = prob.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    m = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
         "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
         "macro_f1": float(f1_score(y, pred, average="macro")),
         "weighted_f1": float(f1_score(y, pred, average="weighted")),
         "log_loss": float(log_loss(y, np.clip(prob, 1e-7, 1), labels=[0, 1, 2])),
         "per_class": {CLASSES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                    "support": int(s[i])} for i in range(3)},
         "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}
    try:
        m["roc_auc_ovr_macro"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    except Exception:
        m["roc_auc_ovr_macro"] = None
    return m


def group_report(meta, y, prob, by=("label", "source_dataset")):
    """Per-subgroup recall (every source has one true class) + share of predictions per class.
    meta: DataFrame aligned with y/prob (e.g. split rows of the test set)."""
    pred = prob.argmax(1)
    d = meta[list(by)].reset_index(drop=True).assign(correct=(pred == y), pred=pred)
    out = d.groupby(list(by)).agg(n=("correct", "size"), recall=("correct", "mean"))
    for i, c in enumerate(CLASSES):
        out[f"pred_{c}"] = d.assign(p=(d.pred == i)).groupby(list(by)).p.mean()
    return out.reset_index()


def predict(model, X, idx, batch=64):
    return model.predict(ArrayData(X, np.zeros(len(X), np.int32), idx, batch), verbose=0)


def measure_speed(model, X, n=256):
    x = X[:n].astype("float32")
    model.predict(x[:64], verbose=0)
    t = time.time(); model.predict(x, batch_size=64, verbose=0)
    thr = (time.time() - t) / len(x) * 1000
    fn = tf.function(lambda a: model(a, training=False))
    fn(x[:1])
    ts = []
    for i in range(min(30, len(x))):
        t = time.time(); _ = fn(x[i:i + 1]).numpy(); ts.append(time.time() - t)
    return {"ms_per_img_batch64": round(thr, 3), "latency_ms_batch1": round(float(np.median(ts)) * 1000, 2)}


# =====================================================================  explainability
def gradcam(cam_model, img_uint8, class_idx=None):
    """Grad-CAM on the backbone's last feature map. Returns (heatmap 224x224 in [0,1], class, probs)."""
    import cv2
    x = tf.convert_to_tensor(img_uint8[None].astype("float32"))
    with tf.GradientTape() as tape:
        tape.watch(x)
        fmap, pred = cam_model(x, training=False)
        c = int(tf.argmax(pred[0])) if class_idx is None else int(class_idx)
        score = pred[:, c]
    grads = tf.cast(tape.gradient(score, fmap), "float32")
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(tf.cast(fmap, "float32") * w[:, None, None, :], -1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cv2.resize(cam, (IMG, IMG)), c, pred[0].numpy()


# =====================================================================  plots
def plot_history(hist, path, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for k, (a, b) in enumerate([("loss", "val_loss"), ("accuracy", "val_accuracy"), (None, "val_macro_f1")]):
        if a and a in hist: ax[k].plot(hist.epoch, hist[a], "o-", label="train")
        if b in hist: ax[k].plot(hist.epoch, hist[b], "o-", label="validation")
        ax[k].set_title(b.replace("val_", "")); ax[k].set_xlabel("epoch"); ax[k].legend()
        ft = hist[hist.stage == "finetune"].epoch
        if len(ft): ax[k].axvline(ft.min() - 0.5, ls="--", c="gray", lw=0.8)
    plt.suptitle(title); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_cm(cm, path, title):
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES, rotation=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_roc(y, prob, path, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4))
    for c in range(3):
        if len(np.unique(y == c)) < 2: continue
        fpr, tpr, _ = roc_curve(y == c, prob[:, c])
        ax.plot(fpr, tpr, label=f"{CLASSES[c]} (AUC {roc_auc_score(y == c, prob[:, c]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def free_memory():
    keras.backend.clear_session()
    gc.collect()
