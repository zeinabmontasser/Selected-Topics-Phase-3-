"""Pneumonia classifier — serving entry point (Docker).

Usage:
    python serve.py /data/some_xray.dcm [/data/other.dcm ...]
    python serve.py /data            # every .dcm file in a folder

For each DICOM it validates the input, applies exactly the training preprocessing
(resize -> quality check/fix -> input variant), scores with the champion model from
mlops/model_registry.json and prints one JSON line. Every result is also appended to
logs/prediction_log.jsonl (the monitoring log).
"""
import os, sys, json, time, glob
from datetime import datetime, timezone

import numpy as np
import cv2
import pydicom

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import keras  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG = json.load(open(os.path.join(ROOT, 'mlops', 'config.json')))
REGISTRY = json.load(open(os.path.join(ROOT, 'mlops', 'model_registry.json')))
CHAMPION = next(m for m in REGISTRY['models'] if m['stage'] == 'champion')
MODEL_PATH = os.path.join(ROOT, 'models', CHAMPION['artifact'])
THRESHOLD = float(CHAMPION['threshold'])
VARIANT = CHAMPION['input']
VERSION = CHAMPION['version']
LOG_PATH = os.path.join(ROOT, 'logs', 'prediction_log.jsonl')
IMG_SIZE = int(CONFIG['image_size'])
CLASS_NAMES = ['No pneumonia', 'Pneumonia']

Q = CONFIG['quality_fix']
SHARP_MED, SHARP_SD = Q['sharpness_ref']
NOISE_MED, NOISE_SD = Q['noise_ref']


# ---------------- preprocessing (identical to the training notebook) ----------------
def load_base(path):
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    if getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2') == 'MONOCHROME1':
        img = img.max() - img
    img -= img.min()
    img = (img / (img.max() + 1e-6) * 255.0).astype(np.uint8)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA), ds


NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def estimate_noise(img):
    h, w = img.shape
    s = np.abs(cv2.filter2D(img.astype(np.float32), -1, NOISE_KERNEL)[1:-1, 1:-1]).sum()
    return s * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2))


def quality_metrics(img):
    p1, p99 = np.percentile(img, (1, 99))
    return dict(brightness=float(img.mean()), contrast=float(img.std()), range_p1_p99=float(p99 - p1),
                log_sharpness=float(np.log1p(cv2.Laplacian(img, cv2.CV_64F).var())), noise=float(estimate_noise(img)))


def quality_flags(q):
    return {'too_dark': q['brightness'] < Q['dark_mean'], 'too_bright': q['brightness'] > Q['bright_mean'],
            'low_contrast': q['range_p1_p99'] < Q['low_range'],
            'blurry': (q['log_sharpness'] - SHARP_MED) / SHARP_SD < -Q['robust_z'],
            'noisy': (q['noise'] - NOISE_MED) / NOISE_SD > Q['robust_z']}


def gamma_correct(img, gamma):
    lut = (np.clip((np.arange(256) / 255.0) ** gamma, 0, 1) * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def auto_gamma(img, lo, hi):
    m = np.clip(img.mean() / 255.0, 0.01, 0.99)
    return gamma_correct(img, float(np.clip(np.log(0.45) / np.log(m), lo, hi)))


def contrast_stretch(img):
    p1, p99 = np.percentile(img, (1, 99))
    return np.clip((img.astype(np.float32) - p1) / max(p99 - p1, 1.0) * 255, 0, 255).astype(np.uint8)


def unsharp(img, sigma, amount):
    return cv2.addWeighted(img, 1 + amount, cv2.GaussianBlur(img, (0, 0), sigma), -amount, 0)


def nlm(img):
    return cv2.fastNlMeansDenoising(img, None, h=7, templateWindowSize=5, searchWindowSize=15)


FIX_ORDER = ['noisy', 'too_dark', 'too_bright', 'low_contrast', 'blurry']
FIXES = {
    1: {'noisy': nlm, 'too_dark': lambda im: auto_gamma(im, 0.40, 0.95),
        'too_bright': lambda im: auto_gamma(im, 1.05, 2.50), 'low_contrast': contrast_stretch,
        'blurry': lambda im: unsharp(im, 2.0, 1.0)},
    2: {'noisy': lambda im: cv2.medianBlur(im, 3), 'too_dark': cv2.equalizeHist, 'too_bright': cv2.equalizeHist,
        'low_contrast': cv2.equalizeHist, 'blurry': lambda im: unsharp(im, 1.0, 1.5)}}


def quality_fix(img):
    flags = quality_flags(quality_metrics(img))
    before, rounds = dict(flags), 0
    for r in range(1, int(Q['max_rounds']) + 1):
        if not any(flags.values()):
            break
        used = []
        for f in FIX_ORDER:
            fn = FIXES[r][f]
            if flags[f] and fn not in used:
                img = fn(img)
                used.append(fn)
        rounds += 1
        flags = quality_flags(quality_metrics(img))
    return img, before, rounds, any(flags.values())


def make_variant(img, name):
    if name in ('fixed', 'raw'):
        return img
    if name == 'histeq':
        return cv2.equalizeHist(img)
    if name == 'clahe':
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    raise ValueError(f'input variant {name} is not supported by this server')


# ---------------- validation ----------------
def validate(ds, img):
    errors, warnings = [], []
    if img.ndim != 2:
        errors.append('pixel data is not a 2-D image')
    elif img.std() < 1:
        errors.append('image is constant (blank)')
    body = str(getattr(ds, 'BodyPartExamined', '') or '').upper()
    if body and 'CHEST' not in body:
        errors.append(f'body part is {body}, not CHEST')
    view = str(getattr(ds, 'ViewPosition', '') or '').upper()
    if view not in ('AP', 'PA'):
        warnings.append(f'view position "{view}" was not seen in training (AP/PA only)')
    if str(getattr(ds, 'Modality', '') or '') not in ('CR', 'DX'):
        warnings.append('modality is not a radiograph (CR/DX)')
    return errors, warnings, view


# ---------------- prediction ----------------
print(f'Loading {CHAMPION["name"]} ({VERSION}) ...', file=sys.stderr)
MODEL = keras.models.load_model(MODEL_PATH, compile=False)


def predict_xray(path):
    t0 = time.perf_counter()
    rec = {'time_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'file': os.path.basename(path),
           'model_version': VERSION, 'threshold': THRESHOLD}
    try:
        img, ds = load_base(path)
        errors, warnings, view = validate(ds, img)
    except Exception as e:
        errors, warnings, view = [f'unreadable DICOM: {type(e).__name__}'], [], None
    rec.update(view=view, errors=errors, warnings=warnings)
    if errors:
        rec.update(status='rejected', probability=None, prediction=None)
    else:
        if VARIANT != 'raw':
            img, flags, rounds, still = quality_fix(img)
            rec.update(quality_flags=[k for k, v in flags.items() if v], fix_rounds=rounds)
            if still:
                warnings.append('image quality still flagged after fixing')
        x = make_variant(img, VARIANT).astype(np.float32)[None, ..., None]
        p = float(np.asarray(MODEL(x, training=False)).ravel()[0])
        rec.update(status='ok', probability=round(p, 4), prediction=CLASS_NAMES[int(p >= THRESHOLD)])
    rec['latency_ms'] = round(1000 * (time.perf_counter() - t0), 1)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    return rec


def main(args):
    if not args or args[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    paths = []
    for a in args:
        paths += sorted(glob.glob(os.path.join(a, '*.dcm'))) if os.path.isdir(a) else [a]
    for p in paths:
        print(json.dumps(predict_xray(p)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
