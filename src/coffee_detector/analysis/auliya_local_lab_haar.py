"""Capacity-matched class relabeling on frozen Auliya RGB proposals."""

from __future__ import annotations

import numpy as np
import cv2
from scipy.optimize import minimize
from scipy.special import logsumexp


TARGET = (5, 6, 11)
MAX_RESIDUAL = np.log(4.)
RIDGE = .04


def local_features(bgr, mask):
    """Return RGB control and Lab/Haar treatment of identical length."""
    if mask.shape != bgr.shape[:2] or not mask.any():
        return None
    h, w = mask.shape
    scale = min(1., 192 / max(h, w))
    if scale < 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    h, w = mask.shape
    if min(h, w) < 12 or mask.sum() < 64:
        return None
    rgb = bgr[..., ::-1].astype(np.float32) / 255.
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255., cv2.COLOR_BGR2LAB)
    depth = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.
    dx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3) / 8
    dy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3) / 8
    grad = np.hypot(dx, dy)
    bands = []
    for s in (1, 2):
        smooth = cv2.blur(lum, (2 * s + 1, 2 * s + 1), borderType=cv2.BORDER_REFLECT_101)
        pad = cv2.copyMakeBorder(smooth, s, s, s, s, cv2.BORDER_REFLECT_101)
        gx = pad[s:-s, 2 * s:] - pad[s:-s, :-2 * s]
        gy = pad[2 * s:, s:-s] - pad[:-2 * s, s:-s]
        bands.append(np.hypot(gx, gy))
    haar = np.mean(bands, axis=0)
    same_support = mask & (depth > 4)
    # Largest wavelet footprint reaches four native/rescaled pixels.
    if same_support.sum() < 64:
        return None
    median_l = float(np.median(lab[..., 0][same_support]))
    yy, xx = np.indices((h, w))
    rim = depth <= max(6., .12 * min(h, w))
    control, fusion = [], []
    for vertical in (yy < h / 2, yy >= h / 2):
        for horizontal in (xx < w / 2, xx >= w / 2):
            for band in (rim, ~rim):
                ok = vertical & horizontal & band & same_support
                if ok.sum() < 16:
                    control.extend([0.] * 11)
                    fusion.extend([0.] * 11)
                    continue
                values = rgb[ok]
                common = [1., *values.mean(0), *values.std(0)]
                iqr = np.quantile(values, .75, axis=0) - np.quantile(values, .25, axis=0)
                chroma = np.quantile(lab[..., 1:][ok], .75, axis=0) - np.quantile(lab[..., 1:][ok], .25, axis=0)
                control.extend([*common, *iqr, float(np.quantile(grad[ok], .75))])
                fusion.extend([*common, (float(np.median(lab[..., 0][ok])) - median_l) / 100.,
                               *(chroma / 100.), float(np.quantile(haar[ok], .75))])
    if not any(control[::11]):
        return None
    return np.asarray(control), np.asarray(fusion)


def fit_reader(x, offset, labels, weights):
    """Learn bounded logit residuals; offsets and scaling are B-only."""
    x, offset = np.asarray(x, float), np.asarray(offset, float)
    y = np.asarray([TARGET.index(int(v)) for v in labels])
    w = np.asarray(weights, float)
    if x.ndim != 2 or offset.shape != (len(x), len(TARGET)) or set(y) != set(range(len(TARGET))):
        raise ValueError('Three-class B support required')
    if w.shape != (len(x),) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('Invalid training weights')
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    xx = np.c_[(x - mean) / scale, np.ones(len(x))]
    shape = (xx.shape[1], len(TARGET))
    w /= w.sum()

    def objective(flat):
        a = flat.reshape(shape)
        raw = np.tanh((xx @ a) / MAX_RESIDUAL)
        logits = offset + MAX_RESIDUAL * raw
        denom = logsumexp(logits, axis=1)
        loss = np.sum(w * (denom - logits[np.arange(len(x)), y])) + RIDGE * np.square(a).sum() / 2
        grad = np.exp(logits - denom[:, None])
        grad[np.arange(len(x)), y] -= 1
        jac = xx.T @ (grad * w[:, None] * (1 - raw**2)) + RIDGE * a
        return loss, jac.ravel()

    result = minimize(objective, np.zeros(np.prod(shape)), method='L-BFGS-B', jac=True,
                      options={'maxiter': 300, 'ftol': 1e-10})
    if not result.success:
        raise RuntimeError(f'B reader fit failed: {result.message}')
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=result.x.reshape(shape).tolist(),
                parameters=int(np.prod(shape)), iterations=int(result.nit))


def corrected_class(reader, features, offset, native):
    z = (np.asarray(features) - reader['mean']) / reader['scale']
    raw = np.r_[z, 1.] @ np.asarray(reader['weights'])
    if not raw.any():
        return native
    adjusted = offset + MAX_RESIDUAL * np.tanh(raw / MAX_RESIDUAL)
    if adjusted[TARGET.index(native)] >= adjusted.max():
        return native
    return TARGET[int(adjusted.argmax())]


def relabel(classes, groups, reader=None, mode='rgb'):
    """No rows, coordinates, masks, or scores are changed."""
    labels = np.asarray(classes, dtype=np.int64).copy()
    if reader is None:
        return labels
    for group in groups:
        i = group['rows'][0]
        if not group['usable'] or labels[i] not in TARGET:
            continue
        old = int(labels[i])
        new = corrected_class(reader, group[mode], group['offset'], old)
        if old == new:
            continue
        rivals = [j for j in group['rows'][1:] if labels[j] == new]
        if len(rivals) > 1:
            raise ValueError('Nonunique same-box rival')
        labels[i] = new
        if rivals:
            labels[rivals[0]] = old
    return labels
