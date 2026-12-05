"""Fixed-label classification metrics and image-group paired resampling.
Groups are resampled as intact source clusters, with image-count denominators.
Intervals condition on the observed restoration fits.
"""

import numpy as np

METRICS = ("accuracy", "precision_macro", "recall_macro", "macro_f1")


def confusion_by_group(truth, prediction, group_ids, n_classes, n_groups):
    y = np.asarray(truth, dtype=int)
    p = np.asarray(prediction, dtype=int)
    g = np.asarray(group_ids, dtype=int)
    assert y.shape == p.shape == g.shape and y.ndim == 1 and len(y) > 0
    assert (
        (y >= 0) & (y < n_classes) & (p >= 0) & (p < n_classes) & (g >= 0) & (g < n_groups)
    ).all()
    return np.bincount(
        g * n_classes * n_classes + y * n_classes + p, minlength=n_groups * n_classes * n_classes
    ).reshape(n_groups, n_classes, n_classes)


def metrics_from_confusion(counts):
    cm = np.asarray(counts, dtype=np.float64)
    assert (
        cm.ndim >= 2 and cm.shape[-1] == cm.shape[-2] and np.isfinite(cm).all() and (cm >= 0).all()
    )
    support = cm.sum(-1)
    predicted = cm.sum(-2)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    total = cm.sum(axis=(-2, -1))
    assert (total > 0).all()
    divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    precision = divide(tp, predicted)
    recall = divide(tp, support)
    f1 = divide(2 * tp, support + predicted)
    return (
        np.stack((tp.sum(-1) / total, precision.mean(-1), recall.mean(-1), f1.mean(-1)), axis=-1),
        f1,
    )


def group_draws(n_groups, n_resamples, seed):
    assert n_groups > 1 and n_resamples > 0
    return np.random.default_rng(seed).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=n_resamples
    )


def resampled_metrics(group_counts, draws):
    cm = np.asarray(group_counts)
    weights = np.asarray(draws)
    assert cm.ndim == 3 and weights.ndim == 2 and cm.shape[0] == weights.shape[1]
    sampled = (weights.astype(float) @ cm.reshape(cm.shape[0], -1).astype(float)).reshape(
        weights.shape[0], cm.shape[-2], cm.shape[-1]
    )
    return metrics_from_confusion(sampled)


def interval(values, confidence=0.95):
    values = np.asarray(values)
    assert np.isfinite(values).all() and values.shape[0] > 1 and 0 < confidence < 1
    return np.quantile(values, [(1 - confidence) / 2, 1 - (1 - confidence) / 2], axis=0)
