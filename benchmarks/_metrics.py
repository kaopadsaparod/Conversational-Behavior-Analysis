"""Shared binary classification metrics for DCE benchmark scripts."""

from __future__ import annotations

from typing import Any, Dict, List


def compute_binary_metrics(preds: List[bool], gts: List[bool]) -> Dict[str, Any]:
    """Compute TP, FP, TN, FN, precision, recall, F1, and accuracy."""
    tp = sum(1 for p, g in zip(preds, gts) if p and g)
    fp = sum(1 for p, g in zip(preds, gts) if p and not g)
    tn = sum(1 for p, g in zip(preds, gts) if not p and not g)
    fn = sum(1 for p, g in zip(preds, gts) if not p and g)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    acc = (tp + tn) / max(len(gts), 1)
    return {
        "n": len(gts),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
    }
