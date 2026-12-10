#!/usr/bin/env python3
"""
Simple evaluation script for sentiment predictions.
Usage:
  python scripts/evaluate.py --labels data/labels.jsonl --text-field review_text --label-field sentiment_label --output reports/eval_report.json

Supports JSONL (one JSON per line) or CSV with headers.
Attempts to import the project's `sentiment_analyzer` (same code used by the app).
If unavailable, predictions will be 'UNKNOWN'.
"""
import argparse
import sys
import os
import json
import csv
from collections import defaultdict, Counter

# Ensure project root and backend are on path so we can import sentiment_analyzer like the app does
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Try to import sentiment_analyzer similarly to backend/app.py
sentiment_analyzer = None
try:
    # backend package may not exist; try direct import
    from sentiment_analyzer import sentiment_analyzer as sa
    sentiment_analyzer = sa
except Exception:
    try:
        # try importing from backend module path
        from backend.sentiment_analyzer import sentiment_analyzer as sa2
        sentiment_analyzer = sa2
    except Exception:
        sentiment_analyzer = None


def read_labels(path, text_field='review_text', label_field='sentiment_label'):
    items = []
    if path.lower().endswith('.json') or path.lower().endswith('.jsonl'):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = obj.get(text_field) if isinstance(obj, dict) else None
                label = obj.get(label_field) if isinstance(obj, dict) else None
                if text is None:
                    continue
                items.append({'text': text, 'label': label, 'raw': obj})
    else:
        # Try CSV
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row.get(text_field)
                label = row.get(label_field)
                if not text:
                    continue
                items.append({'text': text, 'label': label, 'raw': row})
    return items


def predict_text(text):
    # Use sentiment_analyzer if available
    if sentiment_analyzer:
        try:
            res = sentiment_analyzer.comprehensive_analysis(text)
            lab = res.get('sentiment_label') or res.get('sentiment') or 'UNKNOWN'
            return lab
        except Exception:
            return 'UNKNOWN'
    else:
        return 'UNKNOWN'


def normalize_label(l):
    if l is None:
        return 'unknown'
    try:
        s = str(l)
    except Exception:
        return 'unknown'
    return s.strip().lower()


def compute_metrics(y_true, y_pred):
    labels = sorted(list(set(y_true) | set(y_pred)))
    if None in labels:
        labels = [l for l in labels if l is not None]
    # build confusion
    lab_idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        if t not in lab_idx or p not in lab_idx:
            # handle unknown labels
            continue
        cm[lab_idx[t]][lab_idx[p]] += 1

    per_class = {}
    total_correct = 0
    total = len(y_true)
    for i, lab in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n) if r != i)
        fn = sum(cm[i][c] for c in range(n) if c != i)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[lab] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': sum(cm[i])}
        total_correct += tp

    accuracy = total_correct / total if total > 0 else 0.0
    macro_f1 = sum(pc['f1'] for pc in per_class.values()) / (len(per_class) or 1)

    return {'labels': labels, 'confusion_matrix': cm, 'per_class': per_class, 'accuracy': accuracy, 'macro_f1': macro_f1}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--labels', required=True, help='Path to labelled file (JSONL or CSV)')
    p.add_argument('--text-field', default='review_text')
    p.add_argument('--label-field', default='sentiment_label')
    p.add_argument('--output', default='reports/eval_report.json')
    p.add_argument('--max-fail', type=int, default=10)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    items = read_labels(args.labels, args.text_field, args.label_field)
    if not items:
        print('No labelled items found in', args.labels)
        sys.exit(1)

    y_true = []
    y_pred = []
    failures = []

    for it in items:
        text = it['text']
        true = it.get('label') or 'UNKNOWN'
        pred = predict_text(text)
        norm_true = normalize_label(true)
        norm_pred = normalize_label(pred)
        y_true.append(norm_true)
        y_pred.append(norm_pred)
        if norm_pred != norm_true:
            failures.append({'text': text, 'true': norm_true, 'pred': norm_pred, 'raw': it.get('raw')})

    metrics = compute_metrics(y_true, y_pred)

    report = {
        'n_examples': len(items),
        'metrics': metrics,
        'sample_failures': failures[: args.max_fail]
    }

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print('Evaluation complete. Examples:', len(items))
    print('Accuracy:', metrics['accuracy'])
    print('Macro F1:', metrics['macro_f1'])
    print('Per-class F1:')
    for lab, pc in metrics['per_class'].items():
        print(f"  {lab}: f1={pc['f1']:.3f}, prec={pc['precision']:.3f}, rec={pc['recall']:.3f}, support={pc['support']}")
    print('\nSaved report to', args.output)


if __name__ == '__main__':
    main()
