import os, sys, json, csv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.sentiment_analyzer import SentimentAnalyzer

def normalize_label(l):
    if l is None:
        return 'unknown'
    return str(l).strip().lower()


def compute_metrics(y_true, y_pred):
    labels = sorted(list(set(y_true) | set(y_pred)))
    if None in labels:
        labels = [l for l in labels if l is not None]
    lab_idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    cm = [[0]*n for _ in range(n)]
    for t,p in zip(y_true,y_pred):
        if t not in lab_idx or p not in lab_idx:
            continue
        cm[lab_idx[t]][lab_idx[p]] += 1
    per_class = {}
    total_correct = 0
    total = len(y_true)
    for i,lab in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n) if r!=i)
        fn = sum(cm[i][c] for c in range(n) if c!=i)
        prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
        rec = tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
        per_class[lab] = {'precision': prec, 'recall': rec, 'f1': f1, 'support': sum(cm[i])}
        total_correct += tp
    accuracy = total_correct/total if total>0 else 0.0
    macro_f1 = sum(pc['f1'] for pc in per_class.values())/(len(per_class) or 1)
    return {'labels': labels, 'confusion_matrix': cm, 'per_class': per_class, 'accuracy': accuracy, 'macro_f1': macro_f1}


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--labels', required=True)
    p.add_argument('--text-field', default='translated_text')
    p.add_argument('--label-field', default='sentiment_gold')
    p.add_argument('--output', default='reports/eval_no_rule.json')
    args=p.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    items=[]
    # read CSV/JSONL
    if args.labels.lower().endswith('.csv') or args.labels.lower().endswith('.csv.csv'):
        with open(args.labels, 'r', encoding='utf-8', newline='') as f:
            r=csv.DictReader(f)
            for row in r:
                text = row.get(args.text_field)
                label = row.get(args.label_field)
                if not text:
                    continue
                items.append({'text': text, 'label': label, 'raw': row})
    else:
        with open(args.labels, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj=json.loads(line)
                except Exception:
                    continue
                text = obj.get(args.text_field)
                label = obj.get(args.label_field)
                if not text:
                    continue
                items.append({'text': text, 'label': label, 'raw': obj})

    analyzer = SentimentAnalyzer()
    y_true=[]
    y_pred=[]
    failures=[]
    for it in items:
        text=it['text']
        true = normalize_label(it.get('label') or 'unknown')
        vader = analyzer.analyze_with_vader(text)
        tb = analyzer.analyze_with_textblob(text)
        tr = analyzer.analyze_with_transformer(text)
        overall = vader['compound']*0.4 + tb['polarity']*0.3 + tr.get('score',0)*0.3
        if overall>0.3:
            pred='positive'
        elif overall<-0.3:
            pred='negative'
        else:
            pred='neutral'
        pred = normalize_label(pred)
        y_true.append(true)
        y_pred.append(pred)
        if pred!=true:
            failures.append({'text': text, 'true': true, 'pred': pred, 'raw': it.get('raw')})

    metrics = compute_metrics(y_true, y_pred)
    report={'n_examples': len(items), 'metrics': metrics, 'sample_failures': failures[:20]}
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print('Saved report to', args.output)
    print('Accuracy', metrics['accuracy'])
    print('Macro F1', metrics['macro_f1'])

if __name__=='__main__':
    main()
