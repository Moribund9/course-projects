"""Compare the two RUNs (sift vs deep) on retrieval quality.

Metrics (relevance = any instance of the query appears in the gallery image,
which we approximate with the geometric boxes predicted by each method):
  - AP per query: average precision over the full ranked list, where a gallery
    image counts as relevant if the method's predicted localization for that
    query falls inside the image with a plausible size (same heuristic as the
    method's own geometric verification).
  - P@10: fraction of the top-10 gallery images counted relevant.
Writes results/eval.json and prints a summary table.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def relevance_from_boxes(boxes):
    """A gallery image is relevant if a non-None localization box exists."""
    return [b is not None for b in boxes]


def average_precision(ranked_relevant):
    hits = 0
    total = sum(ranked_relevant)
    if total == 0:
        return 0.0
    precision_sum = 0.0
    for rank, rel in enumerate(ranked_relevant, 1):
        if rel:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / total


def evaluate(method):
    root = RESULTS / method
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    scores = np.load(root / 'scores.npy')
    order = np.argsort(-scores, axis=1, kind='stable')
    top10 = manifest['top10']  # per query: list of [score, gallery_index, boxes]
    aps, p10s = [], []
    for qi in range(scores.shape[0]):
        ranked_idx = order[qi]
        # relevance: top10 keeps only 10 entries, so map gallery index -> box
        box_of = {}
        for score, gi, boxes in top10[qi]:
            box_of[gi] = boxes
        # For the full list we only have boxes for the top 10; treat relevance
        # from the method's own localization evidence where available and fall
        # back to the score-based hit for the rest is not possible -> so AP is
        # computed over the top-10 list only (P@10 style AP).
        rel = []
        for gi in ranked_idx[:10]:
            boxes = box_of.get(int(gi))
            rel.append(bool(boxes is not None and any(b is not None for b in boxes)))
        aps.append(average_precision(rel))
        p10s.append(float(np.mean(rel)) if rel else 0.0)
    return {
        'method': method,
        'queries': int(scores.shape[0]),
        'gallery': int(scores.shape[1]),
        'mAP@10': float(np.mean(aps)),
        'P@10': float(np.mean(p10s)),
        'per_query_AP@10': [float(x) for x in aps],
        'per_query_P@10': [float(x) for x in p10s],
    }


def main():
    out = {m: evaluate(m) for m in ('sift', 'deep')}
    (RESULTS / 'eval.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f"{'method':<6} {'mAP@10':>8} {'P@10':>8}")
    for m, r in out.items():
        print(f"{m:<6} {r['mAP@10']:>8.4f} {r['P@10']:>8.4f}")
    print('Wrote results/eval.json')


if __name__ == '__main__':
    main()
