"""Strict corpus contract for the encoder. No network, no inferred negatives."""
import json
from collections import Counter
from pathlib import Path
from build_dataset import checked, partition, windows

LABELS = ('sponsor', 'selfpromo', 'organic')
SPLITS = ('train', 'val', 'test')


def load_manifest(path, *, fixture=False, seed='bili-sponsor-v1'):
    records = []
    groups, bvids, parts = {}, {}, set()
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cues, labels = checked(r)
            p = r['provenance']
            group = r.get('group_key')
            if not isinstance(group, str) or not group.strip():
                raise ValueError('A stable uploader group_key is required for every part')
            if p.get('usage') != 'training-and-evaluation':
                raise ValueError('Explicit training-and-evaluation authorization is required')
            if p.get('kind') != ('synthetic-fixture' if fixture else 'real'):
                raise ValueError('Fixture and genuine corpus cannot be mixed')
            for field in ('caption_training_permission', 'annotation_training_permission'):
                if not isinstance(p.get(field), str) or not p[field].strip():
                    raise ValueError('Record separate caption and annotation training permission: ' + field)
            # The caller records actual authority; the validator cannot create rights.
            key = (r['bvid'], str(r['cid']))
            if key in parts:
                raise ValueError('Duplicate video part')
            parts.add(key)
            split = r.get('split') or partition(group, seed)
            if split not in SPLITS:
                raise ValueError('Invalid split')
            if groups.setdefault(group, split) != split:
                raise ValueError('Uploader group crosses splits')
            if bvids.setdefault(r['bvid'], (group, split)) != (group, split):
                raise ValueError('Video parts disagree about uploader or split')
            records.append(dict(r, cues=cues, labels=labels, split=split))
    if not records:
        raise ValueError('Empty manifest')
    return records


def supervised_windows(records):
    by_split = {s: [] for s in SPLITS}
    for record in records:
        # Strict temporal mask: every instant of a supervised window must be
        # covered by one reviewed class. No unknown/mixed boundary labels.
        for row in windows(record, purity=1-1e-9, strict_cues=True):
            by_split[row['split']].append(dict(row, group_key=record['group_key']))
    for split, rows in by_split.items():
        if len({r['group_key'] for r in rows}) < 2 or len({r['bvid'] for r in rows}) < 2:
            raise ValueError(split + ': need at least two independently grouped videos with usable labels')
        if {r['label'] for r in rows} != set(LABELS):
            raise ValueError(split + ': need reviewed examples of all three classes')
    return by_split


def window_report(rows, probabilities):
    if len(rows) != len(probabilities):
        raise ValueError('Prediction count mismatch')
    matrix = [[0]*3 for _ in LABELS]
    per_video = Counter()
    per_video_correct = Counter()
    per_group = Counter()
    per_group_correct = Counter()
    for row, probs in zip(rows, probabilities):
        i, j = LABELS.index(row['label']), max(range(3), key=probs.__getitem__)
        matrix[i][j] += 1
        per_video[row['bvid']] += 1
        per_video_correct[row['bvid']] += i == j
        per_group[row['group_key']] += 1
        per_group_correct[row['group_key']] += i == j
    classes = {}
    for i, label in enumerate(LABELS):
        ref, pred, tp = sum(matrix[i]), sum(row[i] for row in matrix), matrix[i][i]
        classes[label] = {'support': ref, 'predicted': pred,
                          'precision': tp/pred if pred else None,
                          'recall': tp/ref if ref else None,
                          'f1': 2*tp/(ref+pred) if ref+pred else None}
    return {'windows': len(rows), 'videos': len(per_video), 'uploaders': len(per_group),
            'confusion_true_rows_predicted_columns': matrix, 'classes': classes,
            'macro_f1': sum(c['f1'] for c in classes.values())/3,
            'video_balanced_accuracy': sum(per_video_correct[k]/v for k,v in per_video.items())/len(per_video),
            'uploader_balanced_accuracy': sum(per_group_correct[k]/v for k,v in per_group.items())/len(per_group)}

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--fixture',action='store_true');a=p.parse_args()
    sets=supervised_windows(load_manifest(a.manifest,fixture=a.fixture))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as out:
        for rows in sets.values():
            for row in rows:out.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps({s:{'windows':len(rows),'bvids':len({r['bvid'] for r in rows}),
                        'uploaders':len({r['group_key'] for r in rows})} for s,rows in sets.items()}))

if __name__=='__main__':
    main()
