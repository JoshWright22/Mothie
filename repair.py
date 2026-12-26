"""One-shot edit transfer on CodeXGLUE's small Java refinement split."""
from collections import defaultdict
import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
import torch

from search import index
from web import setup

DATA = ('https://huggingface.co/datasets/google/code_x_glue_cc_code_refinement/'
        'resolve/07ab797a018d0d5c448b56eb26b5e11aa5ad7659/small/')
METHODS = ('nearest', 'transfer', 'context', 'consensus')


def load(split):
    with urlopen(DATA + split + '-00000-of-00001.parquet', timeout=90) as response:
        table = pq.read_table(io.BytesIO(response.read()), columns=['buggy', 'fixed'])
    return [(tuple(a.split()), b.strip()) for a, b in zip(
        table['buggy'].to_pylist(), table['fixed'].to_pylist(), strict=True)]


def common(a, b):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i
    return min(len(a), len(b))


def edit(source, target):
    target = tuple(target.split())
    start = common(source, target)
    tail = common(source[start:][::-1], target[start:][::-1])
    end = len(source)-tail
    return (source[start:end], target[start:len(target)-tail],
            source[:start][::-1][:6], source[end:end+6])


def grams(row):
    return [' '.join(row[i:i+k]) for k in (1, 2, 3) for i in range(len(row)-k+1)]


def propose(row, neighbors, scores, train, edits, *, features=False):
    first = train[neighbors[0]][1]
    votes = defaultdict(float)
    details = {}
    best = [-1., -1.]
    guesses = [first, first]
    positions = defaultdict(list)
    for i, token in enumerate(row):
        positions[token].append(i)
    for neighbor, score in zip(neighbors, scores):
        old, new, left, right = edits[neighbor]
        if old == new:
            continue
        if old:
            starts = positions[old[0]]
        elif right:
            starts = positions[right[0]]
        else:
            starts = [len(row)]
        for start in starts:
            stop = start+len(old)
            if row[start:stop] != old:
                continue
            a = common(left, row[max(0, start-6):start][::-1])
            b = common(right, row[stop:stop+6])
            if not old and not a and not b:
                continue
            candidate = ' '.join(row[:start] + new + row[stop:])
            locality = (a+b+min(a,b)*2)/24
            quality = score + 0.5*locality
            for k, value in enumerate((score, quality)):
                if value > best[k]:
                    guesses[k], best[k] = candidate, value
            votes[candidate] += quality**8
            if features:
                info = [quality, score, a, b, len(old), len(new), start / len(row),
                        len(set(new)-set(row)), int(old == ()), int(new == ())]
                if candidate not in details or quality > details[candidate][0]:
                    details[candidate] = info
    if features:
        if not votes:
            return {first: [0.] * 11}
        return {k: [votes[k]] + details[k] for k in sorted(votes, key=votes.get, reverse=True)[:12]}
    return dict(zip(METHODS, [first, *guesses, max(votes, key=votes.get) if votes else first]))


def learned_choices(batch, ranker):
    model, mu, sd = ranker
    with torch.inference_mode():
        x = torch.tensor([list(options.values()) + [[0.]*11]*(12-len(options))
                          for options in batch], device='cuda')
        x[:, :, 0] = x[:, :, 0].clamp_min(1e-15).log()
        logits = model(((x-mu)/sd).clamp(-8, 8))
        sizes = torch.tensor([len(options) for options in batch], device='cuda')
        logits.masked_fill_(torch.arange(12, device='cuda') >= sizes[:, None], -torch.inf)
        return [list(options)[i] for options, i in zip(batch, logits.argmax(1).tolist())]


def load_ranker():
    from climb import Ranker
    state = torch.load('repair-ranker.pt', weights_only=True, map_location='cpu')
    model = Ranker(*state['config'])
    model.load_state_dict(state['weights'])
    return model.cuda().eval(), state['mu'].cuda(), state['sd'].cuda()


def evaluate(train, split, selected=None, ranker=None):
    rows = load(split)
    print(split, len(rows), flush=True)
    known = {x for x, _ in train}
    edits = [edit(x, y) for x, y in train]
    q, docs = index([grams(x) for x, _ in train], [grams(x) for x, _ in rows])
    methods = METHODS if selected is None else list(dict.fromkeys(['nearest', selected]))
    if ranker:
        methods = ['consensus', 'learned']
    counts = {m: 0 for m in methods}
    clean = counts.copy()
    unique = wins = losses = 0
    for start in range(0, len(rows), 128):
        sim = torch.from_numpy((q[start:start+128] @ docs).toarray()).cuda()
        scores, ids = sim.topk(48)
        neighbors_batch = list(zip(ids.tolist(), scores.tolist()))
        if ranker:
            candidates = [propose(rows[start+i][0], ids_, vals, train, edits, features=True)
                          for i, (ids_, vals) in enumerate(neighbors_batch)]
            ranked = learned_choices(candidates, ranker)
        for i, (neighbors, values) in enumerate(neighbors_batch):
            row, gold = rows[start+i]
            if ranker:
                predictions = dict(consensus=next(iter(candidates[i])), learned=ranked[i])
            else:
                predictions = propose(row, neighbors, values, train, edits)
            unique += int(row not in known)
            for method in methods:
                if predictions[method] == gold:
                    counts[method] += 1
                    clean[method] += int(row not in known)
            if selected:
                wins += int(predictions[selected] == gold and predictions[methods[0]] != gold)
                losses += int(predictions[selected] != gold and predictions[methods[0]] == gold)
    result = dict(n=len(rows), correct=counts, novel_n=unique, novel_correct=clean)
    if selected:
        result.update(wins=wins, losses=losses)
    print(result, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--test', action='store_true')
    mode.add_argument('--repair', help='One space-tokenized, anonymized Java method')
    parser.add_argument('--ranker', action='store_true')
    args = parser.parse_args()
    setup()
    train = load('train')
    ranker = load_ranker() if args.ranker else None
    if args.repair:
        row = tuple(args.repair.split())
        q, docs = index([grams(x) for x, _ in train], [grams(row)])
        scores, ids = torch.from_numpy((q @ docs).toarray()).cuda().topk(48)
        edits = [edit(x, y) for x, y in train]
        options = propose(row, ids[0].tolist(), scores[0].tolist(), train, edits, features=args.ranker)
        print(learned_choices([options], ranker)[0] if ranker else options['consensus'])
        raise SystemExit
    if ranker:
        split = 'test' if args.test else 'validation'
        result = evaluate(train, split, 'learned', ranker)
        if args.test:
            Path('ranker-results.json').write_text(json.dumps(result, indent=2)+'\n')
        raise SystemExit
    dev = evaluate(train, 'validation')
    selected = max(dev['correct'], key=dev['correct'].get)
    if args.test:
        result = evaluate(train, 'test', selected)
        Path('repair-results.json').write_text(json.dumps(
            dict(validation=dev, selected=selected, test=result), indent=2)+'\n')
