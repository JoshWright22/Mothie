"""Full-pool Python function retrieval using CodeSearchNet's documentation pairs."""
import argparse
from collections import Counter
import io
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch

from web import setup

DATA = ('https://huggingface.co/datasets/code-search-net/code_search_net/resolve/'
        'bd0cf261e357a3eb5c8fba490d23ec1a1cd59555/python/')
BOUNDARY = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|_+')
STOP = set('a an the for from to with or of as it self in if by this is be and on that are not will def return returns none true false'.split())


def tokens(parts):
    return [word.lower() for part in parts for word in BOUNDARY.split(part)
            if len(word) > 1 and word.lower() not in STOP]


def corpus(split):
    with urlopen(DATA + split + '-00000-of-00001.parquet', timeout=90) as response:
        data = pq.read_table(io.BytesIO(response.read()), columns=[
            'func_code_tokens', 'func_documentation_tokens', 'func_name'])
    code, names, queries = [], [], []
    for batch in data.to_batches(max_chunksize=512):
        for row in batch.to_pylist():
            # Ignore strings and comments. Never execute corpus code.
            code.append([s for s in row['func_code_tokens'] if s.isidentifier()])
            names.append(row['func_name'].split('.')[-1])
            queries.append(re.findall(r'[a-zA-Z0-9_]+', ' '.join(row['func_documentation_tokens'])))
    return code, names, queries


def index(docs, queries):
    freq = Counter(t for doc in docs for t in set(doc))
    vocab = {t: i for i, t in enumerate(sorted(freq))}
    idf = np.array([math.log((len(docs)+1)/(freq[t]+1)) for t in vocab], np.float32)

    def encode(rows):
        indices, values, offsets = [], [], [0]
        for row in rows:
            for i, n in sorted(Counter(vocab[t] for t in row if t in vocab).items()):
                indices.append(i)
                values.append((1+math.log(n))*idf[i])
            offsets.append(len(indices))
        mat = sp.csr_matrix((np.array(values, np.float32), indices, offsets),
                            shape=(len(rows), len(vocab)))
        norms = np.sqrt(mat.multiply(mat).sum(1).A1).clip(min=1e-6)
        return mat.multiply((1/norms)[:, None]).tocsr()

    return encode(queries), encode(docs).T.tocsr()


def similarity(pair, start, stop):
    q, d = pair
    return torch.from_numpy((q[start:stop] @ d).toarray()).cuda()


def metrics(scores, targets, harmonic):
    truth = scores.gather(1, targets[:, None])
    better = (scores > truth).sum(1)
    equal = (scores == truth).sum(1)
    # Expected metrics under a uniform tie break, independent of row order.
    rr = (harmonic[better+equal]-harmonic[better])/equal
    top = (1-better).clamp(min=0)/equal
    ten = (10-better).clamp(min=0).minimum(equal)/equal
    return torch.stack([rr, top, ten], dim=1).cpu()


def evaluate(split, weights):
    code, names, queries = corpus(split)
    n = len(code)
    print(split, n, 'pairs', flush=True)
    raw = index([[t.lower() for t in doc] for doc in code],
                [[t.lower() for t in doc] for doc in queries])
    q = [tokens(row) for row in queries]
    body = index([tokens(row) for row in code], q)
    name = index([tokens([s]) for s in names], q)
    harmonic = torch.zeros(n+1, dtype=torch.float64, device='cuda')
    harmonic[1:] = torch.arange(1, n+1, dtype=torch.float64, device='cuda').reciprocal().cumsum(0)
    totals = {key: [] for key in ['raw', *weights]}
    for start in range(0, n, 128):
        stop = min(n, start+128)
        ids = torch.arange(start, stop, device='cuda')
        totals['raw'].append(metrics(similarity(raw, start, stop), ids, harmonic))
        b = similarity(body, start, stop)
        f = similarity(name, start, stop)
        for weight in weights:
            totals[weight].append(metrics(b+weight*f, ids, harmonic))
    summary = {}
    for key, batches in totals.items():
        values = torch.cat(batches)
        if key == 'raw':
            baseline = values
        delta = values[:, 0]-baseline[:, 0]
        summary[str(key)] = dict(zip(('mrr','top1','top10'), values.mean(0).tolist()))
        summary[str(key)]['paired_se'] = delta.std().item()/math.sqrt(n)
    print(summary, flush=True)
    return dict(n=n, metrics=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    setup()
    dev = evaluate('validation', [0, 0.25, 0.5, 1, 2, 4])
    selected = max(dev['metrics'], key=lambda k: dev['metrics'][k]['mrr'])
    print('Selected', selected)
    if args.test and selected != 'raw':
        test = evaluate('test', [float(selected)])
        Path('search-results.json').write_text(json.dumps(
            dict(validation=dev, selected=selected, test=test), indent=2)+'\n')
