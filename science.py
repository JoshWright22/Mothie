"""Small, supervised science QA experiment using an in-memory reference library."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.stats import binomtest
import torch
from torch import nn

from benchmark import SOURCES, question
from web import setup

SCIQ = 'allenai/sciq/resolve/2c94ad3e1aafab77146f384e23536f97a4849815/data/'
BOOK = 'allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/additional/'
TASKS = ('ARC-Easy', 'ARC-Challenge')
STOP = set('a an and are as at be by do does for from has have how in is it its of on or that the this to was what when where which who why will with would most following these'.split())
CHECKPOINT = Path('science-small.pt')


def read(source, columns=None):
    with urlopen('https://huggingface.co/datasets/' + source, timeout=60) as response:
        return pq.read_table(io.BytesIO(response.read()), columns=columns).to_pylist()


def load(task, split):
    if task == 'SciQ':
        rng = random.Random(42)
        items = []
        for row in read(SCIQ + split + '-00000-of-00001.parquet'):
            choices = [row['correct_answer']] + [row[f'distractor{i}'] for i in range(1, 4)]
            order = list(range(4))
            rng.shuffle(order)
            items.append(('Question: ' + row['question'] + '\nAnswer:',
                          [choices[i] for i in order], order.index(0)))
        return items
    return [question(task, r) for r in read(SOURCES[task].replace('/test-', f'/{split}-'))]


def words(text, stem=False):
    tokens = re.findall('[a-z0-9]+', text.lower())
    if stem:
        tokens = [re.sub(r'(ies|ing|ed|es|s)$', '', t) if len(t) > 4 else t for t in tokens]
    return set(tokens) - STOP


def lexical(items):
    rows = []
    for prompt, choices, _ in items:
        q = words(prompt.removeprefix('Question: ').removesuffix('\nAnswer:'))
        options = [words(c) for c in choices]
        counts = Counter(w for option in options for w in option)
        for choice, option in zip(choices, options):
            n = max(1, len(option))
            rows.append([math.log1p(len(choice)), len(option), len(q & option)/n,
                         sum(counts[w]-1 for w in option)/n])
    return torch.tensor(rows, device='cuda')


def library(extra):
    passages = [r['support'] for r in read(SCIQ+'train-00000-of-00001.parquet', ['support'])]
    if extra:
        passages += [r['fact1'] for r in read(BOOK+'train-00000-of-00001.parquet', ['fact1'])]
    return list(dict.fromkeys(p.strip() for p in passages if p and p.strip()))


class Index:
    """Sparse TF-IDF retrieval with GPU reduction over question/answer pairs."""
    def __init__(self, docs, stem):
        self.stem = stem
        bags = [words(doc, stem) for doc in docs]
        freq = Counter(w for bag in bags for w in bag)
        self.vocab = {w: i for i, w in enumerate(sorted(freq))}
        self.idf = np.array([math.log((len(docs)+1)/(freq[w]+1)) for w in self.vocab], np.float32)
        self.docs = self.matrix(bags).T.tocsr()

    def matrix(self, bags):
        indices, offsets = [], [0]
        for bag in bags:
            indices.extend(sorted(self.vocab[w] for w in bag if w in self.vocab))
            offsets.append(len(indices))
        data = self.idf[indices]
        mat = sp.csr_matrix((data, indices, offsets), shape=(len(bags), len(self.vocab)))
        norms = np.sqrt(mat.multiply(mat).sum(axis=1).A1).clip(min=1e-6)
        return mat.multiply((1/norms)[:, None]).tocsr()

    def features(self, items):
        batches = []
        for start in range(0, len(items), 128):
            qs, answers, owners = [], [], []
            for prompt, choices, _ in items[start:start+128]:
                q = words(prompt.removeprefix('Question: ').removesuffix('\nAnswer:'), self.stem)
                qs.append(q)
                for c in choices:
                    answers.append(words(c, self.stem) - q)
                    owners.append(len(qs)-1)
            sim = torch.from_numpy((self.matrix(qs+answers) @ self.docs).toarray()).cuda()
            q = sim[:len(qs)][owners]
            a = sim[len(qs):]
            joint = q*a
            best = joint.topk(8).values
            near = a.gather(1, q.topk(10).indices)
            batches.append(torch.stack([best[:, 0], best.mean(1), joint.sum(1),
                                        a.amax(1), near[:, 0], near.mean(1),
                                        near.amax(1), (q.square()*a).sum(1)], dim=1))
        return torch.cat(batches)


def pack(items, x):
    lengths = [len(c) for _, c, _ in items]
    inputs = nn.utils.rnn.pad_sequence(x.split(lengths), batch_first=True)
    mask = torch.arange(inputs.size(1), device='cuda') < torch.tensor(lengths, device='cuda')[:, None]
    labels = torch.tensor([y for _, _, y in items], device='cuda')
    return inputs, mask, labels


def head(width, hidden):
    if hidden:
        return nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1, bias=False))
    return nn.Linear(width, 1, bias=False)


def fit(items, x, hidden, seed=42):
    torch.manual_seed(seed)
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    inputs, mask, labels = pack(items, ((x-mu)/sd).clamp(-8, 8))
    model = head(x.size(1), hidden).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, fused=True)
    for _ in range(100):
        logits = model(inputs).squeeze(-1).masked_fill(~mask, -torch.inf)
        loss = nn.functional.cross_entropy(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return dict(mu=mu.cpu(), sd=sd.cpu(), hidden=hidden, weights=model.cpu().state_dict())


@torch.no_grad()
def predict(items, x, state):
    model = head(x.size(1), state['hidden'])
    model.load_state_dict(state['weights'])
    inputs, mask, _ = pack(items, ((x-state['mu'].cuda())/state['sd'].cuda()).clamp(-8, 8))
    logits = model.cuda()(inputs).squeeze(-1).masked_fill(~mask, -torch.inf)
    return logits.argmax(1)


def correct(items, x, state):
    chosen = predict(items, x, state).tolist()
    return np.array([i == item[2] for i, item in zip(chosen, items, strict=True)])


def comparison(hits, baseline):
    wins = int((hits & ~baseline).sum())
    losses = int((baseline & ~hits).sum())
    p = binomtest(wins, wins+losses).pvalue if wins+losses else 1.
    return dict(correct=int(baseline.sum()), wins=wins, losses=losses, paired_p=p)


def validate(index):
    train_items = sum((load(task, 'train') for task in TASKS), [])
    dev = sum((load(task, 'validation') for task in TASKS), [])
    items = train_items + dev
    boundary = sum(len(choices) for _, choices, _ in train_items)
    base = lexical(items)
    full = torch.cat([base, index.features(items)], 1)
    for name, x in [('control', base), ('retrieval', full)]:
        counts = []
        for seed in (42, 43, 44):
            state = fit(train_items, x[:boundary], True, seed)
            counts.append(int(correct(dev, x[boundary:], state).sum()))
        print(name, counts, 'out of', len(dev), flush=True)


def summarize(hits, control, simple):
    return dict(n=len(hits), correct=int(hits.sum()),
                no_retrieval=comparison(hits, control),
                strongest_match=comparison(hits, simple))


def evaluate(index, states, docs):
    results = {}
    known = {q.strip().casefold() for task in TASKS for split in ('train', 'validation')
             for q, _, _ in load(task, split)}
    passages = set(docs)
    for task in (*TASKS, 'SciQ'):
        items = load(task, 'test')
        base = lexical(items)
        evidence = index.features(items)
        full = torch.cat([base, evidence], 1)
        hits = correct(items, full, states['retrieval'])
        control = correct(items, base, states['control'])
        scores, mask, gold = pack(items, evidence[:, :1])
        simple = (scores.squeeze(2).masked_fill(~mask, -torch.inf).argmax(1) == gold).cpu().numpy()
        # Only audit overlap after predicting. Test supports never enter the index.
        keep = np.array([q.strip().casefold() not in known for q, _, _ in items])
        if task == 'SciQ':
            rows = read(SCIQ+'test-00000-of-00001.parquet', ['support'])
            keep &= np.array([r['support'].strip() not in passages for r in rows])
        results[task] = summarize(hits, control, simple)
        results[task]['excluding_exact_matches'] = summarize(hits[keep], control[keep], simple[keep])
        print(task, results[task], flush=True)
    return results


def train(index):
    items = sum((load(task, 'train') for task in TASKS), [])
    base = lexical(items)
    full = torch.cat([base, index.features(items)], 1)
    return dict(control=fit(items, base, True), retrieval=fit(items, full, True))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--validate', action='store_true')
    parser.add_argument('--output', type=Path)
    mode.add_argument('--ask', nargs='+', metavar='TEXT')
    args = parser.parse_args()
    if args.ask and len(args.ask) < 3:
        parser.error('Provide a question and at least two choices')
    setup()
    docs = library(True)
    index = Index(docs, True)
    fingerprint = hashlib.sha256('\n'.join(docs).encode()).hexdigest()
    print(len(docs), 'passages,', sum(len(d.encode()) for d in docs), 'bytes', flush=True)
    if args.validate:
        return validate(index)
    if args.train:
        states = train(index)
        torch.save(dict(states=states, corpus=fingerprint), CHECKPOINT)
    else:
        saved = torch.load(CHECKPOINT, weights_only=True, map_location='cpu')
        if saved['corpus'] != fingerprint:
            raise ValueError('Unexpected reference library')
        states = saved['states']
    if args.ask:
        prompt, *choices = args.ask
        items = [('Question: ' + prompt + '\nAnswer:', choices, 0)]
        x = torch.cat([lexical(items), index.features(items)], 1)
        print(choices[predict(items, x, states['retrieval']).item()])
    elif args.output or not args.train:
        results = dict(library_sha256=fingerprint, passages=len(docs), test=evaluate(index, states, docs))
        if args.output:
            args.output.write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
