"""Bounded repair ranker search. Only uses CodeXGLUE training examples."""
import hashlib
import json
from pathlib import Path

from scipy.stats import binomtest
import torch
from torch import nn
from torch.nn import functional as F

from repair import edit, grams, load, propose
from search import index
from web import setup


class Ranker(nn.Module):
    def __init__(self, width, experts):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(11, width), nn.GELU(), nn.Linear(width, 1))
        self.experts = experts
        if experts:
            self.router = nn.Linear(11, experts)
            self.up = nn.Parameter(torch.randn(experts, 11, width) * 0.2)
            self.down = nn.Parameter(torch.randn(experts, width, 1) * 0.2)

    def forward(self, x):
        out = self.shared(x).squeeze(-1)
        if not self.experts:
            return out
        # One shared path and one routed expert per candidate. The gate
        # probability lets gradients reach the router without dense expert calls.
        flat = x.flatten(0, 1)
        gates, ids = self.router(flat).softmax(-1).max(-1)
        hidden = F.gelu(torch.bmm(flat[:, None], self.up[ids]))
        extra = torch.bmm(hidden, self.down[ids]).flatten()
        return out + (gates*extra).view_as(out)


def examples():
    rows = load('train')
    # Group exact duplicates before the deterministic partition.
    rows = list(dict(rows).items())
    rows.sort(key=lambda pair: hashlib.sha256(' '.join(pair[0]).encode()).digest())
    bank, queries = rows[:24000], rows[24000:]
    edits = [edit(x, y) for x, y in bank]
    q, docs = index([grams(x) for x, _ in bank], [grams(x) for x, _ in queries])
    data, labels, lengths = [], [], []
    for start in range(0, len(queries), 128):
        sim = torch.from_numpy((q[start:start+128] @ docs).toarray()).cuda()
        scores, ids = sim.topk(48)
        for i, (neighbors, values) in enumerate(zip(ids.tolist(), scores.tolist())):
            row, gold = queries[start+i]
            options = propose(row, neighbors, values, bank, edits, features=True)
            labels.append(list(options).index(gold) if gold in options else -1)
            lengths.append(len(options))
            data.append(list(options.values()) + [[0.]*11]*(12-len(options)))
        if start % 4096 == 0:
            print('Candidate sets', start, '/', len(queries), flush=True)
    mask = torch.arange(12, device='cuda') < torch.tensor(lengths, device='cuda')[:, None]
    x = torch.tensor(data, device='cuda')
    x[:, :, 0] = x[:, :, 0].clamp_min(1e-15).log()
    stats = x[:10000][mask[:10000]]
    mu, sd = stats.mean(0), stats.std(0).clamp_min(1e-5)
    x = ((x-mu)/sd).clamp(-8, 8)
    return x, mask, torch.tensor(labels, device='cuda'), mu, sd


def run():
    setup()
    x, mask, labels, mu, sd = examples()
    train_ids = torch.where((labels[:10000] >= 0) & (mask[:10000].sum(1) > 1))[0]
    dev = slice(10000, 15000)
    check = slice(15000, None)
    print('Trainable rows', len(train_ids), flush=True)
    report = dict(bank=24000, training=10000, trainable=len(train_ids), validation=5000,
                  confirmation=len(labels[check]), candidates={})
    best = int((labels[dev] == 0).sum())
    report['baseline_validation'] = best
    selected = None
    configs = {}
    for width, experts in [(16, 0), (32, 0), (16, 4), (16, 8)]:
        name = f'width{width}_experts{experts}'
        configs[name] = (width, experts)
        models, counts = [], []
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            model = Ranker(width, experts).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.004, fused=True)
            for _ in range(240):
                ids = train_ids[torch.randint(len(train_ids), (128,), device='cuda')]
                logits = model(x[ids]).masked_fill(~mask[ids], -torch.inf)
                loss = F.cross_entropy(logits, labels[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                pred = model(x[dev]).masked_fill(~mask[dev], -torch.inf).argmax(1)
                counts.append(int((pred == labels[dev]).sum()))
            models.append(model)
        params = sum(p.numel() for p in model.parameters())
        report['candidates'][name] = dict(parameters=params, validation_correct=counts)
        print(name, params, counts, flush=True)
        # Select on mean across seeds. Confirm with the predeclared first seed.
        if sum(counts)/3 > best:
            selected = name, models[0]
            best = sum(counts)/3
    report['selected'] = selected[0] if selected else 'consensus'
    if selected:
        with torch.no_grad():
            pred = selected[1](x[check]).masked_fill(~mask[check], -torch.inf).argmax(1)
        baseline, hit = labels[check] == 0, labels[check] == pred
        wins, losses = int((hit & ~baseline).sum()), int((baseline & ~hit).sum())
        p = float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.
        report['check'] = dict(baseline=int(baseline.sum()), correct=int(hit.sum()),
                               wins=wins, losses=losses, paired_p=p, passed=wins>losses and p<0.05)
        if report['check']['passed']:
            target = Path('repair-ranker.pt')
            torch.save(dict(config=configs[selected[0]], weights=selected[1].cpu().state_dict(),
                            mu=mu.cpu(), sd=sd.cpu()), target.with_suffix('.tmp'))
            target.with_suffix('.tmp').replace(target)
    print(report, flush=True)
    Path('climb-results.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    run()
