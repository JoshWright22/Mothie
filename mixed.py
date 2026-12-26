"""Extend the same Mothie network on mixed prose and source code."""
import hashlib
import io
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from train import Mothie, loss
from web import documents, fetch, guard, setup, tokens

URL = ('https://huggingface.co/datasets/code-search-net/code_search_net/resolve/'
       'bd0cf261e357a3eb5c8fba490d23ec1a1cd59555/python/train-00000-of-00001.parquet')
SIZE = 521785752
WINDOW = 1024
STEPS = 4000
BASE = 'd53e87a3d689db42ee33c35a7c3df1a598b53ec255f09df69a159be071a870f9'


def python_data(groups=16):
    tail = fetch(SIZE-8, SIZE, URL, SIZE)
    start = SIZE-8-int.from_bytes(tail[:4], 'little')
    meta = pq.read_metadata(io.BytesIO(fetch(start, SIZE, URL, SIZE)))
    end = meta.row_group(groups).column(0).dictionary_page_offset
    data = pq.ParquetFile(io.BytesIO(fetch(0, end, URL, SIZE)), metadata=meta)
    rows = data.read_row_groups(list(range(groups)), columns=['whole_func_string'])
    texts = rows.column(0).to_pylist()
    if groups > 16:
        seen = set(texts[:16000])
        return b'\n\n'.join(t.encode() for t in dict.fromkeys(texts[16000:]) if t not in seen)
    functions = list(dict.fromkeys(texts))
    return [b'\n\n'.join(f.encode() for f in group) for group in
            (functions[:-1000], functions[-1000:-500], functions[-500:])]


@torch.no_grad()
def measure(model, sets, window):
    # Match target bytes exactly, varying only the available prefix.
    results = []
    for data in sets:
        rows = data.unfold(0, WINDOW+1, WINDOW)[:, -window-1:]
        nll = hits = 0
        for batch in rows.split(8):
            logits = model(batch[:, :-1])[:, -64:].flatten(0, 1)
            labels = batch[:, -64:].flatten()
            nll += F.cross_entropy(logits, labels, reduction='sum')
            hits += (logits.argmax(1) == labels).sum()
        total = len(rows)*64
        results.append(dict(bytes=total, bpb=nll.item()/total/math.log(2), accuracy=hits.item()/total))
    return results


def run():
    setup()
    if hashlib.sha256(Path('web.pt').read_bytes()).hexdigest() != BASE:
        raise ValueError('Expected the original v0.2.0 web.pt')
    seed = torch.load('web.pt', map_location='cpu', weights_only=True)
    cfg = dict(seed['config'], context=WINDOW)
    weights = seed['weights']
    weights['positions.weight'] = weights['positions.weight'].repeat(WINDOW//128, 1)
    model = Mothie(**cfg).cuda()
    model.load_state_dict(weights)
    corpora = (documents(), python_data())
    print('Bytes per split', [[len(d) for d in c] for c in corpora])
    train, dev, test = [[tokens(c[i]) for c in corpora] for i in range(3)]
    windows = [data.unfold(0, WINDOW+1, 1) for data in train]
    report = dict(order=['prose', 'python'], baseline=measure(model, test, 128), validation={})
    print(report, flush=True)
    best = math.inf
    opt = torch.optim.AdamW(model.parameters(), fused=True, betas=(0.9, 0.95))

    def save(net, step, score):
        target = Path('mothie.pt' if score is not None else 'interrupted.pt')
        state = {k: v.half().cpu() for k, v in net.state_dict().items()}
        torch.save(dict(config=cfg, weights=state, step=step, dev_bpb=score), target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)

    for step in range(1, STEPS+1):
        guard(model, step-1, save)
        opt.param_groups[0]['lr'] = 0.00065 * min(step/100, 0.55+0.45*math.cos(math.pi*step/STEPS))
        batch = torch.cat([w[torch.randint(len(w), (4,), device='cuda')] for w in windows])
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            objective = loss(model, batch)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 500 == 0:
            stats = measure(model, dev, WINDOW)
            report['validation'][step] = stats
            print(step, stats, flush=True)
            score = sum(s['bpb'] for s in stats)/2
            if score < best:
                best = score
                save(model, step, score)
    saved = torch.load('mothie.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['weights'])
    report.update(selected=saved['step'], parameters=sum(p.numel() for p in model.parameters()),
                  short=measure(model, test, 128), full=measure(model, test, WINDOW))
    print(report['full'])
    Path('mixed-results.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    run()
