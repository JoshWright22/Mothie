"""One-pass continuation on fresh web documents and Python functions."""
import json
import math
from pathlib import Path

import torch

from mixed import WINDOW, measure, python_data
from train import Mothie, loss
from web import documents, guard, setup, tokens


def run():
    setup()
    initial = torch.load('mothie.pt', map_location='cpu', weights_only=True)
    net = Mothie(**initial['config']).cuda()
    net.load_state_dict(initial['weights'])
    dev = [tokens(documents()[1]), tokens(python_data()[1])]
    data = [documents(20), python_data(40)]
    batch_sizes = (6, 2)
    steps = min(10000, *(len(d)//(WINDOW*n)-1 for d,n in zip(data, batch_sizes)))
    if steps < 1:
        raise ValueError('Insufficient data')
    batches = []
    for d, n in zip(data, batch_sizes):
        blocks = torch.frombuffer(bytearray(d), dtype=torch.uint8).unfold(0, WINDOW+1, WINDOW)
        order = torch.randperm(len(blocks))[:steps*n]
        batches.append(blocks[order].cuda().view(steps,n,WINDOW+1))
    stats = dict(steps=steps, input_bytes=[len(d) for d in data],
                 trained_bytes=[steps*n*WINDOW for n in batch_sizes], validation={})
    print(stats, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00045, fused=True, betas=(0.9,0.95))

    def save(model, step, score):
        weights = {k:v.half().cpu() for k,v in model.state_dict().items()}
        target = Path('pretrained.pt' if score is not None else 'interrupted.pt')
        torch.save(dict(config=initial['config'], weights=weights, step=step, dev_bpb=score),
                   target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)

    best = math.inf
    for step in range(steps+1):
        guard(net, step, save)
        if step % 1000 == 0 or step == steps:
            scores = measure(net, dev, WINDOW)
            stats['validation'][step] = scores
            print(step, scores, flush=True)
            score = sum(v['bpb'] for v in scores)/2
            if score < best:
                best = score
                stats['selected'] = step
                save(net, step, score)
        if step == steps:
            break
        batch = torch.cat([b[step] for b in batches]).long()
        opt.param_groups[0]['lr'] = 0.00045 * min((step+1)/120, 0.55+0.45*math.cos(math.pi*step/steps))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            objective = loss(net, batch)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    Path('pretrain-results.json').write_text(json.dumps(stats, indent=2)+'\n')


if __name__ == '__main__':
    run()
