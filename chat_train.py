"""Response-only chat tuning with continued code and prose prediction."""
import json
import math
from pathlib import Path
import random
from urllib.request import urlopen

import torch
from torch.nn import functional as F

from mixed import measure, python_data, WINDOW
from train import Mothie, loss
from web import documents, guard, setup, tokens

DOLLY = ('https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/'
         'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl')
STEPS = 4000


def pairs():
    local = []
    for line in Path('dialogue.tsv').read_text(encoding='utf8').splitlines():
        prompts, answer = line.split('\t')
        local.extend((q, answer) for q in prompts.split('|'))
    for a in range(10):
        for b in range(10):
            local.append((f'what is {a} + {b}', str(a+b)))
            local.append((f'{a}+{b}', str(a+b)))
    extra = []
    with urlopen(DOLLY, timeout=60) as data:
        for line in data:
            item = json.loads(line)
            q, a = item['instruction'].strip(), item['response'].strip()
            if not item['context'] and '\n' not in q+a and 0 < len(q.encode()) <= 95 and 0 < len(a.encode()) <= 104:
                extra.append((q, a))
    return local, extra


def encode(pool, other, n, rng):
    data = bytearray()
    for _ in range(n):
        q, a = rng.choice(pool)
        if rng.random() < .5:
            q = q[:1].upper()+q[1:]
        if q[-1].isalpha() and rng.random() < .5:
            q += rng.choice(['?', '!', '.'])
        history = ''
        if rng.random() < .5:
            prev, reply = rng.choice(other)
            history = f'User: {prev}\nMothie: {reply}\n'
        prefix = (history + f'User: {q}\nMothie:').encode()
        target = (' '+a+'\n').encode()
        if len(prefix)+len(target)>256:
            prefix = f'User: {q}\nMothie:'.encode()
        data.extend((prefix+target).ljust(256, b'\0'))
        data.extend((bytes(len(prefix))+bytes([1])*len(target)).ljust(256, b'\0'))
    return torch.frombuffer(data,dtype=torch.uint8).view(n,2,256).cuda()


def objective(net, batch, focus=False):
    ids, mask = batch[:,0].long(), batch[:,1,1:].bool()
    labels = ids[:,1:].masked_fill(~mask,-100)
    logits = net(ids[:,:-1]).flatten(0,1)
    if not focus:
        return F.cross_entropy(logits, labels.flatten())
    # Give the opening words weight even in short responses.
    weights = mask * (1. + 4.*(mask.cumsum(1) <= 6))
    losses = F.cross_entropy(logits, labels.flatten(), reduction='none').view_as(labels)
    return (weights*losses).sum()/weights.sum()


def run():
    setup()
    rng = random.Random(42)
    seed = torch.load('pretrained.pt',map_location='cpu',weights_only=True)
    net = Mothie(**seed['config']).cuda()
    net.load_state_dict(seed['weights'])
    local, extra = pairs()
    rng.shuffle(extra)
    print(len(local), 'local pairs', len(extra), 'Dolly pairs')
    train = [encode(local,local,8192,rng), encode(extra[100:],local,8192,rng)]
    valid = encode(extra[:100],local,128,rng)
    familiar = encode(local,local,128,rng)
    corpora = (documents(), python_data())
    replay = [tokens(d[0]).unfold(0,WINDOW+1,1) for d in corpora]
    dev = [tokens(d[1]) for d in corpora]
    test = [tokens(d[2]) for d in corpora]
    opt = torch.optim.AdamW(net.parameters(), lr=0.00035, fused=True, betas=(0.9,0.95))
    report = dict(local=len(local), dolly_train=len(extra)-100, validation={})
    best = math.inf

    def save(model, step, score):
        target = Path('chat.pt' if score is not None else 'interrupted.pt')
        state = {k:v.half().cpu() for k,v in model.state_dict().items()}
        torch.save(dict(config=seed['config'], weights=state, step=step, score=score),
                   target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)

    for step in range(STEPS+1):
        guard(net,step,save)
        if step % 400 == 0:
            with torch.no_grad():
                qa = torch.stack([objective(net,b) for b in valid.split(16)]).mean().item()/math.log(2)
                chat = torch.stack([objective(net,b,True) for b in familiar.split(16)]).mean().item()/math.log(2)
                metrics = measure(net,dev,WINDOW)
            report['validation'][step] = dict(answer_bpb=qa, practice_loss=chat, prose_code=metrics)
            score = qa+0.6*chat+sum(s['bpb'] for s in metrics)/2
            print(step,qa,chat,metrics,flush=True)
            if score < best:
                best = score
                report['selected'] = step
                save(net,step,score)
        if step == STEPS:
            break
        opt.param_groups[0]['lr'] = 0.00025*min((step+1)/80,0.55+0.45*math.cos(math.pi*step/STEPS))
        batch = torch.cat([pool[torch.randint(len(pool),(count,),device='cuda')] for pool,count in zip(train,(12,4))])
        mixed = torch.cat([pool[torch.randint(len(pool),(2,),device='cuda')] for pool in replay])
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            obj = objective(net,batch,True)+1.5*loss(net,mixed)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    saved = torch.load('chat.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(saved['weights'])
    report['test'] = measure(net,test,WINDOW)
    print('Selected',report['selected'],report['test'])
    Path('chat-results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    run()
