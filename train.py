import argparse
import hashlib
import math
import sys
from pathlib import Path
from urllib.request import urlretrieve

import torch
from torch import nn
from torch.nn import functional as F

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
WIDTH, CONTEXT, HEADS, BATCH = 64, 128, 4, 64


class Block(nn.Module):
    def __init__(self, d=WIDTH):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3*d))
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d),
                                nn.GELU(), nn.Linear(4*d, d))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, HEADS, d//HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Mothie(nn.Module):
    def __init__(self, vocab, width=WIDTH, depth=2, context=CONTEXT):
        super().__init__()
        self.tokens = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(context, width)
        self.layers = nn.Sequential(*(Block(width) for _ in range(depth)),
                                    nn.LayerNorm(width),
                                    nn.Linear(width, vocab))

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.layers(self.tokens(ids) + self.positions(pos))


def loss(model, windows):
    logits = model(windows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), windows[:, 1:].reshape(-1))


@torch.no_grad()
def sample(model, chars, prompt):
    ids = torch.tensor([[chars.index(c) for c in prompt]], device='cuda')
    for _ in range(300):
        logits = model(ids[:, -CONTEXT:])[:, -1]
        token = torch.multinomial((logits / 0.85).softmax(-1), 1)
        ids = torch.cat((ids, token), dim=1)
    print(''.join(chars[i] for i in ids[0].tolist()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--text', type=Path)
    parser.add_argument('--sample', type=Path)
    parser.add_argument('--prompt', default='ROMEO:')
    args = parser.parse_args()
    if sys.stdout.isatty():
        activity = 'Sampling' if args.sample else 'Training'
        print(r"   \ /")
        print(r" (>'.'<)  Mothie", activity)
        print(r" (/ : \)")
    torch.manual_seed(42)
    if args.sample:
        saved = torch.load(args.sample, map_location='cuda', weights_only=True)
        chars = saved['chars']
        model = Mothie(len(chars)).cuda()
        model.load_state_dict(saved['weights'])
        sample(model, chars, args.prompt)
        return

    path = args.text or Path('input.txt')
    if not args.text:
        if not path.exists():
            urlretrieve(URL, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
            parser.error('Unexpected input.txt hash. For custom text use --text FILE.')
    text = path.read_text(encoding='utf8')
    chars = ''.join(sorted(set(text)))
    if len(text) < 10*(CONTEXT+1) or args.steps < 1 or not args.prompt or set(args.prompt)-set(chars):
        parser.error('Need 1290+ characters, positive steps and a prompt in the alphabet.')
    index = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([index[c] for c in text], device='cuda')
    split = len(data)*9//10
    train = data[:split].unfold(0, CONTEXT+1, 1)
    valid = data[split:].unfold(0, CONTEXT+1, CONTEXT)
    model = Mothie(len(chars)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
    print(torch.cuda.get_device_name(), sum(p.numel() for p in model.parameters()), 'parameters')
    best = math.inf
    for step in range(args.steps+1):
        if step % 250 == 0 or step == args.steps:
            with torch.no_grad():
                score = sum(loss(model, w)*len(w) for w in valid.split(BATCH)).item()/len(valid)
            print(f'{step} steps | held-out loss {score:.4f} | perplexity {math.exp(score):.2f}', flush=True)
            if score < best:
                best = score
                torch.save(dict(weights=model.state_dict(), chars=chars, step=step,
                                loss=score), 'best.tmp')
                Path('best.tmp').replace('best.pt')
        if step == args.steps:
            break
        batch = train[torch.randint(len(train), (BATCH,), device='cuda')]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            objective = loss(model, batch)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    model.load_state_dict(torch.load('best.pt', weights_only=True)['weights'])
    sample(model, chars, args.prompt)


if __name__ == '__main__':
    main()

