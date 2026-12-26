"""Train Mothie on a pinned, in-memory sample of FineWeb-Edu."""
import argparse
import io
import math
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

import torch

from train import CONTEXT, Mothie, loss

SHARD = ('https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/'
         '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet')
SIZE = 2152819114
OUTPUT = Path('web.pt')
CONFIG = dict(vocab=256, width=160, depth=4)


def fetch(start, stop, url=SHARD, size=SIZE):
    request = Request(url, headers={'Range': f'bytes={start}-{stop-1}'})
    with urlopen(request, timeout=45) as response:
        if response.headers.get('Content-Range') != f'bytes {start}-{stop-1}/{size}':
            raise ValueError('Unexpected FineWeb shard range')
        data = response.read()
        if len(data) != stop-start:
            raise EOFError('Truncated download')
        return data


def documents(groups=6):
    import pyarrow.parquet as pq

    # Fetch only the footer and the prefix containing the requested row groups.
    tail = fetch(SIZE-8, SIZE)
    metadata = pq.read_metadata(io.BytesIO(fetch(SIZE-8-int.from_bytes(tail[:4], 'little'), SIZE)))
    end = metadata.row_group(groups).column(0).dictionary_page_offset
    part = pq.ParquetFile(io.BytesIO(fetch(0, end)), metadata=metadata)
    docs = part.read_row_groups(list(range(groups)), columns=['text'])['text'].to_pylist()
    if len(docs) != groups*1000:
        raise ValueError('Unexpected document count')
    if groups > 6:
        return b'\n\n'.join(d.encode() for d in docs[6000:])
    return [b'\n\n'.join(d.encode() for d in group)
            for group in (docs[:5800], docs[5800:5900], docs[5900:])]


def setup():
    torch.manual_seed(42)
    if 'FIREFIGHTER_VRAM_FRACTION' in os.environ:
        torch.cuda.set_per_process_memory_fraction(float(os.environ['FIREFIGHTER_VRAM_FRACTION']))


def tokens(data):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).to('cuda', torch.long)


def save(model, step, score):
    weights = {k: v.half().cpu() for k, v in model.state_dict().items()}
    temp = OUTPUT.with_suffix('.tmp')
    torch.save(dict(config=CONFIG, weights=weights, step=step, loss=score), temp)
    temp.replace(OUTPUT)


def guard(model, step, checkpoint_fn=save):
    pause = os.getenv('FIREFIGHTER_PAUSE_FILE')
    checkpoint = os.getenv('FIREFIGHTER_CHECKPOINT_FILE')
    if pause and os.path.exists(pause):
        ack = Path(os.environ['FIREFIGHTER_PAUSED_FILE'])
        torch.cuda.empty_cache()
        ack.touch()
        while os.path.exists(pause) and not (checkpoint and os.path.exists(checkpoint)):
            time.sleep(1)
        ack.unlink(missing_ok=True)
    if checkpoint and os.path.exists(checkpoint):
        checkpoint_fn(model, step, None)
        raise SystemExit(75)


def train(steps):
    train_data, dev, _ = documents()
    print('Training bytes', len(train_data), 'validation bytes', len(dev))
    windows = tokens(train_data).unfold(0, CONTEXT+1, 1)
    valid = tokens(dev).unfold(0, CONTEXT+1, CONTEXT)
    model = Mothie(**CONFIG).cuda()
    print(sum(p.numel() for p in model.parameters()), 'parameters')
    opt = torch.optim.AdamW(model.parameters(), fused=True, betas=(0.9, 0.95))
    best = math.inf
    for step in range(steps+1):
        guard(model, step)
        if step % 500 == 0 or step == steps:
            with torch.no_grad():
                score = sum(loss(model, w)*len(w) for w in valid.split(64)).item()/len(valid)
            print(f'{step} steps | validation {score/math.log(2):.4f} bits/byte', flush=True)
            if score < best:
                save(model, step, score)
                best = score
        if step == steps:
            break
        opt.param_groups[0]['lr'] = 0.0015 * min((step+1)/100, 0.55+0.45*math.cos(math.pi*step/steps))
        batch = windows[torch.randint(len(windows), (32,), device='cuda')]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            objective = loss(model, batch)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()


@torch.inference_mode()
def generate(path, prompt):
    saved = torch.load(path, weights_only=True, map_location='cpu')
    model = Mothie(**saved['config'])
    model.load_state_dict(saved['weights'])
    model.cuda().eval()
    ids = tokens(prompt.encode())[None, :]
    for _ in range(300):
        logits = model(ids[:, -CONTEXT:])[:, -1]
        token = torch.multinomial((logits / 0.85).softmax(-1), 1)
        ids = torch.cat((ids, token), dim=1)
    print(bytes(ids[0].tolist()).decode(errors='replace'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--sample', type=Path)
    parser.add_argument('--prompt', default='The moon')
    args = parser.parse_args()
    if not args.prompt:
        parser.error('Prompt must be nonempty')
    if args.steps < 1:
        parser.error('Steps must be positive')
    setup()
    if args.sample:
        generate(args.sample, args.prompt)
    else:
        train(args.steps)
