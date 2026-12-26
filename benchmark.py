"""Zero-shot multiple-choice evaluation on pinned public benchmark splits."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen

import pyarrow.parquet as pq
import torch

from train import CONTEXT, Mothie
from web import setup

ARC = 'allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/'
SOURCES = {
    'ARC-Easy': ARC + 'ARC-Easy/test-00000-of-00001.parquet',
    'ARC-Challenge': ARC + 'ARC-Challenge/test-00000-of-00001.parquet',
    'HellaSwag': 'Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet',
    'MMLU': 'cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet',
}


def clean(text):
    return re.sub(r'\[.*?\]', '', text.strip().replace(' [title]', '. ')).replace('  ', ' ')


def question(task, row):
    if task.startswith('ARC'):
        options = row['choices']
        return ('Question: ' + row['question'] + '\nAnswer:', options['text'],
                options['label'].index(row['answerKey']))
    if task == 'HellaSwag':
        context = row['ctx_a'] + ' ' + row['ctx_b'].capitalize()
        return (clean(row['activity_label'] + ': ' + context),
                [clean(x) for x in row['endings']], int(row['label']))
    subject = row['subject'].replace('_', ' ')
    prompt = f'The following are multiple choice questions (with answers) about {subject}.\n\n'
    prompt += row['question'].strip()
    for label, option in zip('ABCD', row['choices'], strict=True):
        prompt += f'\n{label}. {option}'
    return prompt + '\nAnswer:', list('ABCD'), int(row['answer'])


def pieces(prompt, answer, context=CONTEXT):
    # Right-pad inputs. Score each continuation byte once, retaining as much
    # left context as possible for each block of up to 32 targets.
    prefix = prompt.encode()
    data = prefix + (' ' + answer).encode()
    for start in range(len(prefix), len(data), 32):
        stop = min(start+32, len(data))
        left = max(0, stop-1-context)
        yield data[left:stop], start-left-1, stop-left-1


@torch.inference_mode()
def evaluate(model, task):
    with urlopen('https://huggingface.co/datasets/' + SOURCES[task], timeout=60) as r:
        rows = pq.read_table(io.BytesIO(r.read())).to_pylist()
    items = [question(task, row) for row in rows]
    scores = []
    context = model.positions.num_embeddings
    batches = {}

    def flush(batch, width):
        data = bytearray().join(part[0].ljust(width+1, b'\0') for part in batch)
        ids = torch.frombuffer(data, dtype=torch.uint8).view(-1, width+1).to('cuda', torch.long)
        logits = model(ids[:, :-1])
        lp = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        bounds = torch.tensor([part[1:3] for part in batch], device='cuda')
        pos = torch.arange(width, device='cuda')
        mask = (pos >= bounds[:, :1]) & (pos < bounds[:, 1:])
        for part, value in zip(batch, (lp*mask).sum(1).tolist()):
            scores[part[3]] += value
        batch.clear()

    truncated = 0
    for prompt, options, gold in items:
        assert 0 <= gold < len(options)
        truncated += int(len(prompt.encode()) > context)
        for option in options:
            scores.append(0.)
            for part in pieces(prompt, option, context):
                width = min(context, ((len(part[0])-2)//128+1)*128)
                batch = batches.setdefault(width, [])
                batch.append((*part, len(scores)-1))
                if len(batch) >= 16384//width:
                    flush(batch, width)
    for width, batch in batches.items():
        if batch:
            flush(batch, width)
    offset = raw = norm = 0
    chance = 0.
    for _, options, gold in items:
        values = scores[offset:offset+len(options)]
        adjusted = [v/max(1, len(o)) for v, o in zip(values, options)]
        raw += values.index(max(values)) == gold
        norm += adjusted.index(max(adjusted)) == gold
        chance += 1/len(options)
        offset += len(options)
    n = len(items)
    return dict(n=n, correct=raw, correct_norm=norm, accuracy=raw/n,
                accuracy_norm=norm/n, chance=chance/n, prompts_over_context=truncated)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=Path('chat.pt'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    setup()
    saved = torch.load(args.model, map_location='cpu', weights_only=True)
    model = Mothie(**saved['config'])
    model.load_state_dict(saved['weights'])
    model.cuda().eval()
    results = dict(sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), step=saved['step'])
    for task in SOURCES:
        results[task] = evaluate(model, task)
        print(task, results[task], flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2)+'\n')
