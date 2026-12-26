"""Compare deterministic continuations from PyTorch and the local Ollama model."""
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import torch

from train import Mothie
from web import setup, tokens


@torch.inference_mode()
def main():
    setup()
    saved = torch.load('chat.pt', weights_only=True, map_location='cpu')
    model = Mothie(**saved['config']).cuda().eval()
    model.load_state_dict(saved['weights'])
    prompts = ['User: Hello!\nMothie:', 'User: What is gravity?\nMothie:', '# This is a comment.\n'*38+'User: Who are you?\nMothie:']
    for index, prompt in enumerate(prompts):
        ids = tokens(prompt.encode())[None]
        for _ in range(24):
            token = model(ids)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
        expected = bytes(ids[0, -24:].tolist()).decode(errors='replace')
        data = dict(model='mothie', prompt=prompt, stream=False, raw=True,
                    keep_alive=0 if index == len(prompts)-1 else '30s',
                    options=dict(temperature=0, num_predict=24, repeat_penalty=1.0, stop=['<|endoftext|>']))
        try:
            with urlopen(Request('http://127.0.0.1:11434/api/generate', json.dumps(data).encode(),
                                 {'Content-Type':'application/json'}), timeout=100) as r:
                result = json.load(r)
        except HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc
        print(len(prompt.encode()),result.get('prompt_eval_count'),repr(expected),repr(result['response']))
        assert result['response'] == expected


if __name__ == '__main__':
    main()
