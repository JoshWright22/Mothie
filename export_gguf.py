"""Map Mothie's PyTorch tensors to llama.cpp's GPT-2 GGUF layout."""
from pathlib import Path
import gguf
import numpy as np
import torch


def alphabet():
    # GPT-2 reversible byte alphabet in Mothie's numeric byte order.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    spare = iter(range(256, 512))
    return [chr(i if i in direct else next(spare)) for i in range(256)]


def export():
    checkpoint = torch.load('chat.pt', map_location='cpu', weights_only=True)
    cfg = checkpoint['config']
    width, depth = cfg['width'], cfg['depth']
    state = checkpoint['weights']
    # Ollama's GPT-2 runtime omits output.bias. Before the final affine
    # LayerNorm transform z has zero mean. Make mean(y / gamma) = 1,
    # then encode any constant output offset as a linear functional of y.
    gamma = state[f'layers.{depth}.weight'].float()
    beta = state[f'layers.{depth}.bias'].float()
    new_beta = beta + (1 - (beta/gamma).mean())*gamma
    state[f'layers.{depth}.bias'] = new_beta
    weight = state[f'layers.{depth+1}.weight'].float()
    bias = state.pop(f'layers.{depth+1}.bias').float()
    offset = bias - weight @ (new_beta - beta)
    constant = 1 / (width*gamma)
    projected = weight + offset[:, None]*constant
    state[f'layers.{depth+1}.weight'] = torch.cat([projected, -100*constant[None]])
    out = gguf.GGUFWriter('mothie.gguf', 'gpt2')
    out.add_name('Mothie')
    out.add_context_length(cfg['context'])
    out.add_embedding_length(width)
    out.add_block_count(depth)
    out.add_head_count(4)
    out.add_feed_forward_length(4*width)
    out.add_layer_norm_eps(1e-5)
    out.add_file_type(1)
    out.add_tokenizer_model('gpt2')
    out.add_tokenizer_pre('gpt-2')
    out.add_token_list(alphabet()+['<|endoftext|>'])
    out.add_token_types([1]*256+[3])
    # llama.cpp expects merge metadata. Neither operand belongs to the alphabet.
    out.add_token_merges(['unused_left unused_right'])
    out.add_bos_token_id(256)
    out.add_eos_token_id(256)
    out.add_add_bos_token(False)
    out.add_add_eos_token(False)
    names = {'tokens': 'token_embd', 'positions': 'position_embd',
             f'layers.{depth}': 'output_norm', f'layers.{depth+1}': 'output'}
    for i in range(depth):
        for key, target in [('qkv.0', 'attn_norm'), ('qkv.1', 'attn_qkv'),
                            ('out', 'attn_output'), ('ff.0', 'ffn_norm'),
                            ('ff.1', 'ffn_up'), ('ff.3', 'ffn_down')]:
            names[f'layers.{i}.{key}'] = f'blk.{i}.{target}'
    for key, tensor in state.items():
        layer, suffix = key.rsplit('.', 1)
        name = names[layer] + '.' + suffix
        arr = tensor.numpy()
        if arr.ndim == 1:
            arr = arr.astype(np.float32)
        # One inert end marker for the runtime. No learned byte logits change.
        if name == 'token_embd.weight':
            arr = np.concatenate([arr, np.zeros_like(arr[:1])])
        out.add_tensor(name, arr)
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


if __name__ == '__main__':
    export()
