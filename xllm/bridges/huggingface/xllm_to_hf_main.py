import os
import gc
import fire
import json
import tqdm
import math
import torch
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
import transformers
from transformers import AutoTokenizer
from accelerate import init_empty_weights

from xllm.bridges.huggingface.hf_modeling.configuration_xllm import XllmConfig


ATTENTION_PARAMS = [
    ["layers.{layer}.attention.wq.weight", "model.layers.{layer}.self_attn.q_proj.weight", -2],
    ["layers.{layer}.attention.wk.weight", "model.layers.{layer}.self_attn.k_proj.weight", -2],
    ["layers.{layer}.attention.wv.weight", "model.layers.{layer}.self_attn.v_proj.weight", -2],
    ["layers.{layer}.attention.query_norm.weight", "model.layers.{layer}.self_attn.q_norm.weight", -1],
    ["layers.{layer}.attention.key_norm.weight", "model.layers.{layer}.self_attn.k_norm.weight", -1],
    ["layers.{layer}.attention.wo.weight", "model.layers.{layer}.self_attn.o_proj.weight", -1],
]
DENSE_PARAMS = [
    ["layers.{layer}.norm.weight", "model.layers.{layer}.input_layernorm.weight", -1],
    ["layers.{layer}.nffn.norm.weight", "model.layers.{layer}.post_attention_layernorm.weight", -1],
    ['layers.{layer}.nffn.fc1.weight', 'model.layers.{layer}.mlp.gate_proj.weight', -2],
    ['layers.{layer}.nffn.fc2.weight', 'model.layers.{layer}.mlp.down_proj.weight', -1],
    ['layers.{layer}.nffn.fc3.weight', 'model.layers.{layer}.mlp.up_proj.weight', -2],
]
MOE_PARAMS = [
    ["layers.{layer}.norm.weight", "model.layers.{layer}.input_layernorm.weight", -1],
    ["layers.{layer}.moe.norm.weight", "model.layers.{layer}.post_attention_layernorm.weight", -1],
    ["layers.{layer}.moe.router.weight", "model.layers.{layer}.mlp.gate.weight", -1],
    ["layers.{layer}.moe.router.bias", "model.layers.{layer}.mlp.gate.bias", None],
    ["layers.{layer}.moe.experts.weight1", "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight", -3],
    ["layers.{layer}.moe.experts.weight2", "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight", -3],
    ["layers.{layer}.moe.experts.weight3", "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight", -3],
    ['layers.{layer}.moe.fc1.weight', 'model.layers.{layer}.mlp.shared_experts.gate_proj.weight', -1],
    ['layers.{layer}.moe.fc2.weight', 'model.layers.{layer}.mlp.shared_experts.down_proj.weight', -2],
    ['layers.{layer}.moe.fc3.weight', 'model.layers.{layer}.mlp.shared_experts.up_proj.weight', -1],
]
OTHER_PARAMS = [
    ['embed.weight', 'model.embed_tokens.weight', -1],
    ['output.final_norm.weight', 'model.norm.weight', -1],
    ['output.output.weight', 'lm_head.weight', -2]
]
TEXT = """LONDON, England (Reuters) -- Harry Potter star Daniel Radcliffe gains access to a reported £20 million ($41.1 million) fortune as he turns 18 on Monday, but he insists the money won't cast a spell on him. Daniel Radcliffe as Harry Potter in "Harry Potter and the Order of the Phoenix" To the disappointment of gossip columnists around the world, the young actor says he has no plans to fritter his cash away on fast cars, drink and celebrity parties. "I don't plan to be one of those people who, as soon as they turn 18, suddenly buy themselves a massive sports car collection or something similar," he told an Australian interviewer earlier this month. "I don't think I'll be particularly extravagant. "The things I like buying are things that cost about 10 pounds -- books and CDs and DVDs." At 18, Radcliffe will be able to gamble in a casino, buy a drink in a pub or see the horror film "Hostel: Part II," currently six places below his number one movie on the UK box office chart. Details of how he'll mark his landmark birthday are under wraps. His agent and publicist had no comment on his plans. "I'll definitely have some sort of party," he said in an interview. "Hopefully none of you will be reading about it." Radcliffe's earnings from the first five Potter films have been held in a trust fund which he has not been able to touch. Despite his growing fame and riches, the actor says he is keeping his feet firmly on the ground. "People are always looking to say 'kid star goes off the rails,'" he told reporters last month. "But I try very hard not to go that way because it would be too easy for them." His latest outing as the boy wizard in "Harry Potter and the Order of the Phoenix" is breaking records on both sides of the Atlantic and he will reprise the role in the last two films. Watch I-Reporter give her review of Potter's latest » . There is life beyond Potter, however. The Londoner has filmed a TV movie called "My Boy Jack," about author Rudyard Kipling and his son, due for release later this year. He will also appear in "December Boys," an Australian film about four boys who escape an orphanage. Earlier this year, he made his stage debut playing a tortured teenager in Peter Shaffer's "Equus." Meanwhile, he is braced for even closer media scrutiny now that he's legally an adult: "I just think I'm going to be more sort of fair game," he told Reuters. E-mail to a friend . Copyright 2007 Reuters. All rights reserved.This material may not be published, broadcast, rewritten, or redistributed."""


def get_total_params(model):
    return sum(param.numel() for param in model.state_dict().values())


# permute for sliced rotary
def permute_qk(w, n_heads, dim1, dim2):
    if w.shape != (dim1, dim2):
        print(w.shape, dim1, dim2)
        raise ValueError
    return w.reshape(n_heads, dim1 // n_heads // 2, 2, dim2).transpose(1, 2).reshape(dim1, dim2)


def permute_qknorm(w, n_heads, head_dim):
    return w.reshape(n_heads, head_dim // 2, 2).transpose(1, 2).reshape(-1)


def convert_config_xllm_to_hf(xllm_config, tokenizer):
    assert xllm_config['model']['apply_rmsnorm'] == True
    assert xllm_config['model']['swiglu'] == True

    if xllm_config['model'].get('head_dim', None) is not None:
        head_dim = xllm_config['model']['head_dim']
    else:
        head_dim = xllm_config['model']['model_dim'] // xllm_config['model']['num_heads']

    if xllm_config['model'].get('num_dense_layers', None) is not None:
        mlp_only_layers = list(range(xllm_config['model']['num_dense_layers']))
    else:
        mlp_only_layers = list(range(xllm_config['model']['num_layers']))

    # assert xllm_config['model']['rope_head_dim'] == None
    # assert xllm_config['model']['moe_router_score_func'] == 'softmax'
    # assert xllm_config['model']['moe_router_scaling_factor'] == 1.0
    # assert xllm_config['model']['num_shared_experts'] == 0
    # assert xllm_config['model']['layernorm_num_groups'] == 1
    # assert xllm_config['model']['moe_router_bias'] == False
    # assert xllm_config['model']['num_dense_layers'] == 0
    # assert xllm_config['model']['qknorm'] == True

    return XllmConfig(
        transformers_version=transformers.__version__,
        architectures=['XllmForCausalLM'],
        auto_map={
            "AutoConfig": "configuration_xllm.XllmConfig",
            "AutoModel": "modeling_xllm.XllmModel",
            "AutoModelForCausalLM": "modeling_xllm.XllmForCausalLM"
        },
        vocab_size=xllm_config['model']['vocab_size'],
        num_hidden_layers=xllm_config['model']['num_layers'],
        mlp_only_layers=mlp_only_layers,
        hidden_size=xllm_config['model']['model_dim'],
        num_attention_heads=xllm_config['model']['num_heads'],
        num_key_value_heads=xllm_config['model']['num_kv_heads'],
        head_dim=head_dim,
        rope_theta=xllm_config['model']['rope_base'],
        intermediate_size=xllm_config['model']['ffn_hidden_dim'],
        num_experts=xllm_config['model']['num_experts'],
        num_experts_per_tok=xllm_config['model']['num_activated_experts'],
        moe_intermediate_size=xllm_config['model']['expert_inter_dim'],
        rms_norm_eps=xllm_config['model']['norm_eps'],
        max_position_embeddings=xllm_config['seq_len'],
        attention_dropout=xllm_config['model']['attention_dropout'],
        query_key_norm=xllm_config['model']['qknorm'],
        moe_gate_bias=xllm_config['model']['moe_router_bias'],
        layernorm_num_groups=xllm_config['model']['layernorm_num_groups'],
        num_shared_experts=xllm_config['model']['num_shared_experts'],
        router_score_func=xllm_config['model']['moe_router_score_func'],
        router_scaling_factor=xllm_config['model']['moe_router_scaling_factor'],
        rope_head_dim=xllm_config['model']['rope_head_dim'],
        norm_topk_prob=True,
        dtype='float32',
        hidden_act="silu",
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=False,
        rope_scaling=None,
        attention_bias=False)


def convert_state_dict_xllm_to_hf(hf_state_dict, hf_config, xllm_state_dict):
    num_layers = hf_config.num_hidden_layers
    num_experts = hf_config.num_experts
    hidden_size = hf_config.hidden_size
    num_attention_heads = hf_config.num_attention_heads
    num_key_value_heads = hf_config.num_key_value_heads
    head_dim = hf_config.head_dim
    mlp_only_layers = hf_config.mlp_only_layers

    state_dict = {}
    for layer in range(num_layers):
        if layer in mlp_only_layers:
            layer_params = ATTENTION_PARAMS + DENSE_PARAMS
        else:
            layer_params = ATTENTION_PARAMS + MOE_PARAMS

        for xllm_key, hf_key, _ in layer_params:
            xllm_key = xllm_key.format(layer=layer)
            if '{expert}' not in hf_key:
                hf_key = hf_key.format(layer=layer)

            if xllm_key not in xllm_state_dict:
                # assert hf_key not in hf_state_dict
                continue

            if xllm_key.endswith('.norm.weight'):
                state_dict[hf_key] = xllm_state_dict[xllm_key] + 1.
            elif xllm_key.endswith('.attention.query_norm.weight'):
                state_dict[hf_key] = permute_qknorm(
                    xllm_state_dict[xllm_key],
                    n_heads=num_attention_heads,
                    head_dim=head_dim) + 1.
            elif xllm_key.endswith('.attention.key_norm.weight'):
                state_dict[hf_key] = permute_qknorm(
                    xllm_state_dict[xllm_key],
                    n_heads=num_key_value_heads,
                    head_dim=head_dim) + 1.
            elif xllm_key.endswith('.attention.wq.weight'):
                state_dict[hf_key] = permute_qk(
                    xllm_state_dict[xllm_key],
                    n_heads=num_attention_heads,
                    dim1=num_attention_heads * head_dim,
                    dim2=hidden_size)
            elif xllm_key.endswith('.attention.wk.weight'):
                state_dict[hf_key] = permute_qk(
                    xllm_state_dict[xllm_key],
                    n_heads=num_key_value_heads,
                    dim1=num_key_value_heads * head_dim,
                    dim2=hidden_size)
            elif '.moe.experts.' in xllm_key:
                for expert in range(num_experts):
                    state_dict[hf_key.format(layer=layer, expert=expert)] = \
                        xllm_state_dict[xllm_key][expert]
            else:
                state_dict[hf_key] = xllm_state_dict[xllm_key]

    for xllm_key, hf_key, _ in OTHER_PARAMS:
        if xllm_key not in xllm_state_dict:
            # assert hf_key not in hf_state_dict
            continue
        if xllm_key.endswith('.final_norm.weight'):
            state_dict[hf_key] = xllm_state_dict[xllm_key] + 1.
        else:
            state_dict[hf_key] = xllm_state_dict[xllm_key]

    for key, param in state_dict.items():
        if not param.shape == hf_state_dict[key].shape:
            print(f'{key=}, {param.shape=}, {hf_state_dict[key].shape=}')
            raise ValueError

    return state_dict


def merge_state_dicts(state_dict, tp_state_dict, num_layers, mlp_only_layers):
    for layer in range(num_layers):
        if layer in mlp_only_layers:
            layer_params = ATTENTION_PARAMS + DENSE_PARAMS
        else:
            layer_params = ATTENTION_PARAMS + MOE_PARAMS

        for xllm_key, _, split_dim in layer_params:
            xllm_key = xllm_key.format(layer=layer)
            if xllm_key in state_dict and split_dim is not None:
                state_dict[xllm_key] = torch.cat(
                    [state_dict[xllm_key], tp_state_dict[xllm_key]],
                    dim=split_dim)

    for xllm_key, _, split_dim in OTHER_PARAMS:
        if xllm_key in state_dict and split_dim is not None:
            state_dict[xllm_key] = torch.cat(
                [state_dict[xllm_key], tp_state_dict[xllm_key]], dim=split_dim)

    return state_dict


def load_xllm_state_dict(xllm_dir, hf_config, layer_l, layer_r):
    print(f'Loading layers {layer_l} to {layer_r - 1} ...')

    tp_size = json.load(open(f'{xllm_dir}/config.json'))['model_parallel_size']
    xllm_state_dict = {}
    for tp_idx in tqdm.trange(tp_size, desc='Loading XLLM model'):
        sd = {}
        tp_folder = f'{xllm_dir}/sharded_model.tp{tp_idx:02d}'
        _load_state_dict(
            state_dict=sd,
            storage_reader=FileSystemReader(tp_folder),
            planner=_EmptyStateDictLoadPlanner(),
            no_dist=True)

        tp_state_dict = {}
        for key, param in sd.items():
            key_split = key.split('.')
            if 'layers' not in key_split:
                if layer_r == hf_config.num_hidden_layers:
                    tp_state_dict[key] = param
            else:
                layer_idx = int(key_split[key_split.index('layers') + 1])
                if layer_l <= layer_idx < layer_r:
                    tp_state_dict[key] = param

        del sd
        gc.collect()

        if tp_idx == 0:
            xllm_state_dict = tp_state_dict
        else:
            xllm_state_dict = merge_state_dicts(
                state_dict=xllm_state_dict,
                tp_state_dict=tp_state_dict,
                num_layers=hf_config.num_hidden_layers,
                mlp_only_layers=hf_config.mlp_only_layers)

        del tp_state_dict
        gc.collect()

    return xllm_state_dict


def main(xllm_dir='ckpts/xllm-30b-a3b',
         tokenizer_dir='Qwen/Qwen3-30B-A3B',
         save_dir='ckpts/hf-30b-a3b',
         layers_per_load=None):
    # The reverse HF -> xLLM converter imports this module only for the key
    # maps and tensor permutations.  Keep the custom HF modeling code lazy so
    # that conversion remains independent of Transformers decorator API drift.
    from xllm.bridges.huggingface.hf_modeling.modeling_xllm import XllmForCausalLM

    hf_tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    hf_config = convert_config_xllm_to_hf(
        xllm_config=json.load(open(f'{xllm_dir}/config.json')),
        tokenizer=hf_tokenizer)
    with init_empty_weights():
        hf_model = XllmForCausalLM(config=hf_config)
    print(f'{hf_config=}')
    print(f'{hf_model=}')
    print(f'{get_total_params(hf_model)=:,}')
    print('=' * 100)

    print(f'Saving HF Model to {save_dir} ...')
    hf_config.save_pretrained(save_dir)
    hf_tokenizer.save_pretrained(save_dir)
    hf_modeling_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hf_modeling')
    os.system(f'cp {hf_modeling_dir}/*.py {save_dir}')

    if layers_per_load is None:
        layers_per_load = hf_config.num_hidden_layers
    n_load_times = int(math.ceil(hf_config.num_hidden_layers / layers_per_load))
    print(f'{n_load_times=}')

    weight_map = {}
    for load_idx in tqdm.trange(n_load_times, desc='Saving'):
        layer_l = layers_per_load * load_idx
        layer_r = min(layers_per_load * (load_idx + 1), hf_config.num_hidden_layers)
        xllm_state_dict = load_xllm_state_dict(
            xllm_dir=xllm_dir,
            hf_config=hf_config,
            layer_l=layer_l,
            layer_r=layer_r)

        print(f'Converting XLLM state_dict to HF format...')
        state_dict = convert_state_dict_xllm_to_hf(
            hf_state_dict=hf_model.state_dict(),
            hf_config=hf_model.config,
            xllm_state_dict=xllm_state_dict)

        del xllm_state_dict
        gc.collect()

        for layer_idx in range(layer_l, layer_r):
            layer_sd = {
                key: param for key, param in state_dict.items()
                if f'layers.{layer_idx}.' in key
            }
            if layer_idx == hf_config.num_hidden_layers - 1:
                layer_sd.update({
                    key: param for key, param in state_dict.items()
                    if 'model.layers.' not in key
                })

            filename = f'pytorch_model-{layer_idx+1:05d}-of-{hf_config.num_hidden_layers:05d}.bin'
            torch.save(layer_sd, f'{save_dir}/{filename}')
            for key in layer_sd:
                weight_map[key] = filename
            print(f'{save_dir}/{filename} written.')

            del layer_sd
            gc.collect()

        del state_dict
        gc.collect()

    json.dump({
        'metadata': {'total_size': get_total_params(hf_model)},
        'weight_map': weight_map
    }, open(f'{save_dir}/pytorch_model.bin.index.json', 'w'), indent=4)


if __name__ == '__main__':
    fire.Fire(main)
