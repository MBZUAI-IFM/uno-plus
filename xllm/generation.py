from logging import getLogger
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from xllm.data.tokenizer import Tokenizer
from xllm.utils import (
    check_same_in_process_group,
)
from xllm.modules.model_parallel import gather_from_model_parallel_region
from xllm.models import init_cache
from xllm.distributed.utils import reduce_scalar

logger = getLogger()

MAX_CHUNKS_PER_BATCH = 4


def _world_any(flag: bool) -> bool:
    """True when any rank passes True (a sync point over the default group)."""
    if not torch.distributed.is_initialized():
        return flag
    if torch.distributed.get_world_size() == 1:
        return flag
    return bool(reduce_scalar(int(flag), op='max'))


@torch.inference_mode()
def generate(
    model: nn.Module,
    tokenizer: Tokenizer,
    prompt: Optional[List[str]] = None,  # if None, padding example for generation
    max_prompt_len: int = 256,
    max_gen_len: int = 256,
    use_sampling: bool = False,
    temp: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    remove_prompts: bool = True,
    window_size: int = 16,
) -> List[List[int]]:
    model.eval()

    if prompt is not None:
        prompt_tokens = [tokenizer.encode(t, bos=True, eos=False) for t in prompt]
        nb_truncated_prompts = sum([max_prompt_len < len(t) for t in prompt_tokens])
    else:
        prompt_tokens, nb_truncated_prompts = None, 0

    total_truncated_prompts = reduce_scalar(nb_truncated_prompts, op='sum')
    if total_truncated_prompts > 0:
        logger.info(
            f"There are {total_truncated_prompts} prompts that are truncated on the left, "
            f"length greater than max_prompt_len = {max_prompt_len}, "
            f"maximum prompt length = {get_max_length(prompt_tokens)} across all gpus."
        )

    if prompt_tokens is not None:
        prompt_tokens = [
            t if len(t) < max_prompt_len else t[len(t) - max_prompt_len:]
            for t in prompt_tokens
        ]

    output_block_start, end_pos = get_generation_range(prompt_tokens, max_gen_len)
    if prompt_tokens is None:  # padding example
        prompt_tokens = [[tokenizer.bos_id for _ in range(end_pos)]]

    bsz = len(prompt_tokens)

    tokens = torch.full((bsz, end_pos), tokenizer.pad_id).cuda().long()
    cache = init_cache(model)

    # copy input tokens to tensor containing generated tokens
    for k, ex_tokens in enumerate(prompt_tokens):
        tokens[k, :len(ex_tokens)] = torch.tensor(ex_tokens).long()
    prompt_mask = tokens != tokenizer.pad_id
    prior_tokens = torch.randint(
        0, tokenizer.vocab_size, (bsz, end_pos)).cuda().long()
    tokens = torch.where(prompt_mask, tokens, prior_tokens)

    check_same_in_process_group(tokens, name="prompt_tokens", group_name='model')

    n_chunks = (output_block_start - 1) // model.chunk_size
    prev_pos = n_chunks * model.chunk_size
    for c in range(0, n_chunks, MAX_CHUNKS_PER_BATCH):
        s = c * model.chunk_size
        e = min(c + MAX_CHUNKS_PER_BATCH, n_chunks) * model.chunk_size
        _, _, cache = model(tokens[:, s:e], False, cache=cache)
    
    assert not use_sampling, "sampling is not supported yet"
    _, _, cache = model(
        tokens[:, prev_pos:output_block_start - 1], False, cache=cache)
    prev_accepted_tokens = window_size  # Don't discard any prompt KVs.
    prev_input_len = window_size
    match_canvas = 1 + torch.arange(window_size).cuda()
    nfes = 0
    idle_block: Optional[slice] = None
    # How many iterations this loop runs depends on how many tokens the rank
    # accepts per step, which is data dependent, while every model() call below
    # is an FSDP all-gather, i.e. a collective. Exiting on the local condition
    # therefore stops a finished rank from issuing collectives the ranks still
    # decoding are waiting on, and the job dies on the NCCL timeout instead of
    # finishing. The loop runs until every rank is done; the masked decoder
    # synchronises its own loop the same way.
    while _world_any(output_block_start < end_pos):
        if output_block_start >= end_pos:
            # Done, but another rank is not. Replaying the last block keeps the
            # collectives matched and is a no-op on the cache: a
            # discard_kv_length equal to the block length drops exactly the
            # entries the replay rewrites, and the replayed tokens and their
            # positions are the ones already there. It is not a forward of this
            # rank's own, so nfes does not count it.
            assert idle_block is not None
            model(tokens[:, idle_block], False, cache=cache,
                  discard_kv_length=idle_block.stop - idle_block.start)
            continue
        input_block_start = output_block_start - 1
        input_block_end = min(input_block_start + window_size, end_pos)
        input_block = slice(input_block_start, input_block_end)
        output_block_end = min(input_block_end + 1, end_pos)
        output_block = slice(output_block_start, output_block_end)

        # prev_accepted_tokens \in [1, window_size]
        logits, _, cache = model(
            tokens[:, input_block], False, cache=cache,
            discard_kv_length=max(0, prev_input_len - prev_accepted_tokens))
        # bsz x vocab
        logits = gather_from_model_parallel_region(logits.contiguous())
        potential_tokens = torch.argmax(logits, dim=-1)
        potential_tokens = torch.where(
            prompt_mask[:, output_block],
            tokens[:, output_block],
            potential_tokens[:, :output_block_end - output_block_start])
        matches = (potential_tokens == tokens[:, output_block]).int().cumsum(-1)
        least_matches = (matches == match_canvas[
            None, :output_block_end - output_block_start]).int().sum(-1).min().item()
        tokens[:, output_block] = potential_tokens
        prev_accepted_tokens = least_matches + 1
        prev_input_len = input_block_end - input_block_start
        output_block_start += prev_accepted_tokens
        idle_block = input_block
        nfes += 1

    if remove_prompts:
        generated_tokens = [
            t[len(prompt_tokens[i]):len(prompt_tokens[i]) + max_gen_len].tolist()
            for i, t in enumerate(tokens)
        ]
    else:
        generated_tokens = [
            t[:len(prompt_tokens[i]) + max_gen_len].tolist()
            for i, t in enumerate(tokens)
        ]
    return generated_tokens, nfes


def sample_top_k(probs, k):
    topk_value, _ = torch.topk(probs, k)  # bsz x topk
    min_value_top_k = topk_value[:, [-1]]
    probs[probs < min_value_top_k] = 0.0
    probs.div_(probs.sum(dim=-1, keepdim=True))
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token


def sample_top_p(probs, p):
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort[mask] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    next_token = torch.multinomial(probs_sort, num_samples=1)
    next_token = torch.gather(probs_idx, -1, next_token)
    return next_token


def get_min_length(input_tokens: Optional[List[List[int]]]) -> int:
    # reduce min length prompt over all processes to have an equal number of call on each process with fsdp
    if input_tokens is None:
        min_length = int(1e9)
    else:
        min_length = min([len(t) for t in input_tokens])
    if torch.distributed.is_initialized():
        min_length = int(reduce_scalar(min_length, op='min'))
    return min_length


def get_max_length(input_tokens: Optional[List[List[int]]]) -> int:
    # reduce max length prompt over all processes to have an equal number of call on each process with fsdp
    if input_tokens is None:
        max_length = 0
    else:
        max_length = max([len(t) for t in input_tokens])
    if torch.distributed.is_initialized():
        max_length = int(reduce_scalar(max_length, op='max'))
    return max_length


def get_generation_range(prompt_tokens: Optional[List[List[int]]], max_gen_len: int) -> Tuple[int, int]:
    batch_min_prompt_length = get_min_length(prompt_tokens)
    batch_max_prompt_length = get_max_length(prompt_tokens)
    return batch_min_prompt_length, batch_max_prompt_length + max_gen_len