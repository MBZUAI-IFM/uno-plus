from collections import defaultdict
from logging import getLogger
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import os
import json
import math
import pickle
import time

import torch
import torch.nn as nn

from .task import get_task
from .task.math import MATHTask
from .task.human_eval import HumanEvalTask
from .task.mbpp import MBPPTask
from .task_iterator import TaskIterator
from .task.base import ChoiceTask, GenerationTask
from .task.mmlu import get_mmlu_scores
from .task.arabic_mmlu import get_arabic_mmlu_scores
from .utils import (
    check_available_tasks,
    different_seed_when_job_array,
    avg_dist_dict,
    reset_cur_data,
    save_cur_data,
    gather_and_save_data,
)
from xllm.config import ValidConf
from xllm.data.iterator.single_jsonl import SingleJSONLIterator
from xllm.data.tokenizer import Tokenizer
from xllm.generation import generate
from xllm.decoding import MASKED_DECODER_METRICS, masked_generate
from xllm.inference import inference
from xllm.utils import check_batch_for_sync, set_random_seed
from xllm.distributed.utils import reduce_scalar
from xllm.distributed import (
    get_context_parallel_world_size,
    get_context_parallel_rank,
    get_data_parallel_group,
    get_model_parallel_rank,
)
from xllm.monitor import GPUMonitor


logger = getLogger()


def _jacobi_generate(cfg: ValidConf, model, tokenizer, prompts, max_prompt_len, max_gen_len):
    tokens, nfes = generate(
        model,
        tokenizer,
        prompts,
        max_prompt_len=max_prompt_len,
        max_gen_len=max_gen_len,
        use_sampling=cfg.use_sampling,
        temp=cfg.temperature,
        top_k=cfg.top_k,
        top_p=cfg.top_p,
        window_size=cfg.window_size,
    )
    return tokens, nfes, None


# name -> (fn(cfg, model, tokenizer, prompts, max_prompt_len, max_gen_len)
#          -> (tokens, nfes, per-sample stats or None), extra per-sample metric keys)
DECODERS = {
    "jacobi": (_jacobi_generate, ()),
    "masked": (masked_generate, MASKED_DECODER_METRICS),
}


@torch.no_grad()
def eval_ppl(
    model: nn.Module,
    tokenizer: Tokenizer,
    jsonl_path: str,
    cfg: ValidConf,
    multi_segments: bool,
    dp_rank,
    dp_world_size,
) -> Tuple[float, int]:

    model.eval()
    data_iterator = SingleJSONLIterator(
        tokenizer=tokenizer,
        data=jsonl_path,
        seq_len=cfg.seq_len,
        batch_size=cfg.batch_size,
        buffer_size=1,
        world_rank=dp_rank,
        world_size=dp_world_size,
        content_key=cfg.content_key,
        infinite=False,
        valid=True,
        keep_tail=True,
    )

    if cfg.n_batches > 0:
        batches = []
        for data in iter(data_iterator):
            batches.append(data)
            if len(batches) == cfg.n_batches:
                break
    else:
        batches = list(iter(data_iterator))

    data_iterator.close()

    dummy_start = len(batches)
    len_data = reduce_scalar(len(batches), op='max')
    extra = int(len_data) - len(batches)
    if extra > 0:
        dummy_batch = batches[0] if len(batches) > 0 else data_iterator.dummy_batch(8)
        batches.extend([dummy_batch for _ in range(extra)])

    metric = 0.0
    n_toks = 0
    check_sync_freq = max(len_data // 10, 1)

    for i, batch in enumerate(batches):
        if i >= cfg.n_batches > 0:
            break

        x = torch.from_numpy(batch.x).cuda()
        y = torch.from_numpy(batch.y).cuda()
        mask = None if batch.mask is None else torch.from_numpy(batch.mask).cuda()
        if i % check_sync_freq == 0:
            check_batch_for_sync({"x": x, "y": y, "mask": mask})

        tok_loss = inference(model, x, y, multi_segments)
        if mask is not None:
            tok_loss = tok_loss * mask
            loss = tok_loss.sum()
            num_tokens = mask.sum()
        else:
            loss = tok_loss.sum()
            num_tokens = y.nelement()

        if i < dummy_start:
            metric += loss.item()
            n_toks += num_tokens

    tot_loss = reduce_scalar(metric, op='sum', group=get_data_parallel_group())
    tot_toks = reduce_scalar(n_toks, op='sum', group=get_data_parallel_group())
    return math.exp(tot_loss / tot_toks), tot_toks


def eval_likelihood(model: nn.Module, batch: Dict, task: ChoiceTask):
    assert isinstance(task, ChoiceTask)
    batch_metrics: List[Dict[str, float]] = []
    pad_tensor = torch.zeros((1, 1), dtype=torch.long)

    text_x = batch.get("text_x", pad_tensor).cuda()
    text_y = batch.get("text_y", pad_tensor).cuda()
    text_nll = inference(model, text_x, text_y, False)
    text_nll = text_nll.view(text_x.size()).sum(dim=-1)
    text_ntokens = (text_y != -100).sum(dim=-1)

    completion_x = batch.get("completion_x", pad_tensor).cuda()
    completion_y = batch.get("completion_y", pad_tensor).cuda()
    completion_nll = inference(model, completion_x, completion_y, False)
    completion_nll = completion_nll.view(completion_x.size()).sum(dim=-1)

    if "text_x" not in batch:  # padding example
        return batch_metrics

    for idx, ex in enumerate(batch["examples"]):
        start_idx = batch["completion_index"][idx]
        end_idx = batch["completion_index"][idx + 1]
        sample_metrics = task.evaluate(
            text_nll[start_idx:end_idx],
            ex["raw"],
            text_ntokens[start_idx:end_idx],
            batch["completion_text"][idx],
            completion_nll[start_idx:end_idx],
        )
        batch_metrics.append(sample_metrics)
        batch["examples"][idx]["metrics"] = sample_metrics
    return batch_metrics


def eval_generation(
    cfg: ValidConf,
    model: nn.Module,
    batch: Dict,
    task: GenerationTask,
    tokenizer: Tokenizer,
):
    assert isinstance(task, GenerationTask)
    batch_metrics: List[Dict[str, float]] = []
    if "nll" in task.metrics:
        pad_tensor = torch.zeros((1, 1), dtype=torch.long)
        text_x = batch.get("text_x", pad_tensor).cuda()
        text_y = batch.get("text_y", pad_tensor).cuda()
        nll = inference(model, text_x, text_y, False)
        nll = nll.view(text_x.size()).sum(dim=-1)
    torch.cuda.synchronize()
    start_time = time.time()
    max_gen_len = min(task.max_gen_len, cfg.gen_seq_len) if cfg.gen_seq_len > 0 else task.max_gen_len
    decode, _ = DECODERS[cfg.decoder]
    generation, nfes, sample_stats = decode(
        cfg, model, tokenizer, batch.get("prompt", None), task.max_text_len, max_gen_len,
    )
    torch.cuda.synchronize()
    generation_time = time.time() - start_time
    logger.info(f"Generation time: {generation_time:.2f}s")

    if "prompt" not in batch:  # padding example
        return batch_metrics

    for idx, g in enumerate(generation):
        pred = task.postprocess(g)
        sample_metrics = task.evaluate(pred, batch["examples"][idx]["raw"])
        if "nll" in task.metrics:
            sample_metrics["nll"] = nll[idx].item()
        sample_metrics.update(
            {"generation_time": generation_time, "nfes": nfes})
        if sample_stats is not None:
            sample_metrics.update(sample_stats[idx])
        batch_metrics.append(sample_metrics)
        batch["examples"][idx]["generation"] = pred
        batch["examples"][idx]["metrics"] = sample_metrics

    return batch_metrics


@torch.no_grad()
def task_evaluation(
    model: nn.Module,
    tokenizer: Tokenizer,
    task_name: str,
    cfg: ValidConf,
    dump_dir: str,
    dp_rank: int,
    dp_world_size: int,
    seed: int,
    verbose: bool = False,
):
    model.eval()
    metrics_ls = defaultdict(list)

    context_parallel_size = get_context_parallel_world_size()
    assert context_parallel_size == 1, f"task evaluation does not support context parallel: {context_parallel_size} > 1"

    task_name, task = get_task(cfg.tasks_root_dir, task_name, tokenizer)
    task_dir = os.path.join(cfg.tasks_root_dir, task_name)

    eval_path = os.path.join(task_dir, task.eval_file)
    data_iterator = TaskIterator(
        path=eval_path,
        batch_size=cfg.batch_size,
        task=task,
        world_rank=dp_rank,
        world_size=dp_world_size,
        seed=seed,
    )
    batches = list(data_iterator.batch_iterator())

    logger.info(
        f"Starting {task_name} evaluation on {len(batches)} batches of size {cfg.batch_size}..."
    )

    len_data = reduce_scalar(len(batches), op='max')
    extra = int(len_data) - len(batches)
    if extra > 0:
        batches.extend([{} for _ in range(extra)])

    if cfg.write_eval:
        reset_cur_data(
            dataset_name=f"{task_name}-{task.eval_file[:-6]}",  # rm .jsonl
            dump_dir=dump_dir,
            world_rank=dp_rank,
        )

    gpu_monitor = GPUMonitor()
    check_sync_freq = max(len_data // 10, 1)
    from tqdm import tqdm
    for i, batch in tqdm(enumerate(batches), total=len(batches), desc=f"Evaluating {task_name}"):
        if i % check_sync_freq == 0:
            check_batch_for_sync(batch)

        logger.debug(f"task {task_name} - batch #{i+1} / {len(batches)}")
        start = time.time()
        if isinstance(task, ChoiceTask):
            batch_metrics = eval_likelihood(model, batch, task)
            if verbose:
                logger.info(
                    f"batch - choice {i + 1}/{len(batches)} done in {time.time() - start:.03f}s "
                    f"gpu_monitor: {gpu_monitor.get_stats()}"
                )
        elif isinstance(task, GenerationTask):
            batch_metrics = eval_generation(
                cfg=cfg,
                model=model,
                batch=batch,
                task=task,
                tokenizer=tokenizer,
            )
            if verbose:
                logger.info(
                    f"batch- generation {i+1}/{len(batches)} done in {time.time() - start:.03f}s "
                    f"gpu_monitor: {gpu_monitor.get_stats()}"
                )
        else:
            raise RuntimeError(f"Unknown task type: {task}")

        if cfg.write_eval:  # if not padding example
            save_cur_data(
                data=batch.get("examples", []),
                dataset_name=f"{task_name}-{task.eval_file[:-6]}",  # rm .jsonl
                dump_dir=dump_dir,
                world_rank=dp_rank,
            )
        for m in batch_metrics:
            for key, value in m.items():
                metrics_ls[key].append(value)

    # use task.metrics to handle the case where n_processes > number of evaluation samples
    decoder_metrics = list(DECODERS[cfg.decoder][1]) if isinstance(task, GenerationTask) else []
    metrics = avg_dist_dict(
        task.metrics + ['generation_time', 'nfes'] + decoder_metrics, metrics_ls)

    if cfg.write_eval:
        logger.info(f"saving data in {dump_dir}")
        gather_and_save_data(
            dataset_name=f"{task_name}-{task.eval_file[:-6]}",
            dump_dir=dump_dir,
            world_rank=dp_rank,
            world_size=dp_world_size,
        )

    # majority voting for math
    is_output_rank = (
        dp_rank == 0
        and get_model_parallel_rank() == 0
        and get_context_parallel_rank() == 0
    )

    if cfg.write_eval and is_output_rank and isinstance(task, MATHTask):
        save_dir = Path(dump_dir) / "eval_results"
        save_path = save_dir / f"{task_name}-{task.eval_file}"
        assert save_path.exists()
        metrics.update(task.majority_voting(batch_paths=[save_path]))

    # pass@k for code tasks
    if cfg.write_eval and is_output_rank and isinstance(task, (HumanEvalTask, MBPPTask)):
        save_dir = Path(dump_dir) / "eval_results"
        save_path = save_dir / f"{task_name}-{task.eval_file}"
        assert save_path.exists()
        metrics.update(task.pass_k_acc(batch_paths=[save_path]))
    return metrics


@torch.no_grad()
def run_generations(
    model: nn.Module,
    tokenizer: Tokenizer,
    cfg: ValidConf,
    dump_dir: str,
    dp_rank: int,
    dp_world_size: int,
):
    context_parallel_size = get_context_parallel_world_size()
    assert context_parallel_size == 1, f"generation does not support context parallel: {context_parallel_size} > 1"

    # reload prompts
    logger.info(f"Evaluating generation on {cfg.prompt_path} ...")
    with open(cfg.prompt_path, "r") as f:
        lines = [json.loads(line.rstrip()) for line in f]
    logger.info(f"Reloaded {len(lines)} lines from {cfg.prompt_path}")

    FAKE_PROMPT = "FAKE"

    # pad / assign prompts to workers
    n_prompts = len(lines)
    n_per_worker = math.ceil(n_prompts / dp_world_size)
    n_pad = n_per_worker * dp_world_size - n_prompts
    prompts = [x["text"] for x in lines] + n_pad * [FAKE_PROMPT]
    a = n_per_worker * dp_rank
    b = n_per_worker * (dp_rank + 1)
    prompts = prompts[a:b]

    reset_cur_data(
        dataset_name="generations",
        dump_dir=dump_dir,
        world_rank=dp_rank,
    )
    # Create this rank's shard even if all of its prompts are padding, so the
    # gather finds one file per rank.
    save_cur_data(
        data=[],
        dataset_name="generations",
        dump_dir=dump_dir,
        world_rank=dp_rank,
    )
    for i, prompt in enumerate(prompts):
        decode, _ = DECODERS[cfg.decoder]
        res, nfes, _ = decode(cfg, model, tokenizer, [prompt], 256, cfg.gen_seq_len)
        assert len(res) == 1, len(res)
        output = tokenizer.decode(res[0], cut_at_eos=True)
        # Skip the FAKE padding prompts at the end of the global prompt list.
        if a + i < n_prompts:
            logger.info(f"[{a + i}/{n_prompts}]\nPrompt: {prompt}\nGeneration: {output}")
            save_cur_data(
                data=[{"prompt": prompt, "generation": output}],
                dataset_name="generations",
                dump_dir=dump_dir,
                world_rank=dp_rank,
            )

    # export generations
    gather_and_save_data(
        dataset_name="generations",
        dump_dir=dump_dir,
        world_rank=dp_rank,
        world_size=dp_world_size,
    )

    # export generation params
    gen_params = {
        "use_sampling": cfg.use_sampling,
        "temperature": cfg.temperature,
        "max_gen_len": cfg.gen_seq_len,
    }
    with open(Path(dump_dir) / "eval_results/gen_params.json", "w") as f:
        f.write(json.dumps(gen_params))


def run_all_evals(
    model: nn.Module,
    tokenizer: Tokenizer,
    cfg: ValidConf,
    multi_segments: bool,
    dump_dir: str,
    dp_rank: int,
    dp_world_size: int,
    is_master: bool,
    verbose: bool = False,
    seed: Optional[int] = None,
):
    assert 0 <= dp_rank < dp_world_size

    # The rank here is the data-parallel one, so this holds: every process in a
    # model-parallel group seeds identically, because they are shards of one
    # forward over one token tensor and the random canvas is part of that
    # tensor -- check_same_in_process_group would (rightly) refuse the batch
    # otherwise. Data-parallel ranks hold different questions, so they are
    # decorrelated on purpose.
    if seed is not None:
        torch_seed = different_seed_when_job_array(seed) + dp_rank
        logger.info(f"Setting torch seed to {torch_seed}")
        set_random_seed(torch_seed)

    logger.info("===== Starting all evaluations ...")
    scores = {}

    # eval mode
    model.eval()

    # perplexity evaluations
    logger.info("Running PPL evaluations ...")
    for path in cfg.ppl_files:
        logger.info(f"Evaluating PPL on {path} ...")
        ppl, n_tokens = eval_ppl(model, tokenizer, path, cfg, multi_segments, dp_rank, dp_world_size)
        logger.info(f"PPL on {path}: {ppl}, w. {n_tokens} tokens.")
        scores[f"ppl/{path}"] = ppl
        torch.cuda.empty_cache()

    # task evaluations
    logger.info("Running tasks evaluations ...")
    check_available_tasks(cfg.tasks)
    for task in cfg.tasks:
        fname = os.path.join(dump_dir, f"{task}.pkl")
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        logger.info(f"Evaluating on {task} ...")
        if os.path.exists(fname):
            logger.info(
                f"Found {task} metrics file: {fname}, loading on all rank and skipping reevaluation to save time"
            )
            # triggering creation of task instance as some static fields must be initialized for later use
            get_task(cfg.tasks_root_dir, task_name=task, tokenizer=tokenizer)
            with open(fname, "rb") as fin:
                metrics = pickle.load(fin)
        else:
            metrics = task_evaluation(
                model=model,
                tokenizer=tokenizer,
                task_name=task,
                cfg=cfg,
                dump_dir=dump_dir,
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
                seed=seed if seed is not None else 42,  # default seed = 42
                verbose=verbose,
            )
            if is_master:
                logger.info(f"On master, Dumping {task} metrics to file: {fname}")
                with open(fname, "wb") as fout:
                    pickle.dump(metrics, fout)

        log = " - ".join([f"{k}: {v:.2f}" for k, v in metrics.items()])
        logger.info(f"Results on {task}: {log}")
        for k, v in metrics.items():
            scores[f"task/{task}/{k}"] = v
        torch.cuda.empty_cache()

    # MMLU
    if "mmlu" in cfg.tasks_str.split(","):
        metrics = get_mmlu_scores(scores)
        log = " - ".join([f"{k}: {v:.2f}" for k, v in metrics.items()])
        logger.info(f"Results on mmlu: {log}")
        for k, v in metrics.items():
            scores[f"task/mmlu/{k}"] = v

    if "arabic_mmlu" in cfg.tasks_str.split(","):
        metrics = get_arabic_mmlu_scores(scores)
        log = " - ".join([f"{k}: {v:.2f}" for k, v in metrics.items()])
        logger.info(f"Results on arabic_mmlu: {log}")
        for k, v in metrics.items():
            scores[f"task/arabic_mmlu/{k}"] = v

    # generation tests
    if cfg.prompt_path:
        run_generations(
            model=model,
            tokenizer=tokenizer,
            cfg=cfg,
            dump_dir=dump_dir,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
        )

    logger.info("===== Finished all evaluations.")
    return scores
