"""
Context window probing task taken from:
https://github.com/gkamradt/LLMTest_NeedleInAHaystack
"""

from typing import Dict, List, Tuple
import re
import numpy as np
import json
import glob

from xllm.data.tokenizer import Tokenizer, build_tokenizer
from xllm.config import TokenizerConf
from xllm.eval.utils import exact_match_score, f1_score, normalize_answer
from xllm.eval.task.base import BaseTask, Example, GenerationTask, ChoiceTask
from xllm.eval.utils import classproperty
import os
import fire

MAX_LEN = 131072
CONTEXT_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 49152, 65536, 81920, 98304, 131072]
# CONTEXT_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]
DEPTHS = np.round(np.linspace(10, 100, num=15, endpoint=True)).astype(int)
RANDOM_NEEDLE_CITIES  = [
    'Chicago', 'Yangon', 'Antananarivo', 'Colombo', 'Almaty', 'Sydney', 'Chicago', 'Mexico City',
    'Seattle', 'Lagos', 'Amsterdam', 'Belgrade', 'Cairo', 'Baghdad', 'Damascus', 'Kigali', 'Dakar',
    'Dakar', 'Sofia', 'Kigali', 'Victoria', 'Tashkent', 'Mumbai', 'Barcelona', 'Almaty', 'Amman',
    'Toronto', 'Bratislava', 'Johannesburg', 'Thimphu', 'Bangkok', 'Santiago', 'Cairo', 'San Francisco',
    'Lagos', 'Amsterdam', 'Paris', 'Rabat', 'Santiago', 'Copenhagen', 'Madrid', 'Kigali',
    'Ho Chi Minh City', 'Sarajevo', 'Delhi', 'Istanbul', 'Ho Chi Minh City', 'Khartoum', 'Helsinki',
    'Doha', 'Istanbul', 'Kuala Lumpur', 'Budapest', 'Shanghai', 'Moscow', 'Los Angeles', 'Oslo',
    'Johannesburg', 'Berlin', 'Bangalore', 'Tokyo', 'Melbourne', 'Barcelona', 'Chicago', 'Port Louis',
    'Lisbon', 'Nairobi', 'Kampala', 'Lima', 'Maputo', 'Vancouver', 'Dubai', 'Khartoum', 'Jakarta',
    'Madrid', 'Yerevan', 'Beirut', 'Athens', 'Chicago', 'Paris', 'Bucharest', 'Copenhagen', 'Brussels',
    'Damascus', 'Seattle', 'Los Angeles', 'Yerevan', 'Victoria', 'Tunis', 'Astana', 'Seoul',
    'Buenos Aires', 'Bangkok', 'Colombo', 'Brussels', 'Khartoum', 'Doha', 'San Francisco', 'Vienna', 'Jakarta'
]


def clean_space(text):
    return re.sub(r"\s+", " ", text)


def read_files(directory):
    contexts = []
    for file in glob.glob(directory):
        with open(file, 'r') as f:
            context = clean_space(f.read())
            contexts.append(context)
    return " ".join(contexts)


def insert_needle(needle, tokens_context, depth, context_length, shift, enc):
    tokens_needle = enc.encode(needle, bos=False, eos=False)
    assert len(tokens_context) > context_length - len(tokens_needle) - shift

    assert enc.encode("hello", bos=False, eos=False) == enc.encode("hello.", bos=False, eos=False)[:len(enc.encode("hello", bos=False, eos=False))]
    period_tokens = enc.encode("hello.", bos=False, eos=False)[len(enc.encode("hello", bos=False, eos=False)):]
    # Reducing the context length for needle, prompt, and response.
    truncation_point = context_length - len(tokens_needle) - shift
    while truncation_point > 0 and tokens_context[truncation_point - 1] not in period_tokens:
        truncation_point = truncation_point - 1
    tokens_context = tokens_context[:truncation_point]

    # Inserting needle
    insertion_point = int(len(tokens_context) * (depth / 100))
    while insertion_point > 0 and tokens_context[insertion_point - 1] not in period_tokens:
        insertion_point = insertion_point - 1
    tokens_new_context = tokens_context[:insertion_point] + tokens_needle + tokens_context[insertion_point:]

    # Convert back to a string and return it
    new_context = enc.decode(tokens_new_context)
    return new_context


def build_task(doc_dir: str, tokenizer: Tokenizer, task_dir: str):
    context_lengths = CONTEXT_LENGTHS
    document_depth_percents = DEPTHS

    context = read_files(f"{doc_dir}/*.txt")
    tokens_context = tokenizer.encode(context, bos=False, eos=False)
    print(f"Total context length: {len(tokens_context)}")

    data_per_case = 16
    for length in context_lengths:
        for depth in document_depth_percents:
            print(f"context length: {length}, depth: {depth}%")
            data = []
            for i in range(data_per_case):
                passkey = np.random.randint(low=10000, high=100000)
                city = np.random.choice(RANDOM_NEEDLE_CITIES)
                needle = f"The special magic {city} number is {passkey}."
                answer = f"{passkey}."

                prompt = f"Q: What is the special magic {city} number?\n\nA: The magic number is"
                shift = len(tokenizer.encode(prompt, bos=False, eos=False)) + 64

                context_ = insert_needle(needle, tokens_context, depth, length, shift, tokenizer)
                context_ = clean_space(context_)
                final_prompt = "\n".join([context_, prompt])
                print(f"final prompt length: {len(tokenizer.encode(final_prompt, bos=True, eos=False))}")

                data.append({
                    "input": context_,
                    "prompt": prompt,
                    "output": answer
                })

            os.makedirs(f'{task_dir}/{length}_{depth}', exist_ok=True)
            with open(f'{task_dir}/{length}_{depth}/test.jsonl', 'w') as g:
                for d in data:
                    g.write(json.dumps(d) + "\n")


def visualize_results(resdir: str, savedir: str):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    sns.set_style()

    data = json.load(open(resdir))
    model_name = savedir.split("/")[-1].split(".")[0]

    data_f1 = {k.split("/")[2]: v for k, v in data.items() if k.endswith("f1")}

    task_names = list(data_f1.keys())
    context_lens = list(set([int(task.split("_")[0]) for task in task_names]))
    doc_depths = list(set([int(task.split("_")[1]) for task in task_names]))
    context_lens.sort()
    doc_depths.sort()

    doc_depths = [item for i, item in enumerate(doc_depths) if i % 3 != 0]
    context_lens = [item for item in context_lens if item <= 100000]

    results = list(data_f1.items())
    results = sorted(results, key=lambda x:list([int(i) for i in x[0].split('_')]))

    values = []
    for depth in doc_depths:
        for context_len in context_lens:
            values.append(data_f1[f"{context_len}_{depth}"])
    values = np.array(values).reshape(len(doc_depths), len(context_lens))

    fig, ax = plt.subplots()
    im = ax.imshow(values, cmap='RdYlGn')

    ax.set_xticks(np.arange(len(context_lens)), labels=context_lens, rotation=45, ha='center')
    ax.set_yticks(np.arange(len(doc_depths)), labels=doc_depths)
    ax.spines[:].set_visible(False)
    ax.grid(which="minor", color="w", linestyle='-', linewidth=2)


    ax.set_xticks(np.arange(values.shape[1]+1)-.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0]+1)-.5, minor=True)

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("Fact retrieval acc %", rotation=-90, va="bottom")

    plt.title(f'{model_name} \n Testing Context Window via "Needle In A HayStack"', fontsize=10)
    plt.xlabel('Context Length (# Tokens)', fontsize=10)
    plt.ylabel('Placed Fact Document Depth', fontsize=10)


    # # Set the x and y axis labels to match the image
    # x_labels = ['1K', '10K', '19K', '28K', '37K', '46K', '55K', '64K', '73K', '82K', '91K', '100K']
    # y_labels = ['25%', '50%', '75%', 'Bottom']
    # plt.xticks(np.arange(12) + 0.5, labels=x_labels, rotation=45, ha='center')
    # plt.yticks(np.arange(4) + 0.5, labels=y_labels)

    # # Add the additional text outside the heatmap (if required)
    # plt.text(13, 0.5, '100%\nAccuracy\nOf Retrieval', color='green', ha='center', va='center', fontsize=12)
    # plt.text(13, 1.5, '50%\nAccuracy\nOf Retrieval', color='orange', ha='center', va='center', fontsize=12)
    # plt.text(13, 2.5, '0%\nAccuracy\nOf Retrieval', color='red', ha='center', va='center', fontsize=12)

    # # Add lines to delineate the document depth sections if necessary
    # for y in [1, 2, 3]:
    #     plt.axhline(y, color='black')

    # Display the plot
    fig.tight_layout()
    fig.savefig(savedir)

class NeedleInHaystack(GenerationTask):
    dataset_dirs = ["needle_in_haystack"]
    metrics = ["em", "f1"]
    eval_file = "test.jsonl"
    max_text_len: int = MAX_LEN
    max_gen_len: int = 8

    sep = "\n\n"
    fewshot_mode: str = "random"
    n_fewshot: int = 0

    def postprocess(self, tokens: List[int]) -> str:
        generation = self.tokenizer.decode(tokens, cut_at_eos=True)
        generation = generation.split("\n")[0].strip()
        return generation

    def textify_example(self, example: Example) -> str:
        prompt = self.get_prompt(example)
        target = self.get_target(example)
        # make sure this matches how the prompt + target is constructed
        return f"{prompt} {target}"

    def get_prompt(self, example: Example) -> str:
        input_str = example["input"].strip()
        prompt = example["prompt"].strip()
        return f"{input_str}\n{prompt}"

    def get_target(self, example: Example) -> str:
        target = example['output'].strip()
        return target

    def evaluate(self, prediction, example):
        ground_truths = [self.get_target(example)]
        metrics = {
            "em": 100 * exact_match_score(prediction, ground_truths, normalize_answer),
            "f1": 100 * f1_score(prediction, ground_truths, normalize_answer),
        }
        return metrics

    @classproperty
    def get_sub_tasks(cls) -> Dict[str, "NeedleInHaystack"]:
        tasks = {
            k: v for k, v in BaseTask.tasks.items()
            if k.startswith("needle_in_haystack") and v is not NeedleInHaystack
        }
        return tasks


for ctx_length in CONTEXT_LENGTHS:
    for depth_percent in DEPTHS:
        task_cls = type(
            f"NEEDLE-{ctx_length}-{depth_percent}",
            (NeedleInHaystack,),
            {"dataset_dirs": [f"needle_in_haystack/{ctx_length}_{depth_percent}"]},
        )


if __name__ == "__main__":
    np.random.seed(42)
    tokenizer_path = "/home/xuezhema/explore/datasets/tokenizers/llama2/tokenizer_final_32k.minus_inf_ws.model"
    tokenizer = build_tokenizer(TokenizerConf(path=tokenizer_path, type="llama2"))
    docs_path = "/home/xuezhema/explore/datasets/long_eval/needle/essays"
    build_task(docs_path, tokenizer, "/home/xuezhema/explore/datasets/long_eval/needle_in_haystack")

    # fire.Fire(visualize_results)
    # python -m src.eval.task.needle_in_haystack --resdir /fsx-llm/xwhan/xldumps/lcx/needle/longllama_100k_7b_sparse/results.json --savedir ./debug/longllama_100k_sparse.png
