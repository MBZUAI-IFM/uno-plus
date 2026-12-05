import re
from typing import List, Tuple
from xllm.eval.task.base import Example, GenerationTask, ChoiceTask

# Data Example
# {
#     "context": "...",
#     "question": "...",
#     "choice_A": "...",
#     "choice_B": "...",
#     "choice_C": "...",
#     "choice_D": "...",
#     "answer": "A"
# }

MAX_LEN = 130000

# no cot, no rag, with context version
class LongBenchV2Task(GenerationTask):
    dataset_dirs = ["longbench_v2"]
    metrics = ["acc"]
    eval_file = "test.jsonl"
    max_text_len: int = MAX_LEN
    max_gen_len = 128
    template = """Please read the following text and answer the question below.

$DOC$

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""
    
    sep = "\n\n"
    n_fewshot: int = 0
    
    def postprocess(self, tokens: List[int]) -> str:
        generation = self.tokenizer.decode(tokens, cut_at_eos=True)
        generation = generation.strip()
        generation = generation.replace('*', '')
        match = re.search(r'The correct answer is \(([A-D])\)', generation)
        if match:
            return match.group(1)
        else:
            match = re.search(r'The correct answer is ([A-D])', generation)
            if match:
                return match.group(1)
            else:
                return None

    def textify_example(self, example: Example) -> str:
        prompt = self.get_prompt(example)
        target = self.get_target(example)
        return f"{prompt} {target}"

    def get_prompt(self, example: Example) -> str:
        context = example["context"].strip()
        question = example["question"].strip()
        choiceA = example["choice_A"].strip()
        choiceB = example["choice_B"].strip()
        choiceC = example["choice_C"].strip()
        choiceD = example["choice_D"].strip()
        
        prompt = self.template.replace('$DOC$', context).replace('$Q$', question).replace('$C_A$', choiceA).replace('$C_B$', choiceB).replace('$C_C$', choiceC).replace('$C_D$', choiceD)
        input_ids = self.tokenizer.encode(prompt, bos=True, eos=False)
        
        if len(input_ids) > MAX_LEN:
            input_ids = input_ids[:MAX_LEN//2] + input_ids[-MAX_LEN//2:]
            prompt = self.tokenizer.decode(input_ids)
        return f"{prompt}"

    def get_target(self, example: Example) -> str:
        target = example['answer'].strip()
        return target

    def evaluate(self, prediction, example):
        def compute_acc(pred, label):
            return 100.0 * (pred == label)
        
        ground_truth = self.get_target(example)
        metrics = {
            "acc": compute_acc(prediction, ground_truth),
        }
        return metrics
    


# One GPU will cause OOM
# class LongBenchV2Task(ChoiceTask):
#     dataset_dirs = ["longbench_v2"]
#     n_fewshot = 0
#     sep = " "
#     eval_file = "test.jsonl"
#     max_gen_len = 128
#     max_text_len = MAX_LEN
#     context_format = "{context} Question: {question} Answer:"

#     def textify_example(self, example: Example) -> str:
#         context = self.context_format.format_map(example)
#         answer = self.choices(example)[self.label(example)]
#         return f"{context} {answer}"

#     def get_text_completion(self, example: Example) -> List[Tuple[str, str]]:
#         context = self.context_format.format_map(example)
        
#         prompts = []
        
#         for c in self.choices(example):
#             prompt = f"{context} {c}"
#             input_ids = self.tokenizer.encode(prompt, bos=False, eos=False)
            
#             if len(input_ids) > MAX_LEN:
#                 input_ids = input_ids[:MAX_LEN//2] + input_ids[-MAX_LEN//2:]
#                 prompt = self.tokenizer.decode(input_ids) 
#             prompts.append(prompt)
            
#         return [(p, c) for p, c in zip(prompts, self.choices(example))]

#     def label(self, example: Example) -> int:
#         mapping = {"A": 0, "B": 1, "C": 2, "D": 3}
#         return mapping[example["answer"]]

#     def choices(self, example: Example) -> List[str]:
#         return [example[f"choice_{c}"] for c in ["A", "B", "C", "D"]]
