# Evaluation Task Notes

`python -m xllm.eval` runs the tasks named in `--valid.tasks_str` (empty by default, so always pass it), reading each task's data from `--valid.tasks_root_dir/<task>`. A typical full list:

```bash
tasks="boolq,hellaswag,nq,piqa,siqa,winogrande_1.1,obqa,arc_easy,arc_challenge,race_middle,race_high,copa,mmlu,arabic_mmlu,tqa,gsm8k,bbh,drop,mmlu_pro,human_eval,mbpp"
```

These tasks cover a wide range of abilities, including:

- Reading comprehension: boolq, race_middle, race_high, drop

- Commonsense reasoning: piqa, siqa, hellaswag, winogrande_1.1, copa

- Knowledge / QA: nq, obqa, mmlu, arabic_mmlu, tqa

- Mathematical reasoning: gsm8k

- Multi-step reasoning: bbh

- Code generation: human_eval, mbpp

## Notes on Excluded / Special Tasks
Some tasks are excluded from default evaluation or require special handling due to their extreme difficulty or long runtime.

### Not recommended for 1B-scale models
The following tasks are too difficult for 1B-scale models and usually produce very poor performance:

- gpqa_main
- gpqa_diamond


It is recommended to skip them for small models.

### Extremely time-consuming tasks
These tasks are very slow to evaluate and may take hours to finish, it is recommended to run them offline.

- bbh_cot

- mmlu_pro_cot

- math



### Special Evaluation Setup (pass@k for Code Tasks)
For code generation tasks, you can use pass@k instead of standard greedy evaluation. Do not forget to set the generation config to sampling mode, and it is recommended to run these evaluations offline.

human_eval, mbpp

Request it through the task name, e.g. `k=5`:

```bash
--valid.tasks_str human_eval_k=5,mbpp_k=5
```
