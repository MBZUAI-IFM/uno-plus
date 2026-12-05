# Eval progress (MoVA-36B LoRA prod-16node)

## Milestone 1 (jobs started 12:34 UTC Oct 3)
- Snapshots verified (config.json present, 161G each): runs/eval-snapshots/checkpoint_0000072, checkpoint_0000108. DELETE when evals finish.
- evalsys_chat_tasks.py smoke-tested (chat-template prompt, strict \boxed scoring, AIME leading-zero ok). Registered via evalsys_eval_entry.py (added import).
- Helper: mova_build/evalsys_submit_math.sh <ckpt> <label>  -> 1-node job per task (aime24c, aime25c BS=32; math500c_s200 BS=50), greedy, WINDOW=2, GENLEN=6144, WRITE_EVAL=true.
  (Bug fixed: first submit used --export=K=V list; commas split TASKS=aime24c,aime25c -> only aime24c ran.)
- Jobs (outputs runs/eval-results/<label>/<step>_win2_<task>/results.json, logs in runs/eval-results/<label>/logs/):
  | label | aime24c | aime25c | math500c_s200 |
  | base-control | 2580456 | 2580463 | 2580457 |
  | prod-0000072 | 2580458 | 2580464 | 2580459 |
  | prod-0000108 | 2580460 | 2580465 | 2580461 |
  (log names *_aime24c_aime25c.log actually ran aime24c only)
- NFE/token ~= results nfes / GENLEN (decode loop runs to end_pos regardless of EOS; acceptance is min over the batch).

## Milestone 2
- Added mova_build/evalsys_lora_only_reload.py (imported by eval entry): eval reload of LoRA-only ckpts = base from base_model_dir + LoRA keys, same helpers as trainer resume. Full ckpts take the original path. NOT yet GPU-tested; test on first LoRA-only prod ckpt (144).
- 12:45 UTC: prod ckpt 144 is LoRA-only (21G, 672 keys). Snapshot runs/eval-snapshots/checkpoint_0000144 (cp -al). Job 2580475 = prod-0000144 aime24c (tests LoRA-only reload; look for EVALSYS_LORA_ONLY in log).
- Summarize: $PY mova_build/evalsys_summarize.py  (table from runs/eval-results)

## Milestone 3 (13:35 UTC) -- KEY FINDING: LoRA evals are invalid, cancelled
- Every LoRA ckpt (72, 108; 144 path same) decodes garbage from token 1 ("a a a", "( ( (", " [ [ ["), also at WINDOW=1 (diag job 2580654, runs/eval-results/diag). Base control is fine.
- Cause: training applies LoRA ONLY on the noisy draft block (train_mova_xllm_lora_sharded.py ~l.917 lora_mask: prompt=0, noisy=1, clean=0; teacher = base). xllm/generation.py runs LoRA on every position incl. prompt prefill and committed KV -> off-distribution. Not evidence of model collapse.
- Need a LoRA-masked decoder (prefill/committed tokens LoRA off; draft block LoRA on; ideally verify with base = lossless self-speculative, then accuracy == base and the metric is accepted tokens/forward).
- Cancelled: 2580459 2580461 2580464 2580465 2580475 2580654 (2580458/60/56/63 had already finished).
- Valid: base-control aime24c 56.7 (17/30), aime25c 46.7 (14/30), GENLEN 6144 truncates ~half (finished 57%/43%).
- Still running: 2580457 base-control math500c_s200 (ETA ~15:45 UTC); will crash in gather after writing eval_results/math500c_s200-test.jsonl -> use evalsys_summarize.py.
- Fixed in evalsys_eval_entry.py (for new jobs): replica write race (only real dp0 writes samples; tolerate double remove) -> results.json now written.
- Snapshots kept for the masked-decoder eval: eval-snapshots/checkpoint_0000072 (161G), _0000108 (161G), _0000144 (21G, LoRA-only). Delete when done.

## Milestone 4 (17:45 UTC) -- LoRA-draft-masked decoder
- New: mova_build/evalsys_masked_generate.py, enabled from evalsys_eval_entry.py only when EVALSYS_DECODE_MODE is set
  (ar | verified | unverified | diag). EVALSYS_DRAFT_BS defaults to the staged training block size at the ckpt step (all ckpts <=3124 -> 2).
  Fused single forward per step: clean slots (LoRA off, base) + noisy draft branches (LoRA on, uniform-random tokens), explicit attention mask,
  own KV buffer with per-row validity (only accepted clean KV becomes valid; noisy/rejected KV never visible). Per-sample metrics added:
  nfe_seq, tok_per_fwd, mean_accepted_drafts. Loop is collectively synchronised (all-reduce), so EVALSYS_REPLICATE=0 (dp-split) is safe.
- FINDING: TransformerMoVABlock/MOVAttention never pass discard_kv_length to _InnerAttention -> xllm Jacobi decoder (WINDOW>=2) keeps
  rejected-guess KV for MoVA. The earlier base-control WINDOW=2 numbers (AIME24 56.7, AIME25 46.7) come from that leaky decoder.
- Snapshot: runs/eval-snapshots/checkpoint_0001116 (cp -al of newest prod ckpt, LoRA-only, 21G). Eval points: 72, 108, 144, 1116.
- Diag jobs (GENLEN 512, aime24c, mode=diag, dp-split): 2581015 (ckpt 1116), 2581016 (ckpt 72); logs runs/eval-results/masked-diag/logs.
- User request: Math-500 for every model/mode incl base control (full 500 if throughput allows, else s200 + say so).
- 18:45 UTC fixes: (1) adopt cache returned by model() (FSDP input cast copies the list); (2) explicit GQA attention instead of SDPA;
  (3) BUG fixed: valid-slot scatter index was [1,C] -> only row 0 got its accepted KV marked valid.
  debug job 2581064: batched masked AR == B=1 masked AR == no-cache flash greedy, token-exact (3 rows x 16 tok).
- diag 2581068 (ckpt 1116, GENLEN 384, B=8/rank): AR ok; unverified 2.98 tok/fwd, text semi-coherent but degenerate (dup tokens);
  verified 2.59 tok/fwd but != AR from tok 2-10; verified_nolora (same loop, LoRA off) == AR exactly on 4/8 rows (others: 0.125-margin ties)
  -> LoRA on noisy rows leaks into clean-row outputs somewhere. Leak probe job 2581098 (EVALSYS_DECODE_MODE=leak) hooks modules.
- Prod: base-control AR full set submitted: job 2581090 -> runs/eval-results-masked/base-control-ar (aime24c, aime25c, math500c FULL 500; dp-split BS 64).
  Throughput estimate says full Math-500 fits (AR ~2.8h/job, verified ~2h, unverified ~1.4h) -> using math500c (500) for all.
- 19:05 UTC ROOT CAUSE #2 (xllm, not decoder): torch.utils.checkpoint(use_reentrant=False) skips context_fn when grad is off, so under
  inference_mode every checkpointed layer (layerwise_ckpt, 2 of every 3 layers) ignores lora_mask and applies LoRA to ALL rows.
  Decoder now sets model.module.layerwise_ckpt=False while decoding. Leak probe 2581107: clean-row logits maxdiff 0 (LoRA-on-noisy vs off).
  (Same issue would affect any no-grad forward with lora_mask in the trainer, e.g. a validation pass.)
- diag 2581108 (ckpt 1116, after fix): verified 2.55 tok/fwd, == AR on 2/8 rows (384 tok); other first-mismatches at AR top2 margin 0.0-0.25
  (bf16 ties; LoRA-off control flips at same margins). unverified 2.98 tok/fwd, coherent reasoning w/ occasional duplicated tokens.
- PROD jobs (all: aime24c, aime25c, math500c FULL 500, greedy, GENLEN 6144, dp-split BS 64, bs=2 for all ckpts):
  base-control ar 2581090 | unverified: 72 2581132, 108 2581133, 144 2581134, 1116 2581135 | verified: 72 2581136, 108 2581137, 144 2581138, 1116 2581139 (afterany 2581132)
  outputs runs/eval-results-masked/<label>-<mode>/<step>_win1_aime24c_aime25c_math500c/eval_results/*.jsonl ; logs .../logs/<jobid>.log
- 19:25 UTC: 2581132 (72 unverified) crashed in AIME scoring: int() of a 17004-digit number (py int-str limit) on rank0 -> hang. Fixed in
  evalsys_eval_entry.py (sys.set_int_max_str_digits(0) + scorer exceptions -> acc 0, logged "EVALSYS scorer exception").
  Resubmitted 72 unverified as 2581177 (afterany 2581133). Running jobs loaded old code: if any crashes the same way, rm its out dir and resubmit.
  Summaries: $PY mova_build/evalsys_summarize_masked.py
- 20:55 UTC: 144/1116 unverified done (2581134, 2581135). 2581177 (72 unverified) released early (dependency removed; 7 nodes in use).
  Partial: base AR aime24c 70.0 / aime25c 53.3 (masked AR; earlier 56.7/46.7 came from the leaky WINDOW=2 Jacobi decoder).
  verified tok/fwd rises with step (aime24c: 72 2.38, 108 2.40, 144 2.45, 1116 2.56). Verified text diverges from base AR after ~2-3% of tokens
  (bf16 tie flips; same for LoRA-off control), so verified acc = base greedy up to rounding noise (n=30 -> +-10 pts).
  unverified: 1116 math500c 44.6% (trunc 63%), 144 25.6%; AIME 0-17%. Unverified outputs often emit <|ifm|im_end|> but not EOS -> run on.
- 21:40 UTC coordinator: treat <|ifm|im_end|> as stop for all modes. Added mova_build/evalsys_rescore_imend.py (rescore from saved JSONLs,
  raw vs cut-at-first-im_end, truncation both ways, % im_end-without-EOS). Run from duo3-hf-bbq: $PY mova_build/evalsys_rescore_imend.py
  Effect: base & verified 0% im_end-without-EOS (no change); unverified 0-14% (math500c acc +0.4..+2.0, trunc -7..-14 pts).
  Decoder now also logs nfe_to_stop/tok_to_stop (first EOS or im_end) for future runs (running jobs don't have it).

## Milestone 5 (22:30 UTC) -- DONE
- All 9 jobs completed (2581090, 2581133-2581139, 2581177). Tables: $PY mova_build/evalsys_summarize_masked.py ; im_end-stop rescoring:
  (cd duo3-hf-bbq && $PY ../mova_build/evalsys_rescore_imend.py).
- Headline (math500c full 500): base AR 91.4; verified 91.4-92.0 at 2.43/2.48/2.50/2.61 tok/fwd (72/108/144/1116);
  unverified 15.4/23.8/25.6/44.6 (raw) -> 15.6/24.2/27.6/45.6 (@im_end), always ~3.0 tok/fwd.
- Snapshots deleted (eval-snapshots/ now empty). To eval a new prod ckpt:
    cp -al runs/prod-16node/checkpoints/checkpoint_N runs/eval-snapshots/checkpoint_N
    mova_build/evalsys_submit_masked.sh $PWD/runs/eval-snapshots/checkpoint_N prod-N verified   (and ... unverified)
  block size auto = staged schedule at step N (2 until 3124, 4 until 6249, 8 after). Remove a stale out dir before rerunning (.pkl cache).

## Milestone 6 (Oct 4) -- ckpt 4320 (STAGE 2, bs=4)
- Snapshot runs/eval-snapshots/checkpoint_0004320 (made by coordinator). config idlm.block_size=4, steps 9375 -> auto bs=4.
- Decoder: added per-row acceptance histogram (acc_hist, m=0..bs) to stats + DIAG log. Code is parametric in bs (C=bs+1, W=C+(bs+1)*bs=25).
- Diag job 2583749 (aime24c, GENLEN 384, B=8/rank, mode=diag) -> runs/eval-results/masked-diag/logs/2583749_0004320.log
- Diag 2583749 CLEAN at bs=4: log "bs=4"; verified 3.68 tok/fwd, acc_hist dominated by m=4 (~55%), ==AR on 4/8 rows (others diverge at
  AR top2 margin 0.0-0.25 = bf16 ties); unverified 384 tok in 78 fwd = 1+4/fwd exactly, mostly coherent text with some loops.
- Full set submitted (aime24c,aime25c,math500c; GENLEN 6144; dp-split BS 64): verified 2583781, unverified 2583782,
  verified forced bs=2 (EVALSYS_DRAFT_BS=2, label prod-0004320bs2) 2583783. New stats nfe_to_stop/tok_to_stop/acc_hist logged.
- 08:20 UTC Oct 4 DONE: 2583781 (verified bs4, 1:31), 2583782 (unverified bs4, 0:59), 2583783 (verified bs2, 1:52), all COMPLETED.
  math500c: verified bs4 91.6% @ 3.80 tok/fwd (3.73 to stop; m=4 accepted 55% of verifies); verified bs2 92.6% @ 2.66 (1116: 2.61);
  unverified bs4 22.8% (trunc 97% raw / 89.6% @im_end), 5.0 tok/fwd -- repetition collapse (loops), not a decoder bug.
  AIME24/25: verified bs4 56.7/50.0, bs2 73.3/53.3, unverified 3.3/3.3. Tables: (cd duo3-hf-bbq && $PY ../mova_build/evalsys_rescore_imend.py)
  rescorer now prints tpf@stop and acceptance histogram. Snapshot checkpoint_0004320 deleted.

## Milestone 7 (Oct 4) -- ckpt 6228 (end of stage 2, bs=4) + CODE benchmarks
- Data: HF openai/openai_humaneval (164) -> eval/tasks/humanevalc/test.jsonl; google-research-datasets/mbpp "full" test (500) -> eval/tasks/mbppc/test.jsonl
  (raw copies in eval/tasks/{human_eval_raw,mbpp_raw}); humanevalc_s16 = first 16 (diag only).
- mova_build/evalsys_code_tasks.py: chat-template prompts (ask for one ```python block), generation only; metrics has_code/finished/gen_tokens.
  pass@1 scored OFFLINE by mova_build/evalsys_score_code.py with xllm.eval.utils.is_valid_code unchanged (5 s timeout), in a cpuonly
  Slurm job: that executor is reliability_guard only ("NOT a security sandbox"), so it is kept out of the GPU jobs. Validated on canonical
  solutions: HumanEval 40/40 (full fn and body-only), MBPP 40/40, no-code 0/40.
- Decoder: EVALSYS_STOP_IMEND=1 also stops at <|ifm|im_end|> (used for all Milestone 7 jobs).
- Diag 2585007 (ckpt 6228, humanevalc_s16, GENLEN 2048, mode=diag).
- Diag 2585007: decoder OK at bs=4 on code (verified/AR mismatches only at AR top2 margin 0.0-0.125 = bf16 ties; HE acc_hist m=4 dominant
  on 3/4 rows, verified 3.39 tok/fwd; unverified 1+4/fwd, degenerate text). BUG found+fixed: _ChatMixin._render prepends the MATH \boxed
  instruction -> code prompts now use their own _render (verified locally: no 'boxed' in rendered prompts). Diag AR hit 2048 on some rows ->
  GENLEN 6144 (= math setting) for code too.
- PROD (all EVALSYS_STOP_IMEND=1, greedy, GENLEN 6144, dp-split): base-control-code ar [humanevalc,mbppc; BS128] 2585071 |
  6228 verified bs4 [humanevalc,mbppc,math500c,aime24c,aime25c] 2585072 | 6228 verified bs2 (prod-0006228bs2) [humanevalc,mbppc,math500c] 2585073 |
  6228 unverified bs4 [math500c,humanevalc] 2585074.  After they finish: cpuonly job running evalsys_score_code.py (pass@1), and
  (cd duo3-hf-bbq && $PY ../mova_build/evalsys_rescore_imend.py) for math.
- 2585071 (base AR code, BS=128) finished humanevalc, then OOM in mbppc prefill (eager fp32 attention over B=125 x long MBPP prompts).
  Resubmitted mbppc only, BS=64: 2585209 (same label base-control-code-ar; new dump dir *_win1_mbppc). Use BS<=64 with this decoder.
- 2585072 (6228 verified bs4) finished humanevalc then OOM in mbppc prefill (B=64, W=25 KV buffers + fp32 prefill scores).
  Decoder fix: query-chunked attention (QC=256; only prefills >256 tok change, bf16-rounding level) + KV margin 64*W (was 256*W).
  Resubmitted [mbppc,math500c,aime24c,aime25c] as 2585287 (new dump dir). Offline scorer works (cpuonly job 2585220; import-order fix).
- bs2 job 2585073 hung after same mbppc prefill OOM (old code); cancelled, resubmitted [mbppc,math500c] as 2585334.
- base MBPP 2585209 OOM'd on 2nd batch (old code); resubmitted with fixed decoder as 2585395.
- 18:45 UTC DONE. Final jobs: base code AR 2585071 (humanevalc) + 2585395 (mbppc); 6228 verified bs4 2585072 (humanevalc) + 2585287
  (mbppc, math500c, aime24c, aime25c); 6228 verified bs2 2585073 (humanevalc) + 2585334 (mbppc, math500c); 6228 unverified bs4 2585074.
  Code pass@1 (cpuonly 2585720): base HE 90.9 / MBPP 86.8; 6228 v-bs4 93.9 / 87.0; v-bs2 90.9 / 89.0; unverified-bs4 HE 0.0.
  Pooled tok/fwd to stop (verified): bs4 math500 3.76 (4320: 3.73), HE 3.02, MBPP 3.18; bs2 math500 2.64, HE 2.34, MBPP 2.45.
  Full-accept (m=bs) share: bs4 math 56% vs HE 35% / MBPP 39%; bs2 math 77% vs HE 60% / MBPP 66%.
  NOTE: with EVALSYS_STOP_IMEND=1 'finished'(EOS) is ~0 -> use trunc@im_end columns (rescore_imend / score_code already do).
  Snapshot checkpoint_0006228 deleted.

## Milestone 8 (Oct 5) -- ckpt 8640 (STAGE 3, bs=8), VERIFIED ONLY (unverified dropped by user)
- Snapshot runs/eval-snapshots/checkpoint_0008640 (coordinator, 23:49 UTC). config block_size 8 -> auto bs8.
- Decoder: KV margin now min(64*W, 2048) (bs8 window W=81 would need ~80GB KV at B=64; bs2/bs4 unchanged).
- wm QOS at 240 running nodes (cap 235) at submit -> jobs PENDING QOSGrpNodeLimit (prod 2586246 untouched).
- Jobs (EVALSYS_STOP_IMEND=1, greedy, GENLEN 6144, dp-split BS64, tasks humanevalc,mbppc,math500c,aime24c,aime25c):
  prod-0008640-verified (bs8) 2587152 | prod-0008640bs4-verified 2587153 | prod-0008640bs2-verified 2587154
  Then: sbatch mova_build/evalsys_score_code.sbatch (code pass@1); (cd duo3-hf-bbq && $PY ../mova_build/evalsys_rescore_imend.py) (math).
- 01:40 UTC: all 3 running (bs2 started late, QOS). First HE batch: bs8 4.22 tok/fwd @ 697 ms/fwd, bs4 3.39 @ 662 ms/fwd. No OOM at bs8 B=41.
- 04:25 UTC DONE: 2587152 (bs8, 3:35), 2587153 (bs4, 2:54), 2587154 (bs2, 3:33) COMPLETED; code scored by cpuonly 2588203.
  tok/fwd to stop (bs2/bs4/bs8): math500 2.64/3.75/4.94, aime24 2.56/3.57/4.67, aime25 2.55/3.48/4.29, HE 2.33/3.13/3.49, MBPP 2.42/3.12/3.84.
  ms/fwd: bs2,bs4 flat 635-682; bs8 655-697 at B<=41 but 731-1483 at B~64 (eager attention over W=81 window + compaction every ~25 steps)
  -> wall speedup vs AR (377-393 ms): math500 1.57/2.21/2.38x, aime24 1.52/2.05/2.63x, aime25 1.53/2.04/2.49x, HE 1.31/1.81/1.91x, MBPP 1.44/1.81/1.23x.
  Accuracy at base level for all bs (math500 92.2-92.4, HE 88.4-93.9, MBPP 87.6-88.6). Snapshot checkpoint_0008640 deleted.

## Milestone 9 -- ckpt 9375 (final), VERIFIED ONLY
- Question: did the last ~700 steps (unshuffled data: code ~0-1949, math ~1949-8672, science ~8672-9375) hurt math/code drafting?
- Snapshot runs/eval-snapshots/checkpoint_0009375 (config block_size 8 -> auto bs8). KEEP (do not delete).
- Same tooling/code as Milestone 8 (evalsys_masked_generate.py unchanged since Oct 4 23:50; no duo3-hf-bbq .py changed since).
- Jobs (EVALSYS_STOP_IMEND=1, greedy, GENLEN 6144, dp-split BS64, WANDB_MODE=disabled, tasks humanevalc,mbppc,math500c,aime24c,aime25c):
  prod-0009375-verified (bs8) 2594887 | prod-0009375bs4-verified (EVALSYS_DRAFT_BS=4) 2594888 | prod-0009375bs2-verified (EVALSYS_DRAFT_BS=2) 2594889
  wm QOS at 242 running nodes (cap 235) at submit -> may pend.
- RESULT (Oct 6): NO regression vs 8640. tok/fwd@stop 9375 vs 8640:
  bs8 math500 5.03 vs 4.94 | aime24 4.63 vs 4.67 | aime25 4.35 vs 4.29 | HE 3.58 vs 3.49 | MBPP 4.04 vs 3.84
  bs4 math500 3.76 vs 3.75 | aime24 3.59 vs 3.57 | aime25 3.46 vs 3.48 | HE 3.05 vs 3.13 | MBPP 3.20 vs 3.12
  bs2 math500 2.64 vs 2.64 | aime24 2.58 vs 2.56 | aime25 2.55 vs 2.55 | HE 2.34 vs 2.33 | MBPP 2.44 vs 2.42
  Acc at base level (math500 91.2-92.2; HE 91.5-93.9; MBPP 86.6-88.8). Code scoring job 2596261 (cpuonly).
