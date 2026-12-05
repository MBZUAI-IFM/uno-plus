## Environment
```
pip install transformers==4.57.3 accelerate fire
```

## Conversion
```
python xllm_bridges/huggingface/xllm_to_hf_main.py \
  --xllm_dir "$XLLM_DIR" \
  --tokenizer_dir "$TOKENIZER_DIR" \
  --save_dir "$HF_SAVE_DIR" \
  --layers_per_load 32
```
`--layers_per_load` is optional for saving CPU memory. 

## Validating Conversion

Print out and compare logprobs for the same document with the XLLM and HuggingFace models separately.

### Single-GPU Models
No need conversion.
```
python xllm_bridges/huggingface/validate.py \
	--xllm_dir /path/to/single_gpu/xllm/checkpoint \
	--tokenizer_dir /path/to/tokenizer
```
* Make sure the model runs on a single GPU, e.g., `Qwen/Qwen3-30B-A3B` on a H200 is doable. 

### Multi-GPU/Node Models

[Conversion](#conversion) should be completed in advance.

#### Print Xllm logprobs
```
#!/bin/bash
#SBATCH --job-name=xllm_logprobs
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm-xllm.out
#SBATCH --error=slurm-xllm.err

# Checkpoint paths
XLLM_DIR="/path/to/xllm/checkpoint"
TOKENIZER="/path/to/tokenizer"

srun python -u xllm_bridges/huggingface/get_xllm_logprobs.py  \
  --xllm_dir=$XLLM_DIR \
  --tokenizer_dir=$TOKENIZER \
  --model_parallel_size=8
```
* Make sure to update paths of `XLLM_CKPT` & `TOKENIZER`.

#### Print HuggingFace Logprobs
```
#!/bin/bash
#SBATCH --job-name=hf_logprobs
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --gpus-per-task=8
#SBATCH --mem=0                 # total memory per node (4 GB per cpu-core is default)
#SBATCH --gres=gpu:8             # number of gpus per node
#SBATCH --output=slurm-hf.out
#SBATCH --error=slurm-hf.err

# Get the IP address of the first node for rendezvous
MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n 1)
MASTER_PORT=29500 # Choose an available port

HF_DIR="/path/to/huggingface/checkpoint"

srun torchrun \
  --nnodes=$SLURM_NNODES \
  --nproc_per_node=$SLURM_GPUS_ON_NODE \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  xllm_bridges/huggingface/get_hf_logprobs.py --ckpt_dir $HF_DIR
```
* Make sure to update paths of `HF_DIR`.
