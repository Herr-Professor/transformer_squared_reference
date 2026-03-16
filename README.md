# Transformer² Reference Implementation
## An Engineering Report on SVF, Two-Pass Prompt Adaptation, and Real Runtime Validation

**Authoring context:** this repository was built as a clean, readable reference implementation of the core ideas in [Transformer-Squared: Self-adaptive LLMs](https://arxiv.org/abs/2501.06252), with scope restricted to:

- Singular Value Fine-tuning (SVF)
- Two-pass prompt-based adaptation
- A single `math` expert
- HuggingFace `AutoModelForCausalLM` compatibility
- Apple Silicon / MPS support

This README is intentionally written as a compact research-style engineering report on what has been implemented, what was actually run, what failed under real conditions, and what was changed to make the system work.

## Abstract

This is a reference implementation of the core Transformer² ideas centered on Singular Value Fine-tuning (SVF) and Strategy A prompt-based dispatch. The implementation replaces each `nn.Linear` with an SVD-based wrapper that freezes `U`, `Σ`, and `Vᵀ`, and learns only a multiplicative singular-value vector `z`. A two-pass inference pipeline first classifies a prompt into `math` or `others`, then conditionally applies a math expert before final generation.

The report also documents real runtime validation on Apple Silicon. Inference with the default `Qwen/Qwen2.5-Math-1.5B-Instruct` model was executed successfully on MPS after addressing two concrete runtime issues: broken Hugging Face Xet downloads and repeated per-token SVF reconstruction cost. Training with the same 1.5B model, however, exceeded the machine's MPS memory ceiling during the KL-regularized REINFORCE step. To validate the training and expert-checkpoint path end-to-end, a real fallback run was completed on `sshleifer/tiny-gpt2`, producing a non-identity expert checkpoint that was then loaded back into the model successfully.

## 1. Scope

### Included

- SVF layer: `W' = U (Σ ⊗ diag(z)) Vᵀ`
- `z = 1` initialization for identity behavior
- Model wrapper that patches linear layers automatically
- `load_expert` / `reset_expert` expert swapping
- Prompt-based dispatch using `\boxed{math}` and `\boxed{others}`
- Minimal REINFORCE + KL training loop on GSM8K
- MPS-first device handling with CPU fallback

### Excluded

- Full paper reproduction
- Multiple experts and expert mixtures
- Classifier expert
- CEM or few-shot adaptation
- Benchmarking infrastructure or full experiment sweeps

## 2. Repository Map

```text
transformer_squared_reference/
├── checkpoints/
│   ├── math_expert_tiny.pt
│   └── math_expert_tiny_step1.pt
├── examples/
│   └── run_inference.py
├── transformer_squared/
│   ├── __init__.py
│   ├── inference.py
│   ├── model.py
│   ├── svf.py
│   └── train_svf.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 3. Method

### 3.1 SVF Parameterization

For a frozen linear layer weight matrix

`W = U Σ Vᵀ`

we learn only a vector `z` with the same length as the singular spectrum. The adapted weight becomes

`W' = U (Σ ⊗ diag(z)) Vᵀ`

where `z` is initialized to all ones. This means the SVF wrapper is an exact identity replacement at initialization.

### 3.2 System Diagram

```mermaid
flowchart LR
    A["User Prompt"] --> B["Pass 1: Prompt-Based Dispatch"]
    B --> C{"Classification"}
    C -->|"math"| D["Load Math Expert z"]
    C -->|"others"| E["Reset to Identity z=1"]
    D --> F["Pass 2: Final Generation"]
    E --> F
    F --> G["Model Response"]
```

### 3.3 Algorithm 1: SVF Layer Construction

```mermaid
flowchart TD
    A["Input: nn.Linear layer"] --> B["Copy weight to CPU float32"]
    B --> C["Compute thin SVD with torch.linalg.svd"]
    C --> D["Register U, S, Vt as frozen buffers"]
    D --> E["Create trainable z initialized to ones"]
    E --> F["Forward: reconstruct W' from U, S*z, Vt"]
    F --> G["Use F.linear(x, W', bias)"]
```

**Implementation note.** During no-grad inference, reconstructed weights are cached per `(device, dtype, z_version)` so generation does not rebuild all SVF matrices on every token. This was added after real runtime tests exposed the cost of repeated reconstruction.

### 3.4 Algorithm 2: Two-Pass Prompt Adaptation

```mermaid
sequenceDiagram
    participant U as User
    participant I as Inference Engine
    participant M as Base Model
    participant S as SVF Layers

    U->>I: Prompt
    I->>S: reset_expert()
    I->>M: Pass 1 classification prompt
    M-->>I: Classification text
    I->>I: Parse \\boxed{math|others}
    alt math
        I->>S: load_expert(math_z)
    else others
        I->>S: reset_expert()
    end
    I->>M: Pass 2 answer prompt
    M-->>I: Final response
    I->>S: restore previous expert state
```

### 3.5 Algorithm 3: Minimal RL Training Loop

```mermaid
flowchart TD
    A["Sample GSM8K example"] --> B["Generate completion with current z"]
    B --> C["Extract predicted final answer"]
    C --> D["Reward = +1 or -1"]
    D --> E["Forward current policy log-probs"]
    E --> F["Forward base policy log-probs"]
    F --> G["KL(current || base)"]
    G --> H["Loss = -reward * loglikelihood + lambda * KL"]
    H --> I["Backprop through z only"]
    I --> J["Save expert checkpoint"]
```

## 4. Core Implementation Decisions

### 4.1 Hugging Face Model Wrapping

Every `nn.Linear` is replaced by `SVFLinear`, and the wrapper exposes:

- `load_expert(path_or_state)`
- `reset_expert()`
- `use_expert(...)`
- `save_expert(path)`

### 4.2 MPS Safety

- Device selection prefers `mps`
- Default dtype is `float16` on MPS, `float32` on CPU
- No CUDA assumptions
- No `torch.compile`
- No `bfloat16`

### 4.3 Download Robustness

Real execution exposed a Hugging Face Xet transfer failure (`416 Range Not Satisfiable`) during large model download. The wrapper now disables Xet by default to keep first-run downloads usable on this machine.

## 5. Experimental Validation

### 5.1 Validation Matrix

| Path | Model | Status | Outcome |
| --- | --- | --- | --- |
| Real two-pass inference | `Qwen/Qwen2.5-Math-1.5B-Instruct` | Pass | 197 SVF layers patched; routing pass produced `classification=math` on a live run |
| Real training | `Qwen/Qwen2.5-Math-1.5B-Instruct` | Fail | MPS OOM during KL reference forward at about 20.13 GiB |
| Real training fallback | `sshleifer/tiny-gpt2` | Pass | One REINFORCE step completed; checkpoint written |
| Real expert reload | `sshleifer/tiny-gpt2` | Pass | Saved expert reloaded successfully; non-identity `z` confirmed |

### 5.2 Observed Runtime Findings

| Finding | Interpretation |
| --- | --- |
| Default 1.5B model loads successfully on MPS | Inference is feasible on this machine |
| One-time SVF conversion is expensive | SVD over all linears is the dominant initialization cost |
| Uncached SVF inference was too slow | Per-token weight reconstruction was the real bottleneck |
| Caching reconstructed weights fixed practical inference runtime | The math is unchanged; only redundant recomputation was removed |
| Full 1.5B RL training still OOMs | KL reference forward duplicates too much model-state pressure on MPS |

### 5.3 Real Output Snippets

**Routing-focused two-pass run with the default 1.5B model**

```text
classification=math
expert_applied=False
CLASSIFICATION_RAW: ... classification: \boxed{math}
```

This was a real live run. `expert_applied=False` is expected because no trained 1.5B math checkpoint exists yet on this machine.

**Tiny fallback training run**

```text
step=1 loss=-42.9062 reward=-1.000 running_reward=-1.000 kl=0.0000 elapsed_s=5.2
Saved final expert to checkpoints/math_expert_tiny.pt
```

**Tiny expert reload run**

```text
loaded expert vectors: 1, non_identity_vectors: 1
```

## 6. Failure Analysis

### 6.1 Failure 1: Hugging Face Download Error

**Symptom:** large model download stalled and Xet logs reported `416 Range Not Satisfiable`.

**Fix:** disable Xet-backed transfer by default in the model wrapper.

### 6.2 Failure 2: Inference Too Slow

**Symptom:** two-pass generation with the 1.5B model was spending most of its time reconstructing SVF weights repeatedly.

**Fix:** cache `W'` during no-grad inference and invalidate on expert changes.

### 6.3 Failure 3: MPS OOM During Training

**Symptom:** the 1.5B training run failed in the KL reference forward with:

```text
MPS backend out of memory ... max allowed: 20.13 GiB
```

**Mitigation attempted:** inference caches were cleared before training forwards and around the KL pass.

**Result:** improved memory hygiene, but still insufficient for the full 1.5B REINFORCE + KL step on this machine.

## 7. Practical Reproducibility Notes

### Installation

```bash
cd transformer_squared_reference
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Inference

```bash
python examples/run_inference.py
```

### Training

```bash
python -m transformer_squared.train_svf \
  --model-name Qwen/Qwen2.5-Math-1.5B-Instruct \
  --steps 100 \
  --batch-size 1 \
  --subset-size 256 \
  --output-path checkpoints/math_expert.pt
```

### Produced Artifacts

- Real fallback checkpoint: [math_expert_tiny.pt](/checkpoints/math_expert_tiny.pt)
- Step checkpoint: [math_expert_tiny_step1.pt](/checkpoints/math_expert_tiny_step1.pt)

## 8. Engineering Notes

### Why this is not a reproduction

This repository was designed to maximize clarity, not leaderboard performance. It intentionally omits:

- multi-expert training
- prompt-to-expert interpolation
- the classifier expert
- CEM adaptation
- large evaluation sweeps

### What the code is optimized for

- readability
- direct correspondence to the paper's central mechanism
- minimal dependencies
- inspectable runtime behavior

### What the code is not optimized for

- startup latency
- low-memory 1.5B RL training on 20 GiB-class MPS devices
- benchmark throughput

## 9. Suggested Next Steps

To make the default 1.5B training path succeed on this hardware, the next meaningful engineering steps are:

1. Restrict SVF to a subset of layers or modules during training.
2. Offload the KL reference forward to CPU or a second process.
3. Persist SVD decompositions to disk so repeated initialization does not recompute them.
4. Add optional reduced-token training prompts to cut generation-time activation cost.
5. Add a real pretrained math expert checkpoint for the default Qwen model.

## 10. File-Level Pointers

- SVF layer and caching: [svf.py](/transformer_squared/svf.py)
- Model wrapping and expert loading: [model.py](/transformer_squared/model.py)
- Prompt-based dispatch and two-pass inference: [inference.py](/transformer_squared/inference.py)
- REINFORCE trainer and KL path: [train_svf.py](/transformer_squared/train_svf.py)

## References

- Paper: [Transformer-Squared: Self-adaptive LLMs](https://arxiv.org/abs/2501.06252)
- Official repository: [SakanaAI/self-adaptive-llms](https://github.com/SakanaAI/self-adaptive-llms)
