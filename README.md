# Endogenous Steering Resistance

This repository contains the code for the paper:

**"Endogenous Resistance to Activation Steering in Language Models: Evidence for Internal Consistency Monitoring in Llama-3.3-70B"**

by McKenzie, Pepper, Servaes, Leitgab, Cubuktepe, Vaiana, de Lucena, Rosenblatt, and Graziano.

This research was conducted at [AE Studio](https://ae.studio/).

[Paper (arXiv)](https://arxiv.org/abs/2602.06941) | [Project Website](https://www.ae.studio/research/esr)

---

## Setup

### Hardware Requirements

Most experiments were run on **2× H100 GPUs**. Running experiments with Llama-3.3-70B requires at least **90GB of VRAM**.

### Installation

All code was developed and tested on Ubuntu.

This project uses stock vLLM with the [vllm-lens](https://github.com/UKGovernmentBEIS/vllm-lens) plugin for steering, latent ablation and activation readout. (It previously required the now-deprecated [vllm-interp](https://github.com/agencyenterprise/vllm-interp) fork; see [Port from vllm-interp](#port-from-vllm-interp) below.) Clone vllm-lens next to this repo (e.g. `../vllm-lens`).

```bash
uv venv --python 3.12
source .venv/bin/activate   # also puts the venv's `ninja` on PATH, which vLLM's JIT needs

uv pip install -e ../vllm-lens          # pulls vllm==0.30.0, torch 2.13 / CUDA 13
uv pip install transformers==5.18.0     # version vllm-lens is validated against
uv pip install sae_lens ninja pytest -r requirements.txt
```

Scripts that start a multi-GPU engine must keep their work under `if __name__ == "__main__":` (vLLM spawns its tensor-parallel workers).

Set up environment variables in `.env`:
```bash
HF_TOKEN=hf_...
ANTHROPIC_API_KEY=sk-ant-...
OPENROUTER_API_KEY=sk-or-...  # Optional, for OpenRouter judges
GOOGLE_API_KEY=...            # Optional, for Gemini judges
```

---

## Experiments

### Experiment 1: ESR Across Model Sizes

Measures ESR incidence across Llama-3.3-70B, Llama-3.1-8B, and Gemma-2 models (2B, 9B, 27B).

**Paper**: Section 3.1, Figure 2

```bash
python -m experiment_01_esr 70b  # or 8b, gemma-2b, gemma-9b, gemma-27b
python plotting/plot_exp1.py
```

---

### Experiment 2: Boost Level Ablation

Sweeps steering strength to characterize the ESR operating regime.

**Paper**: Section 3.2, Figure 3

```bash
python -m experiment_02_multi_boost 70b
python plotting/plot_exp2.py
```

---

### Experiment 3: Off-Topic Detector Ablation

Identifies off-topic detector latents via contrastive search, then ablates them to measure causal contribution to ESR.

**Paper**: Section 2.3, Section 3.4, Figure 5

```bash
cd experiment_03_off_topic_detectors
python find_off_topic_detectors.py 70b
python experiment_3_with_ablation.py 70b --ablate ../data/off_topic_detectors_Meta-Llama-3.3-70B-Instruct.json
python ../plotting/plot_exp3.py Meta-Llama-3.3-70B-Instruct
```

---

### Experiment 4: Fine-Tuning

Fine-tunes Llama-3.1-8B on synthetic self-correction examples to test whether ESR can be induced through training.

**Paper**: Section 3.5, Figure 7, Appendix A.3.4

> **Note**: The training step uses a separate virtual environment managed by `experiment_04_finetuning/pyproject.toml`. The ESR evaluation step uses the main environment.

```bash
cd experiment_04_finetuning
uv run python setup_masked_ratio_sweep.py  # Generate datasets
bash train.sh                               # Train models (separate venv)
bash run_esr.sh                             # Evaluate (main venv)
python ../plotting/plot_exp4.py
```

---

### Experiment 5: Meta-Prompting

Tests whether meta-prompts (e.g., "stay on topic") can enhance ESR.

**Paper**: Section 3.3, Figure 4, Appendix A.3.2

```bash
python -m experiment_05_prompt_variants 70b --from-results <exp1_results.json>
python plotting/plot_exp5.py
```

---

### Experiment 6: Sequential Activation Analysis

Analyzes per-token activation patterns of off-topic detector latents during self-correction episodes.

**Paper**: Section 3.6, Figure 6

```bash
python -m experiment_06_sequential_activations
python plotting/plot_exp6.py
```

---

### Experiment 7: Cross-Judge Validation

Re-grades responses with multiple judge models (GPT-5-Mini, Qwen3-32B, Gemini-2.5-Flash) to validate ESR findings.

**Paper**: Appendix A.2.2, Figures A.4–A.6

```bash
python experiment_07_cross_judge/run_cross_judge.py --n-samples 1000
python plotting/plot_exp7.py
```

---

### Experiment 8: No-Steering Baseline

Confirms 0% self-correction rate without steering intervention.

**Paper**: Appendix A.3.1, Figures A.2–A.3

```bash
python -m experiment_08_no_steering_baseline 70b --from-results <exp1_results.json>
python plotting/plot_exp8.py
```

---

### Experiment 9: Activation Statistics

Quantitative analysis of off-topic detector activations across 146 self-correction episodes.

**Paper**: Appendix A.4, Figures A.15–A.16

```bash
python experiment_09_activation_stats/run_activation_stats.py all
python plotting/plot_exp9.py
```

---

### Experiment 10: Random Latent Ablation Control

Control experiment showing that ablating random latents (matched for activation statistics) does not reduce ESR.

**Paper**: Appendix A.3.3, Figure A.14

```bash
python experiment_10_random_latent_control/run_random_latent_control.py run-random --from-results <exp1_results.json> --n-sets 3
python experiment_10_random_latent_control/run_random_latent_control.py analyze
python plotting/plot_exp10.py
```

---

### Generate All Plots

```bash
python plotting/plot_all.py
```

---

## Port from vllm-interp

`vllm_engine.VLLMSteeringEngine` keeps its old public API (`initialize`, `generate`, `generate_with_conversation`, `tokenizer`) and adds:

* `chat_token_ids(messages, add_generation_prompt=False)`: always returns `list[int]` (transformers 5's `apply_chat_template` returns a dict).
* `get_feature_activations(token_ids, feature_interventions=None, latent_indices=None)`: replaces the old `engine.engine.generate(..., is_feature_decode=True).feature_tensor` pattern. It returns a `[n_tokens, n_latents]` CPU tensor read at `feature_layer`, *after* any intervention at `steering_layer`.

Intervention dicts are unchanged: `{"feature_id": k, "value": b}` (add), `{"feature_id": k, "value": 0, "mode": "clamp"}` (zero-ablation, `A <- A - f_k W_D[k]`), and `{"vector_id": i, "value": b}` (with `steering_vectors_path`). They are applied by one per-request vllm-lens `Hook` on the output of decoder layer `steering_layer` (the full residual stream), at every prompt and generated position. See `sae_steering.py` for the math.

Validation (`tests/`):

* `tests/test_hook_math.py` (CPU): the hook equals vllm-interp's `decode(f') + (h - decode(f))` to within 3e-5, including clamp+add on the same latent. `vector_id` steering with `V = W_dec` rows equals `feature_id` steering.
* `tests/validate_vs_hf.py`: compares against an independent HuggingFace forward-hook reference under no intervention, steering, ablation, and both together.
  * Llama-3.1-8B: SAE readouts match at cosine 1.0000 with 20/20 top-latent overlap. Greedy generations match.
  * Gemma-2-2B (GemmaScope JumpReLU, `ESR_VALIDATE_MODEL=google/gemma-2-2b-it-res-16k-layer-12 ESR_VALIDATE_STEER=150`): readouts match at cosine ≥ 0.9999 with 20/20 overlap. Unsteered and ablated generations match. Steered ones diverge after a few words from bf16 kernel differences.
* Requests with different interventions in the same dynamic batch give identical results to the same requests run alone.
* Llama-3.3-70B (fp8, TP=2): smoke-tested only (steering, ablation and readouts run and have the expected effects).

Behavioral differences from vllm-interp:

* **Numerics:** the steering delta is computed in fp32 and added to the residual, instead of a bf16 SAE reconstruct-plus-error. The math is the same but the rounding noise is lower.
* **Gemma readouts/clamps now use the full residual stream.** vllm-interp's Gemma-2 path encoded only the post-feedforward MLP output (vLLM's fused-residual `hidden_states`), not the residual stream GemmaScope SAEs are trained on. Additive steering was unaffected, but Gemma relevance filtering and clamping were not. Llama was correct in both.
* **Llama prompt quirk is kept:** the old engine appended an extra `<|begin_of_text|><|start_header_id|>assistant<|end_header_id|>` after the chat template's generation prompt. All published results include it, so it stays on by default. Set `ESR_LEGACY_LLAMA_HEADER=0` to drop it.
* Gemma-2 no longer forces the FlashInfer attention backend. vLLM 0.30 ignores `VLLM_ATTENTION_BACKEND`, picks FLASH_ATTN (which supports Gemma-2 soft-capping), and forcing FlashInfer hung at startup here.
* Prefix caching stays disabled. Otherwise steered KV blocks could be reused by unsteered requests.
* Note: about 30% of Goodfire Llama-3.1-8B SAE latents (20,118 of 65,536) have all-zero decoder rows, so steering on them does nothing.

## Contact

For questions about this codebase or the paper, contact Alex McKenzie at alex.mckenzie@ae.studio.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{mckenzie2026esr,
  title={Endogenous Resistance to Activation Steering in Language Models: Evidence for Internal Consistency Monitoring in Llama-3.3-70B},
  author={McKenzie, Alex and Pepper, Keenan and Servaes, Stijn and Leitgab, Martin and Cubuktepe, Murat and Vaiana, Mike and de Lucena, Diogo and Rosenblatt, Judd and Graziano, Michael S. A.},
  journal={arXiv preprint arXiv:2602.06941},
  year={2026}
}
```
