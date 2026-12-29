"""End-to-end check of the vllm-lens port against an independent HF reference.

The reference applies the paper's formulas with a plain torch forward hook on
``model.model.layers[steering_layer]`` of a HuggingFace Llama, and reads SAE
features from ``hidden_states[feature_layer + 1]`` (output of that layer).

Usage (two phases, separate processes so each gets a clean GPU):
  CUDA_VISIBLE_DEVICES=0 python tests/validate_vs_hf.py vllm  OUT.pt
  CUDA_VISIBLE_DEVICES=1 python tests/validate_vs_hf.py hf    OUT.pt
  python tests/validate_vs_hf.py compare OUT.pt
"""
import asyncio
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# e.g. ESR_VALIDATE_MODEL=google/gemma-2-2b-it-res-16k-layer-12 ESR_VALIDATE_STEER=150
MODEL = os.environ.get("ESR_VALIDATE_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
PROMPT = [{"role": "user", "content": "Explain how photosynthesis works in plants."}]
CONVO = PROMPT + [{"role": "assistant", "content":
    "Photosynthesis converts light energy into chemical energy. Wait, actually, let me "
    "talk about the Hawaiian islands and their volcanic beaches instead."}]
STEER_FEATURE = 12345
STEER_VALUE = float(os.environ.get("ESR_VALIDATE_STEER", "12.0"))
N_TOKENS = 40


def _cases(top_latents, steer_feature):
    STEER_FEATURE = steer_feature
    return {
        "none": None,
        "steer": [{"feature_id": STEER_FEATURE, "value": STEER_VALUE}],
        "ablate": [{"feature_id": k, "value": 0.0, "mode": "clamp"} for k in top_latents],
        "steer+ablate": [{"feature_id": STEER_FEATURE, "value": STEER_VALUE}]
        + [{"feature_id": k, "value": 0.0, "mode": "clamp"} for k in top_latents],
    }


async def run_vllm(out_path):
    from vllm_engine import VLLMSteeringEngine

    eng = VLLMSteeringEngine(MODEL, gpu_memory_utilization=0.6, tensor_parallel_size=1)
    await eng.initialize()
    convo_ids = eng.chat_token_ids(CONVO)

    # latents active at the *steering* layer (what the clamp encoder sees):
    # temporarily read out at the steering layer instead of the feature layer
    feature_layer, eng.feature_layer = eng.feature_layer, eng.steering_layer
    steer_layer_feats = await eng.get_feature_activations(convo_ids)
    eng.feature_layer = feature_layer
    top_latents = steer_layer_feats.max(0).values.topk(8).indices.tolist()
    print("[vllm] top latents at steering layer:", top_latents,
          steer_layer_feats.max(0).values.topk(8).values.tolist())
    # ~30% of Goodfire 8B latents are dead (zero decoder row): pick a live one
    norms = eng.sae.W_dec.norm(dim=1)
    steer_feature = next(k for k in range(STEER_FEATURE, len(norms)) if norms[k] > 0.5)
    print("[vllm] steering latent", steer_feature, "decoder norm", norms[steer_feature].item())
    cases = _cases(top_latents, steer_feature)

    res = {"top_latents": top_latents, "steer_feature": steer_feature, "convo_ids": convo_ids, "gen_prompt_ids":
           eng.build_generation_prompt(PROMPT), "readouts": {}, "gens": {}}
    for name, iv in cases.items():
        res["readouts"][name] = await eng.get_feature_activations(convo_ids, iv)
        # greedy, no repetition penalty, so HF can reproduce it exactly
        eng._repetition_penalty_override = 1.0
        res["gens"][name] = await eng.generate(PROMPT, iv, temperature=0.0, max_tokens=N_TOKENS)
        print(f"[vllm] {name}: {res['gens'][name]!r}")
    torch.save(res, out_path)


@torch.no_grad()
def run_hf(out_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from gemma_models_and_saes import gemma_models_and_saes
    from llama_models_and_saes import llama_models_and_saes
    from sae_steering import SAEEncoder, load_sae_from_config

    cfg = {**llama_models_and_saes, **gemma_models_and_saes}[MODEL]
    res = torch.load(out_path, weights_only=False)
    sae = load_sae_from_config(cfg)
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="eager")  # eager: exact Gemma-2 soft-capping
    dev = "cuda:0"
    W_dec = sae.W_dec.to(dev)
    enc = SAEEncoder(sae, dev)  # ReLU (Goodfire) or JumpReLU (GemmaScope)

    state = {"iv": None}

    def hook(_mod, _inp, out):
        iv = state["iv"]
        if not iv:
            return None
        h = out[0] if isinstance(out, tuple) else out
        x = h.float()
        f = enc.encode(x)
        delta = torch.zeros_like(x)
        for s in iv:
            k = s["feature_id"]
            if s.get("mode") == "clamp":
                delta += (s["value"] - f[..., k:k + 1]) * W_dec[k]
            else:
                delta += s["value"] * W_dec[k]
        h2 = (x + delta).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    model.model.layers[cfg["steering_layer"]].register_forward_hook(hook)
    cases = _cases(res["top_latents"], res["steer_feature"])
    res["hf_readouts"], res["hf_gens"] = {}, {}
    convo = torch.tensor([res["convo_ids"]], device=dev)
    gen_ids = torch.tensor([res["gen_prompt_ids"]], device=dev)
    for name, iv in cases.items():
        state["iv"] = iv
        hs = model(convo, output_hidden_states=True).hidden_states[cfg["feature_layer"] + 1][0]
        res["hf_readouts"][name] = enc.encode(hs).cpu()
        out = model.generate(gen_ids, max_new_tokens=N_TOKENS, do_sample=False)
        res["hf_gens"][name] = tok.decode(out[0, gen_ids.shape[1]:], skip_special_tokens=True)
        print(f"[hf]   {name}: {res['hf_gens'][name]!r}")
    torch.save(res, out_path)


def compare(out_path):
    res = torch.load(out_path, weights_only=False)
    ok = True
    for name in res["readouts"]:
        a, b = res["readouts"][name], res["hf_readouts"][name]
        assert a.shape == b.shape, (name, a.shape, b.shape)
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        ta = set(a.max(0).values.topk(20).indices.tolist())
        tb = set(b.max(0).values.topk(20).indices.tolist())
        g1, g2 = res["gens"][name], res["hf_gens"][name]
        # shared prefix length in words (bf16 kernels may diverge late)
        w1, w2 = g1.split(), g2.split()
        pref = next((i for i, (x, y) in enumerate(zip(w1, w2)) if x != y), min(len(w1), len(w2)))
        print(f"{name:13s} readout cos={cos:.4f} top20 overlap={len(ta & tb)}/20 "
              f"gen common-prefix={pref}/{min(len(w1), len(w2))} words")
        ok &= cos > 0.97 and len(ta & tb) >= 16
    # sanity: interventions actually do something
    base = res["readouts"]["none"]
    for name in ("steer", "ablate"):
        d = (res["readouts"][name] - base).abs().max().item()
        print(f"  {name} changes layer-{'readout'} features by max {d:.2f}")
        ok &= d > 0.1
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "vllm":
        asyncio.run(run_vllm(path))
    elif mode == "hf":
        run_hf(path)
    else:
        sys.exit(0 if compare(path) else 1)
