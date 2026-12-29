"""SAE loading and the vllm-lens intervention hook used for ESR steering.

This replaces the SAE plumbing that used to live inside the vllm-interp fork
(goodfire_sae.py / gemma_sae.py / forward_sae in llama.py & gemma2.py).

Semantics (paper Appendix "Steering Intervention Details"), applied at the
output of decoder layer ``steering_layer`` to every token of the request
(prompt positions during prefill and each generated token during decode):

  * add   (default): A <- A + b * W_D[k]
  * clamp          : A <- A + (v - f_k(A)) * W_D[k],  f_k = enc(A)[:, k]
                     (v = 0 is the paper's zero-ablation A <- A - f_k W_D[k])
  * vector_id      : A <- A + b * V[i]   (pre-computed steering vectors)

All clamp encodings use the *pre-intervention* A, and a latent that is both
clamped and added ends up at v + b, exactly as in vllm-interp's forward_sae
(features[:, k] = v; features += add; decode(features) + error).

vllm-interp computed this as decode(f') + (A - decode(f)) in bf16; here we
compute the algebraically identical delta directly in fp32 and cast back,
which avoids the SAE-reconstruction rounding noise but is otherwise equal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch


@dataclass
class SAEWeights:
    """Minimal SAE parameters, all on CPU in fp32, rows indexed by latent.

    encode(x) = act((x - b_in) @ W_enc.T + b_enc)
      act = ReLU (Goodfire) or JumpReLU with ``threshold`` (GemmaScope).
    decode contribution of latent k = W_dec[k]  (shape [d_model]).
    """

    W_enc: torch.Tensor  # [n_latents, d_model]
    b_enc: torch.Tensor  # [n_latents]
    W_dec: torch.Tensor  # [n_latents, d_model]
    b_in: Optional[torch.Tensor] = None  # [d_model], subtracted before encoding
    threshold: Optional[torch.Tensor] = None  # [n_latents], JumpReLU only

    @property
    def n_latents(self) -> int:
        return self.W_enc.shape[0]

    @property
    def d_model(self) -> int:
        return self.W_enc.shape[1]


def load_goodfire_sae(sae_id: str, sae_filepath: str) -> SAEWeights:
    """Load a Goodfire Llama SAE (encoder_linear / decoder_linear state dict)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=sae_id, filename=sae_filepath)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k.replace("module._orig_mod.", ""): v for k, v in sd.items()}
    return SAEWeights(
        W_enc=sd["encoder_linear.weight"].float().contiguous(),  # [m, d]
        b_enc=sd["encoder_linear.bias"].float().contiguous(),  # [m]
        # nn.Linear(d_hidden -> d_in) stores weight as [d_in, d_hidden]
        W_dec=sd["decoder_linear.weight"].float().T.contiguous(),  # [m, d]
    )


def load_saelens_sae(sae_release: str, sae_id: str) -> SAEWeights:
    """Load a SAELens SAE (e.g. GemmaScope JumpReLU) into SAEWeights."""
    from sae_lens import SAE

    loaded = SAE.from_pretrained(release=sae_release, sae_id=sae_id, device="cpu")
    sae = loaded[0] if isinstance(loaded, tuple) else loaded
    sd = {k: v.detach().float() for k, v in sae.state_dict().items()}
    apply_b_dec = bool(getattr(sae.cfg, "apply_b_dec_to_input", False))
    return SAEWeights(
        W_enc=sd["W_enc"].T.contiguous(),  # sae_lens: [d, m]
        b_enc=sd["b_enc"].contiguous(),
        W_dec=sd["W_dec"].contiguous(),  # sae_lens: [m, d]
        b_in=sd["b_dec"].contiguous() if apply_b_dec else None,
        threshold=sd["threshold"].contiguous() if "threshold" in sd else None,
    )


def load_sae_from_config(model_config: dict) -> SAEWeights:
    if "sae_release" in model_config:
        return load_saelens_sae(model_config["sae_release"], model_config["sae_id"])
    return load_goodfire_sae(model_config["sae_id"], model_config["sae_filepath"])


def load_steering_vectors(path: str) -> torch.Tensor:
    """Load pre-computed steering vectors as an fp32 [n_vectors, d_model] tensor."""
    obj = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        for key in ("vectors", "steering_vectors"):
            if key in obj:
                obj = obj[key]
                break
        else:
            raise ValueError(
                f"Don't know how to read steering vectors from dict keys {list(obj)}"
            )
    if isinstance(obj, (list, tuple)):
        obj = torch.stack([torch.as_tensor(v) for v in obj])
    return obj.float().contiguous()


@dataclass
class InterventionPlan:
    """Compact, CPU-side description of one request's intervention.

    Only the handful of SAE rows that are actually touched are carried, so the
    hook pickles to O(n_touched * d_model) bytes instead of shipping the SAE.
    """

    add_vector: Optional[torch.Tensor]  # [d] summed additive contribution
    clamp_W_enc: Optional[torch.Tensor]  # [c, d]
    clamp_b_enc: Optional[torch.Tensor]  # [c]
    clamp_W_dec: Optional[torch.Tensor]  # [c, d]
    clamp_values: Optional[torch.Tensor]  # [c]
    clamp_threshold: Optional[torch.Tensor]  # [c] or None (ReLU)
    b_in: Optional[torch.Tensor]  # [d] or None

    @property
    def is_noop(self) -> bool:
        return self.add_vector is None and self.clamp_W_enc is None


def build_intervention_plan(
    feature_interventions: list[dict],
    sae: Optional[SAEWeights],
    steering_vectors: Optional[torch.Tensor] = None,
) -> InterventionPlan:
    """Translate ESR's intervention dicts into an InterventionPlan.

    Accepted dicts (same format the experiments always used with vllm-interp):
      {"feature_id": k, "value": b}                    additive SAE steering
      {"feature_id": k, "value": v, "mode": "clamp"}   clamp latent k to v
      {"vector_id": i, "value": b}                     additive raw vector
    Later clamps of the same latent override earlier ones; adds accumulate.
    """
    add_vector: Optional[torch.Tensor] = None
    clamps: dict[int, float] = {}

    def _accumulate(vec: torch.Tensor, scale: float) -> None:
        nonlocal add_vector
        contrib = vec * float(scale)
        add_vector = contrib.clone() if add_vector is None else add_vector + contrib

    for steer in feature_interventions:
        value = steer.get("value", steer.get("strength"))
        if value is None:
            raise ValueError(f"Intervention missing 'value': {steer}")
        if "vector_id" in steer:
            if steering_vectors is None:
                raise ValueError("vector_id intervention requires steering_vectors_path")
            _accumulate(steering_vectors[int(steer["vector_id"])], value)
            continue
        if sae is None:
            raise ValueError("feature_id intervention requires an SAE")
        k = int(steer["feature_id"])
        mode = steer.get("mode", "add")
        if mode == "clamp":
            clamps[k] = float(value)
        elif mode == "add":
            _accumulate(sae.W_dec[k], value)
        else:
            raise ValueError(f"Unknown intervention mode {mode!r}")

    if not clamps:
        return InterventionPlan(add_vector, None, None, None, None, None, None)

    assert sae is not None
    idx = torch.tensor(sorted(clamps), dtype=torch.long)
    return InterventionPlan(
        add_vector=add_vector,
        clamp_W_enc=sae.W_enc[idx].contiguous(),
        clamp_b_enc=sae.b_enc[idx].contiguous(),
        clamp_W_dec=sae.W_dec[idx].contiguous(),
        clamp_values=torch.tensor([clamps[int(i)] for i in idx], dtype=torch.float32),
        clamp_threshold=None if sae.threshold is None else sae.threshold[idx].contiguous(),
        b_in=sae.b_in,
    )


def make_intervention_hook_fn(plan: InterventionPlan):
    """Return a vllm-lens hook fn ``fn(ctx, h) -> h'`` implementing ``plan``.

    Deliberately self-contained (references only ``torch`` and closure
    tensors) so cloudpickle can ship it by value to vLLM worker processes
    that cannot import this repo. Deterministic, so safe on every TP rank.
    """
    add_vector = plan.add_vector
    W_enc, b_enc, W_dec = plan.clamp_W_enc, plan.clamp_b_enc, plan.clamp_W_dec
    values, threshold, b_in = plan.clamp_values, plan.clamp_threshold, plan.b_in

    # Per-device cache of the plan tensors. Each request's hook is unpickled
    # fresh on each worker, so this lives exactly as long as the request.
    # (Not ctx.saved: that is shipped back to the client as hook_results.)
    device_cache: dict = {}

    def esr_intervention(ctx, h):  # h: [seq, d_model], full residual stream
        dev = h.device
        cache = device_cache.get(dev)
        if cache is None:
            to = lambda t: None if t is None else t.to(dev)  # noqa: E731
            cache = (to(add_vector), to(W_enc), to(b_enc), to(W_dec),
                     to(values), to(threshold), to(b_in))
            device_cache[dev] = cache
        add_d, W_enc_d, b_enc_d, W_dec_d, values_d, thr_d, b_in_d = cache

        x = h.float()
        out = x
        if W_enc_d is not None:
            x_in = x if b_in_d is None else x - b_in_d
            pre = x_in @ W_enc_d.T + b_enc_d  # [seq, c]
            if thr_d is None:
                f = torch.relu(pre)
            else:
                f = pre * (pre > thr_d)
            out = out + (values_d - f) @ W_dec_d
        if add_d is not None:
            out = out + add_d
        return out.to(h.dtype)

    return esr_intervention


class SAEEncoder:
    """Client-side SAE encoder for feature readouts from captured activations."""

    def __init__(self, sae: SAEWeights, device: str | torch.device = "cuda:0"):
        self.device = torch.device(device)
        self.W_enc_T = sae.W_enc.T.contiguous().to(self.device)  # [d, m]
        self.b_enc = sae.b_enc.to(self.device)
        self.threshold = None if sae.threshold is None else sae.threshold.to(self.device)
        self.b_in = None if sae.b_in is None else sae.b_in.to(self.device)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, torch.float32)
        if self.b_in is not None:
            x = x - self.b_in
        pre = x @ self.W_enc_T + self.b_enc
        if self.threshold is None:
            return torch.relu(pre)
        return pre * (pre > self.threshold)
