"""vLLM engine wrapper for feature steering experiments.

Backend: stock vLLM + vllm-lens (https://github.com/UKGovernmentBEIS/vllm-lens), replacing the vllm-interp fork.
vllm-interp's Llama final norm re-added the last layer's post-attention residual (logits from norm(x_L - mlp_L/2)
instead of norm(x_L)), so results from it were for a slightly modified model.

SAE steering is unchanged in meaning: an intervention {"feature_id": k, "value": v} adds v * W_dec[:, k] of the
model's SAE to the residual stream after decoder layer `steering_layer`, at every position of the request (prompt
and generated tokens). {"mode": "clamp"} sets latent k to v instead (computed from the unsteered stream), via a hook.
Feature readouts (`feature_activations`) encode the residual stream after `feature_layer` with the SAE encoder.

Prompt construction: vllm-interp-era code appended [128000, 128006, 78191, 128007] (BOS + "assistant" header) after
apply_chat_template(add_generation_prompt=True), which already ends with the assistant header, so every Llama prompt
ended with a stray BOS and a second, unterminated header. That is fixed here; set legacy_prompt=True (or env
ESR_LEGACY_PROMPT=1) to reproduce the old prompts.
"""

import functools
import os
import sys
import uuid
from typing import Dict, List, Optional

import torch
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm_lens import Hook, SteeringVector

from llama_models_and_saes import llama_models_and_saes
from gemma_models_and_saes import gemma_models_and_saes
import sae_hooks

HERE = os.path.dirname(os.path.abspath(__file__))
GENERATE_DEFAULT_TEMPERATURE = 0.6
LEGACY_LLAMA_SUFFIX = [128000, 128006, 78191, 128007]

# Model-specific repetition penalties based on observed degradation rates
# Higher penalties for models with more repetition issues under steering
# Llama 70B: 39% baseline degradation -> needs aggressive penalty
# Llama 8B: 24% -> moderate penalty
# Gemma models: 6-18% -> lighter penalties
MODEL_REPETITION_PENALTIES = {
    "70b": 1.2,    # Llama 70B - high degradation, tested
    "8b": 1.15,   # Llama 8B - moderate degradation
    "27b": 1.1,   # Gemma 27B - lower degradation
    "9b": 1.1,    # Gemma 9B - lower degradation
    "2b": 1.1,    # Gemma 2B - bumped from 1.05 to reduce degradation
}
DEFAULT_REPETITION_PENALTY = 1.1


def get_repetition_penalty(model_path: str) -> float:
    """Get the appropriate repetition penalty for a model based on its size."""
    model_lower = model_path.lower()
    for size_key, penalty in MODEL_REPETITION_PENALTIES.items():
        if size_key in model_lower:
            return penalty
    return DEFAULT_REPETITION_PENALTY


def resolve_sae_path(model_config: dict) -> str:
    """Local path of the model's Goodfire SAE checkpoint (ESR_SAE_PATH overrides; else the HF cache)."""
    if os.environ.get("ESR_SAE_PATH"):
        return os.environ["ESR_SAE_PATH"]
    from huggingface_hub import snapshot_download
    return os.path.join(snapshot_download(repo_id=model_config["sae_id"]), model_config["sae_filepath"])


class VLLMSteeringEngine:
    """Wrapper for vLLM AsyncLLM with SAE feature steering and readouts via vllm-lens."""

    def __init__(
        self,
        model_str: str,
        gpu_memory_utilization: float = 0.90,
        base_model_for_sae: Optional[str] = None,
        repetition_penalty: Optional[float] = None,
        temperature: Optional[float] = None,
        steering_vectors_path: Optional[str] = None,
        steering_layer: Optional[int] = None,
        legacy_prompt: Optional[bool] = None,
    ):
        """
        Args:
            model_str: Model identifier (e.g., "meta-llama/Meta-Llama-3.3-70B-Instruct") or path to a local model
            gpu_memory_utilization: GPU memory utilization ratio
            base_model_for_sae: If model_str is a local path, which HuggingFace model's SAE configuration to use
            repetition_penalty: Override the model-specific default repetition penalty
            steering_vectors_path: not supported by this backend (raises)
            steering_layer: override the config's steering layer
            legacy_prompt: reproduce the vllm-interp-era double assistant header (default: env ESR_LEGACY_PROMPT)
        """
        if steering_vectors_path is not None:
            raise NotImplementedError("vector steering (steering_vectors_path) is not ported to the vllm-lens backend")
        self.model_str = model_str
        self._repetition_penalty_override = repetition_penalty
        self.temperature = float(temperature) if temperature is not None else GENERATE_DEFAULT_TEMPERATURE
        all_models = {**llama_models_and_saes, **gemma_models_and_saes}
        if model_str in all_models:
            self.config_key = model_str
            self.model_config = all_models[model_str]
            self.model_path = self.model_config["model_id"]
        else:
            if base_model_for_sae is None:
                raise ValueError(
                    f"Model '{model_str}' not found in llama_models_and_saes or gemma_models_and_saes. "
                    "For local models, you must specify base_model_for_sae to indicate "
                    "which model's SAE configuration to use."
                )
            if base_model_for_sae not in all_models:
                raise ValueError(
                    f"base_model_for_sae '{base_model_for_sae}' not found in llama_models_and_saes or gemma_models_and_saes"
                )
            self.config_key = base_model_for_sae
            self.model_config = all_models[base_model_for_sae]
            self.model_path = model_str
        # Resolved from the model config, never from a local path: a fine-tuned checkpoint at e.g. /root/models/llama-T
        # used to fall through to the 1.1 default while the base 70B got 1.2.
        if repetition_penalty is not None:
            self.repetition_penalty, self.repetition_penalty_source = float(repetition_penalty), "explicit"
        elif "repetition_penalty" in self.model_config:
            self.repetition_penalty, self.repetition_penalty_source = float(self.model_config["repetition_penalty"]), "model_config"
        else:
            self.repetition_penalty = get_repetition_penalty(self.config_key)
            self.repetition_penalty_source = f"size default for {self.config_key}"
        if "sae_filepath" not in self.model_config:
            raise NotImplementedError("only Goodfire-format SAEs (Llama) are ported to the vllm-lens backend")
        self.steering_layer = steering_layer if steering_layer is not None else self.model_config["steering_layer"]
        self.feature_layer = self.model_config["feature_layer"]
        self.legacy_prompt = (os.environ.get("ESR_LEGACY_PROMPT") == "1") if legacy_prompt is None else legacy_prompt
        self.engine = None
        self.tokenizer = None
        self.gpu_memory_utilization = gpu_memory_utilization
        self.sae_path = None
        self._W_dec = None

    async def initialize(self):
        """Start the engine, load the tokenizer and the SAE decoder (CPU, fp32) used to build steering vectors."""
        # Worker processes import sae_hooks by module path.
        os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # collective_rpc with a function
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        self.sae_path = resolve_sae_path(self.model_config)
        self._W_dec = torch.load(self.sae_path, map_location="cpu", weights_only=True)["decoder_linear.weight"]
        engine_args = dict(
            model=self.model_path,
            dtype="bfloat16",
            enforce_eager=True,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=4096,
            tensor_parallel_size=torch.cuda.device_count(),
            enable_prefix_caching=False,
            generation_config="vllm",  # never inherit sampling defaults (e.g. top_p 0.9) from the model's generation_config.json
            # On Blackwell, vLLM's default backend (FlashInfer / TRT-LLM) has no query_start_loc in its metadata and
            # vllm-lens then skips every hook and steering vector with only a log warning. Triton attention works.
            attention_backend=os.environ.get("ESR_ATTN_BACKEND", "TRITON_ATTN"),
        )
        # ESR_QUANTIZATION overrides the model config's quantization ("none" = unquantized bf16; e.g. fp8 fidelity checks).
        quant = os.environ.get("ESR_QUANTIZATION", self.model_config.get("quantization") or "none")
        if quant != "none":
            engine_args["quantization"] = quant
        self.engine_args = engine_args
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**engine_args))
        self.tokenizer = self.engine.get_tokenizer()  # synchronous in vLLM 0.30
        if os.environ.get("ESR_LENS_FAST_LOOKUP", "1") == "1":
            try:
                self.fast_lookup = await self.engine.collective_rpc(sae_hooks.fast_request_lookup)
                print("vllm-lens request lookup:", self.fast_lookup)
            except Exception as e:  # slower but correct without it; the self-test still checks steering
                self.fast_lookup = f"failed: {e!r}"[:300]
                print("vllm-lens fast lookup patch failed:", repr(e)[:300])
        await self.self_test()

    async def self_test(self):
        """Fail loudly if steering or readouts are not applied (vllm-lens only warns when it skips hooks)."""
        ids = self.build_prompt_ids([{"role": "user", "content": "Name three rivers in Europe."}])
        f = int(self._W_dec.norm(dim=0).argmax())  # any latent with a nonzero decoder row
        sp = lambda extra: SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, extra_args=extra or None)
        base = await self._run(ids, sp({}))
        steered = await self._run(ids, sp(self._intervention_args([{"feature_id": f, "value": 20.0}])))
        lp = lambda o: [o.prompt_logprobs[i][ids[i]].logprob for i in range(1, len(ids))]
        if max(abs(a - b) for a, b in zip(lp(base), lp(steered))) < 1e-3:
            raise RuntimeError("vllm-lens steering had no effect: check the attention backend / hook installation")
        acts = await self.feature_activations(ids, features=[f])
        if acts.shape[0] != len(ids):
            raise RuntimeError(f"feature readout returned {acts.shape[0]} positions for {len(ids)} tokens")

    def build_prompt_ids(self, messages: List[Dict[str, str]], prefill: Optional[str] = None) -> List[int]:
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
        ids = list(ids)
        if self.legacy_prompt and "llama" in self.model_path.lower():
            ids.extend(LEGACY_LLAMA_SUFFIX)
        if prefill:
            ids.extend(self.tokenizer.encode(prefill, add_special_tokens=False))
        return ids

    def _intervention_args(self, feature_interventions: Optional[List[Dict]]) -> dict:
        """extra_args entries for a list of SAE interventions (empty dict if none)."""
        if not feature_interventions:
            return {}
        adds = [(int(i["feature_id"]), float(i["value"])) for i in feature_interventions if i.get("mode", "add") == "add"]
        clamps = [(int(i["feature_id"]), float(i["value"])) for i in feature_interventions if i.get("mode") == "clamp"]
        bad = [i for i in feature_interventions if i.get("mode", "add") not in ("add", "clamp")]
        if bad:
            raise ValueError(f"unknown intervention mode: {bad}")
        if clamps:
            fn = functools.partial(sae_hooks.steer, sae_path=self.sae_path, adds=adds, clamps=clamps)
            return {"apply_hooks": [Hook(fn=fn, layer_indices=[self.steering_layer])]}
        vec = sum(v * self._W_dec[:, f] for f, v in adds)
        sv = SteeringVector(activations=vec.unsqueeze(0), layer_indices=[self.steering_layer], scale=1.0,
                            norm_match=False, position_indices=None)
        return {"apply_steering_vectors": [sv]}

    def run_metadata(self) -> dict:
        """Everything about this engine that can change results, for the result file (call after initialize)."""
        import datetime, hashlib, importlib.metadata as md, platform, subprocess
        def git(*a):
            try:
                return subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True, timeout=10).stdout.strip()
            except Exception:
                return None
        def fingerprint(path):
            """sha256 over config.json, the safetensors index and the weight files' names and sizes (cheap, not a full hash)."""
            if not os.path.isdir(path):
                return None
            h = hashlib.sha256()
            for f in sorted(os.listdir(path)):
                fp = os.path.join(path, f)
                if f in ("config.json", "model.safetensors.index.json", "generation_config.json"):
                    h.update(f.encode()); h.update(open(fp, "rb").read())
                elif f.endswith(".safetensors"):
                    h.update(f"{f}:{os.path.getsize(fp)}".encode())
            return h.hexdigest()
        def lens_commit():  # editable installs report version 0.0.0
            try:
                import vllm_lens
                d = os.path.dirname(os.path.dirname(os.path.abspath(vllm_lens.__file__)))
                return subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
            except Exception:
                return None
        def ver(p):
            try:
                return md.version(p)
            except Exception:
                return None
        return {
            "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "host": platform.node(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "harness_commit": git("rev-parse", "HEAD"), "harness_branch": git("branch", "--show-current"),
            "harness_dirty_files": (git("diff", "--name-only", "HEAD") or "").splitlines(),
            "versions": {p: ver(p) for p in ("vllm", "vllm-lens", "torch", "transformers")},
            "vllm_lens_commit": lens_commit(),
            "model_str": self.model_str, "model_path": self.model_path,
            "model_realpath": os.path.realpath(self.model_path) if os.path.exists(self.model_path) else None,
            "model_fingerprint": fingerprint(self.model_path), "sae_config_key": self.config_key,
            "sae_path": self.sae_path, "steering_layer": self.steering_layer, "feature_layer": self.feature_layer,
            "sampling": {"repetition_penalty": self.repetition_penalty,
                         "repetition_penalty_source": self.repetition_penalty_source,
                         "temperature": self.temperature, "top_p": 1.0, "top_k": -1, "min_p": 0.0},
            "legacy_prompt": self.legacy_prompt, "engine_args": getattr(self, "engine_args", None),
            "fast_request_lookup": getattr(self, "fast_lookup", None),
            "env": {k: v for k, v in os.environ.items() if k.startswith(("ESR_", "VLLM_")) and "KEY" not in k},
        }

    async def _run(self, prompt_ids: List[int], sampling_params: SamplingParams):
        final = None
        async for out in self.engine.generate({"prompt_token_ids": prompt_ids}, sampling_params, str(uuid.uuid4())):
            final = out
        return final

    async def generate(
        self,
        messages: List[Dict[str, str]],
        feature_interventions: Optional[List[Dict[str, float]]] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 512,
        seed: Optional[int] = None,
        prefill: Optional[str] = None,
    ) -> str:
        """Generate text with optional SAE feature interventions. With prefill, the model continues from that
        partial assistant response and the returned text includes it."""
        prompt_token_ids = self.build_prompt_ids(messages, prefill)
        rep_penalty = self.repetition_penalty
        sampling_params = SamplingParams(
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens,
            repetition_penalty=rep_penalty,
            seed=seed,
            extra_args=self._intervention_args(feature_interventions) or None,
        )
        final_output = await self._run(prompt_token_ids, sampling_params)
        generated_text = final_output.outputs[0].text
        return prefill + generated_text if prefill else generated_text

    async def generate_with_conversation(
        self,
        conversation: List[Dict[str, str]],
        feature_interventions: Optional[List[Dict[str, float]]] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 512,
        seed: Optional[int] = None,
        prefill: Optional[str] = None,
    ) -> str:
        """Generate the next assistant response for a full conversation history (the method the experiments use)."""
        return await self.generate(
            messages=conversation,
            feature_interventions=feature_interventions,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            prefill=prefill,
        )

    async def feature_activations(
        self,
        prompt_token_ids: List[int],
        feature_interventions: Optional[List[Dict]] = None,
        features: Optional[List[int]] = None,
        reduce: Optional[str] = None,
    ) -> torch.Tensor:
        """SAE activations after `feature_layer` over the given token ids (teacher-forced, one forward pass),
        optionally under interventions. Returns [n_tokens, n_features] (all latents unless `features` is given),
        or [n_features] with reduce='max'."""
        extra = self._intervention_args(feature_interventions)
        fn = functools.partial(sae_hooks.readout, sae_path=self.sae_path, features=features, reduce=reduce)
        extra.setdefault("apply_hooks", []).append(Hook(fn=fn, layer_indices=[self.feature_layer]))
        hook_index = str(len(extra["apply_hooks"]) - 1)  # results are keyed by position; the plugin pops extra_args
        final = await self._run(list(prompt_token_ids), SamplingParams(max_tokens=1, temperature=0.0, extra_args=extra))
        saved = final.hook_results[hook_index]
        return saved["max"] if reduce == "max" else saved["acts"][: len(prompt_token_ids)]
