from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from pretrain_eval.backends.base import ModelBackend, TokenLogprobResult
from pretrain_eval.schema import BackendCapabilities, BackendConfig, ProbeResponse


def _resolve_torch_dtype(torch_mod: Any, dtype_str: str | None) -> Any:
    if not dtype_str or dtype_str == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    return mapping.get(dtype_str.lower(), "auto")


def probe_hf_local(config: BackendConfig) -> ProbeResponse:
    """Verify local HF path/dependencies without loading full model weights."""
    notes: list[str] = []
    ref = config.model_ref.strip()
    if not ref:
        return ProbeResponse(
            ok=False,
            capabilities=BackendCapabilities(),
            error="model_ref is empty.",
        )

    try:
        import torch
        import transformers  # noqa: F401
    except ImportError:
        return ProbeResponse(
            ok=False,
            capabilities=BackendCapabilities(),
            error="PyTorch / transformers not installed. Run: uv sync --extra hf",
        )

    import torch

    cuda_avail = torch.cuda.is_available()
    notes.append(f"torch {torch.__version__}, cuda={'available' if cuda_avail else 'cpu-only'}")

    p = Path(ref).expanduser()
    if p.exists():
        cfg_file = p / "config.json"
        if cfg_file.exists():
            notes.append(f"Local HF checkpoint verified at {p}")
        else:
            notes.append(f"Directory exists at {p} (warning: no config.json found)")
    else:
        notes.append(f"Will resolve '{ref}' via HuggingFace Hub cache/download")

    return ProbeResponse(
        ok=True,
        latency_ms=0.0,
        capabilities=BackendCapabilities(
            supports_generate=True,
            supports_prompt_logprobs=True,
            supports_loglikelihood_rolling=True,
            supports_local_tokenizer=True,
            available_models=[ref],
            notes="; ".join(notes),
        ),
    )


class HFLocalBackend(ModelBackend):
    """Local HuggingFace transformers + PyTorch backend for base models & safetensors checkpoints."""

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HFLocalBackend requires the 'hf' optional dependencies. Run: uv sync --extra hf"
            ) from exc

        self._torch = torch
        self._F = F

        trust_remote_code = bool(config.extra.get("trust_remote_code", False))
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_ref,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        dtype = _resolve_torch_dtype(torch, config.dtype)
        device_pref = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "trust_remote_code": trust_remote_code,
        }
        if device_pref == "auto":
            load_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(config.model_ref, **load_kwargs)
        if device_pref != "auto":
            self.model.to(device_pref)
        self.model.eval()

        self.device = next(self.model.parameters()).device
        model_max = getattr(self.model.config, "max_position_embeddings", None) or getattr(
            self.model.config, "n_positions", 2048
        )
        self.max_seq_len = int(config.max_seq_len or min(model_max, 8192))

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            supports_generate=True,
            supports_prompt_logprobs=True,
            supports_loglikelihood_rolling=True,
            supports_local_tokenizer=True,
            available_models=[self.config.model_ref],
            notes=f"Local HF on {self.device} (max_seq_len={self.max_seq_len})",
        )

    def _token_byte_lengths(self, token_ids: list[int]) -> list[int]:
        """Compute exact incremental UTF-8 byte lengths for decoded tokens."""
        lengths: list[int] = []
        prev_bytes = 0
        # Decode prefixes incrementally so BPE spaces / multi-byte UTF-8 sequences stay exact
        for i in range(len(token_ids)):
            cur = self.tokenizer.decode(token_ids[: i + 1], skip_special_tokens=False)
            cur_bytes = len(cur.encode("utf-8"))
            delta = max(0, cur_bytes - prev_bytes)
            lengths.append(delta)
            prev_bytes = cur_bytes
        return lengths

    def score_text(
        self,
        text: str,
        *,
        max_seq_len: int | None = None,
        stride: int | None = None,
    ) -> TokenLogprobResult:
        torch = self._torch
        F = self._F
        if not text:
            return TokenLogprobResult(total_logprob=0.0, num_tokens=0, num_bytes=0)

        enc = self.tokenizer(text, add_special_tokens=True, return_offsets_mapping=False)
        input_ids: list[int] = enc["input_ids"]
        if len(input_ids) < 2:
            return TokenLogprobResult(total_logprob=0.0, num_tokens=0, num_bytes=0)

        # Compute exact UTF-8 byte lengths using offset_mapping when fast tokenizer supports it
        byte_lens: list[int]
        try:
            enc_off = self.tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
            offsets = enc_off["offset_mapping"]
            byte_lens = [
                len(text[start:end].encode("utf-8")) if end > start else 0
                for start, end in offsets
            ]
        except Exception:
            byte_lens = self._token_byte_lengths(input_ids)

        win = min(max_seq_len or self.max_seq_len, self.max_seq_len)
        step = min(stride or max(1, win // 2), win)

        total_lp = 0.0
        total_tokens = 0
        total_bytes = 0
        token_records: list[tuple[int, float, int]] = []

        seq_len = len(input_ids)
        prev_end = 0

        with torch.inference_mode():
            for begin in range(0, seq_len, step):
                end = min(begin + win, seq_len)
                if end <= prev_end:
                    break
                # Target positions we haven't scored yet: [max(1, prev_end), end)
                score_start_global = max(1, prev_end)
                chunk_ids = torch.tensor([input_ids[begin:end]], dtype=torch.long, device=self.device)
                logits = self.model(chunk_ids).logits  # [1, L, V]
                log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                targets = chunk_ids[:, 1:]
                gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).squeeze(0).cpu().tolist()

                local_offset = score_start_global - (begin + 1)
                for idx in range(max(0, local_offset), len(gathered)):
                    global_pos = begin + 1 + idx
                    lp_val = float(gathered[idx])
                    b_len = int(byte_lens[global_pos]) if global_pos < len(byte_lens) else 0
                    total_lp += lp_val
                    total_tokens += 1
                    total_bytes += b_len
                    token_records.append((global_pos, lp_val, b_len))

                prev_end = end
                if end == seq_len:
                    break

        return TokenLogprobResult(
            total_logprob=total_lp,
            num_tokens=total_tokens,
            num_bytes=total_bytes,
            token_records=token_records,
        )

    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        torch = self._torch
        F = self._F
        results: list[tuple[float, bool]] = []

        with torch.inference_mode():
            for context, continuation in requests:
                ctx_ids = self.tokenizer.encode(context, add_special_tokens=True) if context else []
                full_ids = self.tokenizer.encode(context + continuation, add_special_tokens=True)
                if not full_ids:
                    results.append((0.0, False))
                    continue

                if not ctx_ids and self.tokenizer.bos_token_id is not None and full_ids[0] != self.tokenizer.bos_token_id:
                    full_ids = [self.tokenizer.bos_token_id, *full_ids]
                    cont_start = 1
                else:
                    cont_start = len(ctx_ids)

                # Truncate from left if longer than max_seq_len
                if len(full_ids) > self.max_seq_len:
                    drop = len(full_ids) - self.max_seq_len
                    full_ids = full_ids[drop:]
                    cont_start = max(1, cont_start - drop)

                cont_start = max(1, min(cont_start, len(full_ids)))
                if cont_start >= len(full_ids):
                    results.append((0.0, False))
                    continue

                inp = torch.tensor([full_ids], dtype=torch.long, device=self.device)
                logits = self.model(inp).logits[0, cont_start - 1 : -1, :].float()
                targets = inp[0, cont_start:]
                lps = F.log_softmax(logits, dim=-1)
                tok_lps = lps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                greedy_tokens = logits.argmax(dim=-1)
                is_greedy = bool((greedy_tokens == targets).all().item())
                results.append((float(tok_lps.sum().item()), is_greedy))

        return results

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[str]:
        torch = self._torch
        outputs: list[str] = []
        do_sample = temperature > 0.0

        with torch.inference_mode():
            for prompt in prompts:
                enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
                input_ids = enc["input_ids"].to(self.device)
                if input_ids.shape[1] > self.max_seq_len - 1:
                    input_ids = input_ids[:, -(self.max_seq_len - 1) :]

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature

                out_ids = self.model.generate(input_ids=input_ids, **gen_kwargs)
                new_tokens = out_ids[0, input_ids.shape[1] :]
                text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                if stop:
                    earliest = len(text)
                    for s in stop:
                        idx = text.find(s)
                        if idx != -1 and idx < earliest:
                            earliest = idx
                    text = text[:earliest]
                outputs.append(text)
        return outputs

    def close(self) -> None:
        try:
            del self.model
        except AttributeError:
            pass
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
