from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from pretrain_eval.backends.base import ModelBackend, TokenLogprobResult
from pretrain_eval.schema import BackendCapabilities, BackendConfig, ProbeResponse


def resolve_api_key(config: BackendConfig, ephemeral_api_key: str | None = None) -> str | None:
    if ephemeral_api_key:
        return ephemeral_api_key
    env_override = os.environ.get("PRETRAIN_EVAL_API_KEY")
    if env_override:
        return env_override
    if config.api_key_env:
        return os.environ.get(config.api_key_env)
    return None


def _normalize_base_url(base_url: str | None) -> str:
    url = (base_url or "http://127.0.0.1:8001/v1").rstrip("/")
    return url


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _extract_echo_logprobs(
    choice: dict[str, Any],
) -> tuple[list[str], list[float | None], list[int] | None, list[dict[str, float] | None] | None]:
    """Normalize logprobs fields across vLLM, SGLang, llama.cpp, Together, Fireworks, OpenAI."""
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return [], [], None, None
    tokens = lp.get("tokens") or []
    token_logprobs = lp.get("token_logprobs") or []
    text_offset = lp.get("text_offset")
    top_logprobs = lp.get("top_logprobs")
    return tokens, token_logprobs, text_offset, top_logprobs


def probe_openai_endpoint(
    config: BackendConfig,
    ephemeral_api_key: str | None = None,
    timeout: float = 15.0,
) -> ProbeResponse:
    """Test connectivity, list served models, and probe prompt-logprob capability."""
    base_url = _normalize_base_url(config.base_url)
    api_key = resolve_api_key(config, ephemeral_api_key)
    headers = _build_headers(api_key)

    t0 = time.perf_counter()
    available_models: list[str] = []
    notes: list[str] = []

    try:
        with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as client:
            # 1. Check /models if exposed
            try:
                models_resp = client.get("/models")
                if models_resp.status_code == 200:
                    mdata = models_resp.json()
                    if isinstance(mdata, dict) and isinstance(mdata.get("data"), list):
                        available_models = [
                            str(m["id"]) for m in mdata["data"] if isinstance(m, dict) and "id" in m
                        ]
            except Exception as exc:
                notes.append(f"/models check skipped ({exc.__class__.__name__})")

            target_model = config.model_ref or (available_models[0] if available_models else "")
            if not target_model:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return ProbeResponse(
                    ok=bool(available_models),
                    latency_ms=round(latency_ms, 1),
                    capabilities=BackendCapabilities(
                        supports_generate=True,
                        supports_prompt_logprobs=False,
                        available_models=available_models,
                        notes="Server reachable, specify model_ref to probe prompt logprobs.",
                    ),
                    error=None if available_models else "No model_ref provided and /models returned empty.",
                )

            # 2. Probe /completions with echo=True + logprobs=1
            supports_prompt_lp = False
            supports_generate = False
            if config.api_mode in ("auto", "completions"):
                payload = {
                    "model": target_model,
                    "prompt": "The capital of France is Paris.",
                    "max_tokens": 0,
                    "echo": True,
                    "logprobs": 1,
                    "temperature": 0.0,
                }
                resp = client.post("/completions", json=payload)
                if resp.status_code == 200:
                    supports_generate = True
                    body = resp.json()
                    choices = body.get("choices") or []
                    if choices:
                        tokens, token_lps, _, _ = _extract_echo_logprobs(choices[0])
                        valid_lps = [v for v in token_lps if isinstance(v, (int, float))]
                        if len(valid_lps) >= 2:
                            supports_prompt_lp = True
                            notes.append(
                                f"/completions echo+logprobs verified ({len(tokens)} tokens, {len(valid_lps)} scored)."
                            )
                        else:
                            notes.append(
                                "/completions succeeded but did not return prompt token_logprobs."
                            )
                else:
                    # Retry max_tokens=1 for providers that disallow max_tokens=0 (e.g. Fireworks/Together quirks)
                    payload["max_tokens"] = 1
                    resp2 = client.post("/completions", json=payload)
                    if resp2.status_code == 200:
                        supports_generate = True
                        body = resp2.json()
                        choices = body.get("choices") or []
                        if choices:
                            tokens, token_lps, _, _ = _extract_echo_logprobs(choices[0])
                            valid_lps = [v for v in token_lps if isinstance(v, (int, float))]
                            if len(valid_lps) >= 2:
                                supports_prompt_lp = True
                                notes.append(
                                    f"/completions echo+logprobs verified with max_tokens=1 ({len(valid_lps)} scored)."
                                )
                            else:
                                notes.append(
                                    "/completions works for generation, but echo prompt logprobs are unavailable."
                                )
                    else:
                        notes.append(f"/completions returned HTTP {resp2.status_code}")

            # 3. Fallback probe /chat/completions if /completions failed or chat mode selected
            if not supports_generate and config.api_mode in ("auto", "chat"):
                chat_resp = client.post(
                    "/chat/completions",
                    json={
                        "model": target_model,
                        "messages": [{"role": "user", "content": "Say ok"}],
                        "max_tokens": 2,
                        "temperature": 0.0,
                    },
                )
                if chat_resp.status_code == 200:
                    supports_generate = True
                    notes.append(
                        "/chat/completions verified (generation only; BPB & cloze loglikelihood require /completions echo logprobs)."
                    )
                else:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    return ProbeResponse(
                        ok=False,
                        latency_ms=round(latency_ms, 1),
                        capabilities=BackendCapabilities(
                            supports_generate=False,
                            supports_prompt_logprobs=False,
                            available_models=available_models,
                            notes="; ".join(notes),
                        ),
                        error=f"Endpoint returned HTTP {chat_resp.status_code}: {chat_resp.text[:250]}",
                    )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ProbeResponse(
                ok=supports_generate,
                latency_ms=round(latency_ms, 1),
                capabilities=BackendCapabilities(
                    supports_generate=supports_generate,
                    supports_prompt_logprobs=supports_prompt_lp,
                    supports_loglikelihood_rolling=supports_prompt_lp,
                    supports_local_tokenizer=False,
                    available_models=available_models,
                    notes="; ".join(notes),
                ),
                error=None if supports_generate else "; ".join(notes),
            )
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ProbeResponse(
            ok=False,
            latency_ms=round(latency_ms, 1),
            capabilities=BackendCapabilities(
                supports_generate=False,
                supports_prompt_logprobs=False,
                available_models=available_models,
            ),
            error=f"{exc.__class__.__name__}: {exc}",
        )


class OpenAICompatBackend(ModelBackend):
    """Unified backend for vLLM, SGLang, llama.cpp server, Together, Fireworks, OpenRouter, OpenAI."""

    def __init__(
        self,
        config: BackendConfig,
        ephemeral_api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
    ) -> None:
        super().__init__(config)
        self.base_url = _normalize_base_url(config.base_url)
        self.api_key = resolve_api_key(config, ephemeral_api_key)
        self.max_retries = max_retries
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=_build_headers(self.api_key),
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=max(16, config.max_concurrent * 2),
                max_keepalive_connections=max(8, config.max_concurrent),
            ),
        )
        self._cached_caps: BackendCapabilities | None = None
        self._echo_max_tokens_zero_supported: bool | None = None

    def close(self) -> None:
        self._client.close()

    def capabilities(self) -> BackendCapabilities:
        if self._cached_caps is None:
            probe = probe_openai_endpoint(self.config, ephemeral_api_key=self.api_key)
            self._cached_caps = probe.capabilities
        return self._cached_caps

    def _post_with_retry(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(path, json=payload)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2.0**attempt * 0.5, 10.0))
                    continue
                raise RuntimeError(
                    f"OpenAI-compatible endpoint {self.base_url}{path} returned HTTP "
                    f"{resp.status_code}: {resp.text[:300]}"
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt * 0.5, 10.0))
                    continue
                raise RuntimeError(f"Request failed after {self.max_retries} retries: {exc}") from exc
        raise RuntimeError(f"Request failed: {last_err}")

    def _request_echo_logprobs(self, prompt: str) -> dict[str, Any]:
        max_tok = 0 if self._echo_max_tokens_zero_supported is not False else 1
        payload: dict[str, Any] = {
            "model": self.config.model_ref,
            "prompt": prompt,
            "max_tokens": max_tok,
            "echo": True,
            "logprobs": 1,
            "temperature": 0.0,
        }
        try:
            body = self._post_with_retry("/completions", payload)
            if max_tok == 0:
                self._echo_max_tokens_zero_supported = True
        except RuntimeError:
            if max_tok == 0:
                self._echo_max_tokens_zero_supported = False
                payload["max_tokens"] = 1
                body = self._post_with_retry("/completions", payload)
            else:
                raise
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("Completions response contained no choices.")
        return choices[0]

    def score_text(
        self,
        text: str,
        *,
        max_seq_len: int | None = None,
        stride: int | None = None,
    ) -> TokenLogprobResult:
        if not text:
            return TokenLogprobResult(total_logprob=0.0, num_tokens=0, num_bytes=0)

        # Character-window fallback chunking when text is huge relative to max_seq_len
        limit_tokens = max_seq_len or self.config.max_seq_len or 2048
        approx_char_limit = max(512, limit_tokens * 3)
        chunks: list[str] = []
        if len(text) <= approx_char_limit:
            chunks = [text]
        else:
            step = max(256, approx_char_limit // 2)
            pos = 0
            while pos < len(text):
                chunks.append(text[pos : pos + approx_char_limit])
                if pos + approx_char_limit >= len(text):
                    break
                pos += step

        total_lp = 0.0
        total_tokens = 0
        total_bytes = 0
        token_records: list[tuple[int, float, int]] = []
        running_pos = 0

        for chunk_idx, chunk in enumerate(chunks):
            choice = self._request_echo_logprobs(chunk)
            tokens, token_lps, text_offsets, _ = _extract_echo_logprobs(choice)
            if not token_lps:
                raise RuntimeError(
                    "Endpoint did not return prompt token_logprobs. "
                    "BPB evaluation requires /completions with echo=True and logprobs=1."
                )

            # Drop generated trailing token if max_tokens=1 was needed
            prompt_len = len(chunk)
            usable = len(token_lps)
            if self._echo_max_tokens_zero_supported is False and usable > 1:
                if text_offsets and len(text_offsets) == usable:
                    while usable > 0 and text_offsets[usable - 1] >= prompt_len:
                        usable -= 1
                else:
                    usable -= 1

            # For overlapping chunks (chunk_idx > 0), only score the second half to preserve context
            skip_chars = (len(chunk) // 2) if chunk_idx > 0 else 0

            for i in range(usable):
                lp = token_lps[i]
                if lp is None:
                    continue
                if text_offsets and i < len(text_offsets):
                    start_c = text_offsets[i]
                    end_c = text_offsets[i + 1] if (i + 1 < usable and i + 1 < len(text_offsets)) else prompt_len
                    if start_c < skip_chars:
                        continue
                    seg = chunk[start_c:end_c]
                    b_len = len(seg.encode("utf-8"))
                else:
                    tok_str = str(tokens[i]) if i < len(tokens) else ""
                    b_len = len(tok_str.encode("utf-8"))

                lp_f = float(lp)
                total_lp += lp_f
                total_tokens += 1
                total_bytes += b_len
                token_records.append((running_pos, lp_f, b_len))
                running_pos += 1

        return TokenLogprobResult(
            total_logprob=total_lp,
            num_tokens=total_tokens,
            num_bytes=total_bytes,
            token_records=token_records,
        )

    def _score_one_pair(self, pair: tuple[str, str]) -> tuple[float, bool]:
        context, continuation = pair
        full_prompt = context + continuation
        choice = self._request_echo_logprobs(full_prompt)
        tokens, token_lps, text_offsets, top_lps = _extract_echo_logprobs(choice)
        if not token_lps:
            raise RuntimeError("Endpoint did not return token_logprobs for loglikelihood scoring.")

        ctx_len = len(context)
        full_len = len(full_prompt)
        usable = len(token_lps)
        if self._echo_max_tokens_zero_supported is False and usable > 1:
            if text_offsets and len(text_offsets) == usable:
                while usable > 0 and text_offsets[usable - 1] >= full_len:
                    usable -= 1
            else:
                usable -= 1

        total_lp = 0.0
        is_greedy = True
        matched_any = False

        if text_offsets and len(text_offsets) >= usable:
            for i in range(usable):
                if text_offsets[i] >= ctx_len and text_offsets[i] < full_len:
                    lp = token_lps[i]
                    if lp is None:
                        continue
                    matched_any = True
                    total_lp += float(lp)
                    if top_lps and i < len(top_lps) and isinstance(top_lps[i], dict) and top_lps[i]:
                        top_tok = max(top_lps[i].items(), key=lambda kv: kv[1])[0]
                        if i < len(tokens) and tokens[i] != top_tok:
                            is_greedy = False
        else:
            # Fallback: accumulate decoded token text lengths to locate continuation start
            cum = 0
            for i in range(usable):
                tok_str = str(tokens[i]) if i < len(tokens) else ""
                start = cum
                cum += len(tok_str)
                if start >= ctx_len:
                    lp = token_lps[i]
                    if lp is None:
                        continue
                    matched_any = True
                    total_lp += float(lp)
                    if top_lps and i < len(top_lps) and isinstance(top_lps[i], dict) and top_lps[i]:
                        top_tok = max(top_lps[i].items(), key=lambda kv: kv[1])[0]
                        if tok_str != top_tok:
                            is_greedy = False

        if not matched_any and usable > 0:
            # Edge case: continuation merged into last token of context
            last_lp = token_lps[usable - 1]
            if last_lp is not None:
                total_lp = float(last_lp)
        return total_lp, is_greedy

    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        if not requests:
            return []
        workers = max(1, min(self.config.max_concurrent, len(requests)))
        if workers == 1:
            return [self._score_one_pair(r) for r in requests]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self._score_one_pair, requests))

    def _generate_one(
        self,
        prompt: str,
        max_new_tokens: int,
        stop: list[str] | None,
        temperature: float,
    ) -> str:
        use_chat = self.config.api_mode == "chat"
        if not use_chat:
            payload: dict[str, Any] = {
                "model": self.config.model_ref,
                "prompt": prompt,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
            }
            if stop:
                payload["stop"] = stop
            try:
                body = self._post_with_retry("/completions", payload)
                choices = body.get("choices") or []
                return str(choices[0].get("text", "")) if choices else ""
            except RuntimeError:
                if self.config.api_mode == "completions":
                    raise
                use_chat = True

        chat_payload: dict[str, Any] = {
            "model": self.config.model_ref,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        if stop:
            chat_payload["stop"] = stop
        body = self._post_with_retry("/chat/completions", chat_payload)
        choices = body.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content", ""))

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[str]:
        if not prompts:
            return []
        workers = max(1, min(self.config.max_concurrent, len(prompts)))
        if workers == 1:
            return [self._generate_one(p, max_new_tokens, stop, temperature) for p in prompts]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(
                pool.map(
                    lambda p: self._generate_one(p, max_new_tokens, stop, temperature),
                    prompts,
                )
            )
