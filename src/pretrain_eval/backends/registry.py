from __future__ import annotations

from pretrain_eval.backends.base import ModelBackend
from pretrain_eval.backends.custom_ckpt import CustomCheckpointBackend, probe_custom_ckpt
from pretrain_eval.backends.hf_local import HFLocalBackend, probe_hf_local
from pretrain_eval.backends.mock import MockBackend, probe_mock
from pretrain_eval.backends.openai_compat import OpenAICompatBackend, probe_openai_endpoint
from pretrain_eval.schema import BackendConfig, ProbeResponse


def create_backend(
    config: BackendConfig,
    ephemeral_api_key: str | None = None,
) -> ModelBackend:
    if config.type == "hf_local":
        return HFLocalBackend(config)
    if config.type == "openai_compat":
        return OpenAICompatBackend(config, ephemeral_api_key=ephemeral_api_key)
    if config.type == "custom_ckpt":
        return CustomCheckpointBackend(config)
    if config.type == "mock":
        return MockBackend(config)
    raise ValueError(f"Unsupported backend type: {config.type}")


def probe_backend(
    config: BackendConfig,
    ephemeral_api_key: str | None = None,
) -> ProbeResponse:
    if config.type == "hf_local":
        return probe_hf_local(config)
    if config.type == "openai_compat":
        return probe_openai_endpoint(config, ephemeral_api_key=ephemeral_api_key)
    if config.type == "custom_ckpt":
        return probe_custom_ckpt(config)
    if config.type == "mock":
        return probe_mock(config)
    raise ValueError(f"Unsupported backend type: {config.type}")
