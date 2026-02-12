"""
LLM provider abstraction for drift analysis.

Supports Anthropic Claude (cloud) and MLX-LM (local) backends.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger("agenti.llm")


class LLMProvider(ABC):
    """Abstract base for LLM providers used by DriftAnalysisAgent."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 4000) -> str:
        """
        Generate a completion given system and user prompts.

        Returns the assistant's response text.
        """
        pass


class AnthropicProvider(LLMProvider):
    """Cloud provider using Anthropic Claude API."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        self._api_key = api_key
        self._model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from anthropic import Anthropic
            except ImportError:
                raise RuntimeError(
                    "The 'anthropic' package is required for Claude. "
                    "Install with: pip install anthropic"
                )
            if not self._api_key:
                raise ValueError(
                    "No Anthropic API key provided. Set ANTHROPIC_API_KEY "
                    "or configure anthropic_api_key in config."
                )
            self._client = Anthropic(api_key=self._api_key)
        return self._client

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 4000) -> str:
        client = self._get_client()
        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        except Exception as exc:
            logger.error("Anthropic API call failed: %s", exc)
            raise RuntimeError(f"LLM analysis failed: {exc}") from exc

        if not response.content:
            logger.warning("Claude returned empty content")
            return ""

        block = response.content[0]
        return getattr(block, "text", str(block))


class MLXProvider(LLMProvider):
    """
    Local provider using MLX-LM (Apple silicon).

    Supports Hugging Face model IDs (e.g. mlx-community/Qwen2-7B-Instruct-4bit)
    or local paths to downloaded models.
    """

    def __init__(self, model_path: str, max_tokens: int = 4000):
        self._model_path = model_path
        self._max_tokens = max_tokens
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        if self._model is None:
            try:
                from mlx_lm import load
            except ImportError:
                raise RuntimeError(
                    "The 'mlx-lm' package is required for local inference. "
                    "Install with: pip install mlx-lm"
                )
            logger.info("Loading MLX model from %s (first call may take a moment)", self._model_path)
            self._model, self._tokenizer = load(self._model_path)
            logger.info("MLX model loaded")

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: Optional[int] = None) -> str:
        self._load_model()
        n = max_tokens if max_tokens is not None else self._max_tokens

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            prompt = self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        except TypeError:
            # Older mlx-lm may not support tokenize=False
            prompt = self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
            )
            if hasattr(prompt, "tolist"):
                prompt = self._tokenizer.decode(prompt, skip_special_tokens=False)

        from mlx_lm import generate as mlx_generate

        response = mlx_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=n,
            verbose=False,
        )

        if hasattr(response, "strip"):
            return response.strip()
        return str(response).strip()


def create_llm_provider(
    provider: str,
    api_key: str = "",
    model: str = "claude-sonnet-4-20250514",
    model_path: str = "mlx-community/Qwen2-7B-Instruct-4bit",
    max_tokens: int = 4000,
) -> LLMProvider:
    """
    Factory to create the appropriate LLM provider.

    Args:
        provider: "anthropic" or "mlx"
        api_key: API key for Anthropic (ignored for mlx)
        model: Anthropic model ID (ignored for mlx)
        model_path: Hugging Face ID or local path for MLX (ignored for anthropic)
        max_tokens: Max tokens to generate
    """
    provider = (provider or "anthropic").lower()
    if provider == "anthropic":
        return AnthropicProvider(api_key=api_key, model=model)
    if provider == "mlx":
        return MLXProvider(model_path=model_path, max_tokens=max_tokens)
    raise ValueError(f"Unknown LLM provider: {provider}. Use 'anthropic' or 'mlx'.")
