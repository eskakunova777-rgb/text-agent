"""Слой провайдеров: у всех один метод ask(messages, system) -> Reply."""
from .api import AnthropicThinkingProvider, OpenAIChatProvider
from .base import ProviderError, Reply
from .cli import ClaudeCliProvider, CodexCliProvider


def resolve(choice, key, fallback):
    """auto: API при наличии ключа, иначе CLI по подписке."""
    if choice == "auto":
        return "api" if key else fallback
    return choice


def build(mode, s, provider=None, model=None):
    """Создаёт провайдера для режима 1 (обычный) или 2 (думающий)."""
    thinking = mode == 2
    if thinking:
        name = provider or resolve(s.thinking_provider, s.anthropic_key, "claude")
    else:
        name = provider or resolve(s.normal_provider, s.openai_key, "codex")

    if name == "claude":
        return ClaudeCliProvider(model or s.cli_claude_model, s.timeout, thinking, s.thinking_effort)
    if name == "codex":
        return CodexCliProvider(model or s.cli_codex_model, s.timeout, thinking, s.thinking_effort)
    if thinking:
        return AnthropicThinkingProvider(
            s.anthropic_key, s.thinking_base_url, model or s.thinking_model, s.timeout,
            s.max_retries, s.max_tokens, s.thinking_budget, s.thinking_effort)
    return OpenAIChatProvider(
        s.openai_key, s.normal_base_url, model or s.normal_model, s.timeout,
        s.max_retries, s.max_tokens)
