"""Настройки из .env. Ключи берутся только из файла .env проекта, не из окружения."""
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent
PROVIDERS = ("auto", "api", "claude", "codex")


class ConfigError(Exception):
    """Ошибка в .env, понятная пользователю."""


@dataclass
class Settings:
    openai_key: str = field(default="", repr=False)
    anthropic_key: str = field(default="", repr=False)
    normal_provider: str = "auto"
    normal_base_url: str = "https://api.proxyapi.ru/v1"
    normal_model: str = "openai/gpt-5-mini"
    thinking_provider: str = "auto"
    thinking_base_url: str = "https://api.proxyapi.ru"
    thinking_model: str = "claude-sonnet-4-5"
    thinking_fallback: str = "claude-sonnet-5-5"
    thinking_budget: int = 1500
    thinking_effort: str = "high"
    cli_claude_model: str = "claude-sonnet-4-5"
    cli_codex_model: str = "gpt-6-luna"
    default_mode: int = 2
    system_prompt: str = "Вы полезный ассистент, отвечайте на русском языке."
    max_tokens: int = 8000
    timeout: float = 90.0
    max_retries: int = 2
    history_limit: int = 20
    history_file: Path = BASE_DIR / "history.json"
    log_level: str = "INFO"


def _number(env, name, default, kind, low, high):
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        raise ConfigError(f"{name}: ожидается число, а в .env «{raw}».") from None
    if not low <= value <= high:
        raise ConfigError(f"{name}: значение {raw} вне диапазона от {low} до {high}.")
    return value


def _choice(env, name, default, allowed):
    value = (env.get(name) or default).strip().lower()
    if value not in allowed:
        raise ConfigError(f"{name}: «{value}» не подходит, можно: {', '.join(allowed)}.")
    return value


def load_settings(env_path=None) -> Settings:
    path = Path(env_path) if env_path else BASE_DIR / ".env"
    env = dotenv_values(path, interpolate=False) if path.exists() else {}
    d = Settings()

    def text(name, default):
        return (env.get(name) or "").strip() or default

    s = Settings(
        openai_key=text("OPENAI_API_KEY", ""),
        anthropic_key=text("ANTHROPIC_API_KEY", ""),
        normal_provider=_choice(env, "NORMAL_PROVIDER", "auto", PROVIDERS),
        normal_base_url=text("NORMAL_BASE_URL", d.normal_base_url),
        normal_model=text("NORMAL_MODEL", d.normal_model),
        thinking_provider=_choice(env, "THINKING_PROVIDER", "auto", PROVIDERS),
        thinking_base_url=text("THINKING_BASE_URL", d.thinking_base_url),
        thinking_model=text("THINKING_MODEL", d.thinking_model),
        thinking_fallback=text("THINKING_FALLBACK_MODEL", d.thinking_fallback),
        thinking_budget=_number(env, "THINKING_BUDGET", d.thinking_budget, int, 1024, 32000),
        thinking_effort=_choice(env, "THINKING_EFFORT", "high", ("low", "medium", "high")),
        cli_claude_model=text("CLI_CLAUDE_MODEL", d.cli_claude_model),
        cli_codex_model=text("CLI_CODEX_MODEL", d.cli_codex_model),
        default_mode=_number(env, "DEFAULT_MODE", 2, int, 1, 2),
        system_prompt=text("SYSTEM_PROMPT", d.system_prompt),
        max_tokens=_number(env, "MAX_TOKENS", d.max_tokens, int, 256, 20000),
        timeout=_number(env, "REQUEST_TIMEOUT", d.timeout, float, 0.1, 600),
        max_retries=_number(env, "MAX_RETRIES", d.max_retries, int, 0, 10),
        history_limit=_number(env, "HISTORY_LIMIT", d.history_limit, int, 2, 200),
        history_file=BASE_DIR / text("HISTORY_FILE", "history.json"),
        log_level=_choice(env, "LOG_LEVEL", "info", ("debug", "info", "warning", "error")).upper(),
    )
    if s.thinking_budget >= s.max_tokens:
        raise ConfigError("THINKING_BUDGET должен быть меньше MAX_TOKENS.")
    return s
