"""Настоящие HTTP-запросы к API с ключом: ProxyAPI, OpenRouter и совместимые."""
import time

import anthropic
import openai

from .base import ProviderError, Reply, http_error

NO_KEY = "Не задан {name} в .env. Впишите ключ или переключитесь на CLI командой /provider {cli}."


def _detail(error):
    """Короткое описание из тела ответа. В лог и на экран заголовки с ключом не попадают."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body.get("error")
        if isinstance(inner, dict):
            inner = inner.get("message")
        return inner or body.get("message") or body.get("detail") or ""
    return ""


class OpenAIChatProvider:
    """Режим 1: Chat Completions через библиотеку openai."""

    kind = "api"

    def __init__(self, key, base_url, model, timeout, max_retries, max_tokens):
        self.key, self.base_url, self.model = key, base_url, model
        self.timeout, self.max_retries, self.max_tokens = timeout, max_retries, max_tokens

    @property
    def label(self):
        return f"API Chat Completions, {self.base_url}, модель {self.model}"

    def check(self):
        if not self.key:
            raise ProviderError("auth", NO_KEY.format(name="OPENAI_API_KEY", cli="codex"))

    def ask(self, messages, system):
        self.check()
        started = time.monotonic()
        try:
            with openai.OpenAI(api_key=self.key, base_url=self.base_url, timeout=self.timeout,
                               max_retries=self.max_retries) as client:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, *messages],
                    max_completion_tokens=self.max_tokens,
                )
        except openai.APITimeoutError:
            raise ProviderError("timeout", f"Сервер не ответил за {self.timeout:g} с.") from None
        except openai.APIConnectionError:
            raise ProviderError("network", f"Нет связи с {self.base_url}.") from None
        except openai.APIStatusError as error:
            raise http_error(error.status_code, _detail(error)) from None
        except (openai.OpenAIError, ValueError) as error:
            raise ProviderError("format", f"Неожиданный ответ сервера: {type(error).__name__}.") from None

        choices = getattr(response, "choices", None)
        if not choices:
            raise ProviderError("format", "Сервер вернул ответ без текста. Проверьте BASE_URL.")
        message = choices[0].message
        text = (message.content or "").strip()
        if not text:
            raise ProviderError("empty", f"Пустой ответ модели (причина: {choices[0].finish_reason}).")
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        return Reply(
            text=text, model=response.model or self.model,
            thinking=getattr(message, "reasoning", None) or "",
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            thinking_tokens=getattr(details, "reasoning_tokens", None),
            seconds=time.monotonic() - started)


# Claude 4.5 и старше принимают бюджет токенов, более новые модели только adaptive.
BUDGET_MODELS = ("claude-sonnet-4-5", "claude-opus-4-5", "claude-haiku-4-5")


def thinking_params(model, budget, effort):
    short = model.split("/")[-1].replace(".", "-")
    if short.startswith(BUDGET_MODELS):
        return {"thinking": {"type": "enabled", "budget_tokens": budget}}
    return {"thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": effort}}


class AnthropicThinkingProvider:
    """Режим 2: Claude с размышлениями через библиотеку anthropic."""

    kind = "api"

    def __init__(self, key, base_url, model, timeout, max_retries, max_tokens, budget, effort):
        self.key, self.base_url, self.model = key, base_url, model
        self.timeout, self.max_retries, self.max_tokens = timeout, max_retries, max_tokens
        self.budget, self.effort = budget, effort

    @property
    def label(self):
        return f"API Messages, {self.base_url}, модель {self.model}"

    def check(self):
        if not self.key:
            raise ProviderError("auth", NO_KEY.format(name="ANTHROPIC_API_KEY", cli="claude"))

    def ask(self, messages, system):
        self.check()
        started = time.monotonic()
        try:
            with anthropic.Anthropic(api_key=self.key, base_url=self.base_url, timeout=self.timeout,
                                     max_retries=self.max_retries) as client:
                response = client.messages.create(
                    model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
                    **thinking_params(self.model, self.budget, self.effort))
        except anthropic.APITimeoutError:
            raise ProviderError("timeout", f"Сервер не ответил за {self.timeout:g} с.") from None
        except anthropic.APIConnectionError:
            raise ProviderError("network", f"Нет связи с {self.base_url}.") from None
        except anthropic.APIStatusError as error:
            raise http_error(error.status_code, _detail(error)) from None
        except (anthropic.AnthropicError, ValueError) as error:
            raise ProviderError("format", f"Неожиданный ответ сервера: {type(error).__name__}.") from None

        if getattr(response, "stop_reason", None) == "refusal":
            raise ProviderError("refusal", "Модель отказалась отвечать на этот запрос.")
        blocks = getattr(response, "content", None)
        if not isinstance(blocks, list):
            raise ProviderError("format", "Сервер вернул ответ без текста. Проверьте BASE_URL.")
        text = "\n".join(b.text for b in blocks if b.type == "text").strip()
        thinking = "\n".join(b.thinking for b in blocks if b.type == "thinking").strip()
        if not text:
            raise ProviderError("empty", f"Пустой ответ модели (причина: {response.stop_reason}).")
        usage = response.usage
        details = getattr(usage, "output_tokens_details", None)
        return Reply(
            text=text, model=response.model or self.model, thinking=thinking,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            thinking_tokens=getattr(details, "thinking_tokens", None),
            seconds=time.monotonic() - started)
