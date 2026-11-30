from dataclasses import dataclass


@dataclass
class Reply:
    text: str
    model: str
    thinking: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    seconds: float = 0.0


class ProviderError(Exception):
    """Ошибка запроса. kind нужен для логов и тестов, текст видит пользователь."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def http_error(status, detail=""):
    """Код HTTP превращаем в понятное сообщение."""
    detail = " ".join(str(detail).split())[:200]
    tail = f" Ответ сервера: {detail}" if detail else ""
    if status in (401, 403):
        return ProviderError("auth", f"Ключ не принят (HTTP {status}). Проверьте ключ и адрес в .env.{tail}")
    if status == 402:
        return ProviderError("billing", f"Недостаточно средств на балансе (HTTP 402).{tail}")
    if status == 404 or (status == 400 and "model not supported" in detail.lower()):
        return ProviderError("not_found", f"Модель или адрес не найдены (HTTP {status}). Проверьте MODEL и BASE_URL.{tail}")
    if status == 429:
        return ProviderError("rate_limit", f"Превышен лимит запросов (HTTP 429). Подождите и повторите.{tail}")
    if status >= 500:
        return ProviderError("server", f"Сервис временно недоступен (HTTP {status}). Повторите позже.{tail}")
    return ProviderError("request", f"Запрос отклонён (HTTP {status}).{tail}")
