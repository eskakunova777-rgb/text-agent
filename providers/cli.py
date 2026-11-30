"""Вызов моделей через установленные Claude Code и Codex, по подписке, без ключа.

Это не HTTP-запрос к API: запускается программа, в которую пользователь уже вошёл.
Файлы авторизации здесь не читаются. Модель запускается без инструментов,
в пустой временной папке и с минимальным окружением.
"""
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time

from .base import ProviderError, Reply

ENV_KEEP = ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR")


def clean_env():
    """Ключи и прочие переменные программе не передаём."""
    return {k: os.environ[k] for k in ENV_KEEP if k in os.environ}


def transcript(messages):
    """CLI принимает один текст, поэтому диалог складываем в него целиком."""
    if len(messages) == 1:
        return messages[0]["content"]
    past = json.dumps(messages[:-1], ensure_ascii=False, indent=1)
    return ("Ниже история нашего диалога в формате JSON (user это я, assistant это вы). "
            "Учитывайте её и ответьте только на новое сообщение.\n\n"
            f"ИСТОРИЯ:\n{past}\n\nНОВОЕ СООБЩЕНИЕ:\n{messages[-1]['content']}")


def run(command, prompt, timeout):
    """Запуск с передачей текста через stdin. По таймауту закрываем всю группу процессов."""
    if not shutil.which(command[0]):
        raise ProviderError("not_installed", f"Программа {command[0]} не найдена. Установите её или выберите другой провайдер.")
    with tempfile.TemporaryDirectory(prefix="text_agent_") as folder:
        process = subprocess.Popen(
            command, cwd=folder, env=clean_env(), text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True)
        try:
            out, err = process.communicate(prompt, timeout=timeout)
        except BaseException as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
            process.communicate()
            if isinstance(error, subprocess.TimeoutExpired):
                raise ProviderError("timeout", f"{command[0]} не ответил за {timeout:g} с.") from None
            raise
    return out, err, process.returncode


def json_lines(out):
    for line in out.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def cli_error(name, text, status=None):
    """Разбираем сообщение CLI на те же виды ошибок, что и у API."""
    text = " ".join(str(text).split())[:250]
    low = text.lower()
    if status == 401 or any(w in low for w in ("not logged in", "/login", "unauthorized", "401")):
        return ProviderError("auth", f"{name}: нет входа в аккаунт. Войдите в программу и повторите.")
    if status == 429 or any(w in low for w in ("rate limit", "usage limit", "429", "hit your limit")):
        return ProviderError("rate_limit", f"{name}: исчерпан лимит подписки. {text}")
    if status == 404 or any(w in low for w in ("model is not supported", "issue with the selected model", "model not found")):
        return ProviderError("not_found", f"{name}: модель недоступна. {text}")
    return ProviderError("cli", f"{name}: ошибка. {text or 'Нет описания.'}")


class ClaudeCliProvider:
    kind = "claude"

    def __init__(self, model, timeout, thinking=True, effort="high"):
        self.model, self.timeout, self.thinking, self.effort = model, timeout, thinking, effort

    @property
    def label(self):
        return f"Claude Code CLI (подписка), модель {self.model}"

    def check(self):
        if not shutil.which("claude"):
            raise ProviderError("not_installed", "Программа claude не найдена.")

    def command(self, system):
        return [
            "claude", "-p", "--model", self.model, "--system-prompt", system,
            "--tools", "", "--strict-mcp-config", "--setting-sources", "",
            "--disable-slash-commands", "--no-session-persistence",
            "--effort", self.effort if self.thinking else "low",
            # Флаг есть в Claude Code 2.1.296, хотя в --help не описан. Настройка
            # showThinkingSummaries показывает текст только у Sonnet 4.5.
            "--thinking-display", "summarized" if self.thinking else "omitted",
            "--output-format", "stream-json", "--verbose"]

    def ask(self, messages, system):
        started = time.monotonic()
        out, err, code = run(self.command(system), transcript(messages), self.timeout)
        thinking, result, model = [], None, self.model
        for event in json_lines(out):
            if event.get("type") == "assistant":
                message = event.get("message") or {}
                model = message.get("model") or model
                for block in message.get("content") or []:
                    if block.get("type") == "thinking" and block.get("thinking"):
                        thinking.append(block["thinking"])
            elif event.get("type") == "result":
                result = event
        if result is None:
            raise cli_error("Claude Code", err or f"код выхода {code}")
        if result.get("is_error"):
            raise cli_error("Claude Code", result.get("result") or err, result.get("api_error_status"))
        text = (result.get("result") or "").strip()
        if not text:
            raise ProviderError("empty", "Пустой ответ модели.")
        usage = result.get("usage") or {}
        tokens_in = sum(usage.get(k) or 0 for k in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return Reply(
            text=text, model=model, thinking="\n".join(thinking).strip(),
            input_tokens=tokens_in, output_tokens=usage.get("output_tokens"),
            thinking_tokens=(usage.get("output_tokens_details") or {}).get("thinking_tokens"),
            seconds=time.monotonic() - started)


class CodexCliProvider:
    kind = "codex"
    # У codex exec нет флага «без инструментов», поэтому отключаем их по одному.
    OFF = ("shell_tool", "unified_exec", "plugins", "apps", "hooks", "multi_agent",
           "image_generation", "skill_search", "view_image", "browser_use", "computer_use")

    def __init__(self, model, timeout, thinking=False, effort="high"):
        self.model, self.timeout, self.thinking, self.effort = model, timeout, thinking, effort

    @property
    def label(self):
        return f"Codex CLI (подписка), модель {self.model}"

    def check(self):
        if not shutil.which("codex"):
            raise ProviderError("not_installed", "Программа codex не найдена.")

    def command(self):
        command = [
            "codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "--ignore-user-config", "--ignore-rules",
            "-m", self.model, "-c", 'web_search="disabled"',
            "-c", f'model_reasoning_effort="{self.effort if self.thinking else "low"}"']
        if self.thinking:
            command += ["-c", 'model_reasoning_summary="detailed"']
        for name in self.OFF:
            command += ["--disable", name]
        return command + ["-"]

    def ask(self, messages, system):
        started = time.monotonic()
        prompt = f"ИНСТРУКЦИЯ: {system}\n\n{transcript(messages)}"
        out, err, code = run(self.command(), prompt, self.timeout)
        answers, thinking, usage, failure = [], [], {}, ""
        for event in json_lines(out):
            kind = event.get("type")
            if kind == "item.completed":
                item = event.get("item") or {}
                if item.get("type") == "agent_message":
                    answers.append(item.get("text") or "")
                elif item.get("type") == "reasoning":
                    thinking.append(item.get("text") or "")
            elif kind == "turn.completed":
                usage = event.get("usage") or {}
            elif kind == "turn.failed":
                failure = (event.get("error") or {}).get("message") or "ошибка"
            elif kind == "error":
                failure = event.get("message") or failure
        if not usage and (failure or code):
            raise cli_error("Codex", failure or err or f"код выхода {code}")
        text = answers[-1].strip() if answers else ""
        if not text:
            raise ProviderError("empty", "Пустой ответ модели.")
        return Reply(
            text=text, model=self.model, thinking="\n".join(thinking).strip(),
            input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
            thinking_tokens=usage.get("reasoning_output_tokens"),
            seconds=time.monotonic() - started)
