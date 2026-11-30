"""Консольный текстовый помощник: две роли модели, история диалога, переключение провайдеров."""
import argparse
import logging
import os
import sys
import warnings

import providers
from config import BASE_DIR, ConfigError, load_settings
from history import History
from providers import ProviderError

log = logging.getLogger("text_agent")
EXIT_WORDS = {"exit", "quit", "q", "выход", "стоп", "пока", "/exit", "/quit", "/выход"}
MODES = {1: "обычная модель", 2: "думающая модель"}
HELP = """Команды:
  /mode 1            обычная модель (Chat Completions)
  /mode 2            думающая модель (Claude с размышлениями)
  /provider ИМЯ      api, claude, codex или auto (для текущего режима)
  /model ИМЯ         другая модель для текущего провайдера
  /status            что сейчас включено
  /history           показать историю диалога
  /clear             очистить историю
  /help              эта подсказка
  exit, quit, выход  завершить работу"""


def setup_logging(level):
    """Логи на экран (stderr) и в logs/agent.log. Тексты диалога и ключи в лог не пишем."""
    folder = BASE_DIR / "logs"
    folder.mkdir(exist_ok=True)
    form = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    root = logging.getLogger("text_agent")
    root.setLevel(level)
    root.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(folder / "agent.log", encoding="utf-8")):
        handler.setFormatter(form)
        root.addHandler(handler)


def drop_foreign_env():
    """Чужие настройки SDK из окружения не должны подменить ключ и адрес из .env."""
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "OPENAI_")):
            del os.environ[name]


class Agent:
    def __init__(self, settings, mode=None, history=None, out=print):
        self.s = settings
        self.out = out
        self.mode = mode or settings.default_mode
        self.history = history or History(settings.history_file, settings.history_limit).load()
        self.overrides = {1: {}, 2: {}}
        self.provider = self._build(self.mode)

    def _build(self, mode):
        return providers.build(mode, self.s, **self.overrides[mode])

    def set_mode(self, mode):
        self.mode = mode
        self.provider = self._build(mode)
        self.out(f"Режим {mode}: {MODES[mode]}. {self.provider.label}")
        log.info("Переключение: режим %s, %s", mode, self.provider.label)

    def ask(self, question):
        log.info("Запрос: режим %s, %s, сообщений в контексте %s", self.mode,
                 self.provider.label, len(self.history.context(question)))
        try:
            reply = self._request(question)
        except ProviderError as error:
            log.error("Ошибка запроса [%s]: %s", error.kind, error)
            self.out(f"Ошибка: {error}\nВопрос не сохранён в историю, можно повторить.")
            return None
        log.info("Ответ: %s, %.1f с, токены: вход %s, выход %s, размышления %s", reply.model, reply.seconds,
                 reply.input_tokens, reply.output_tokens, reply.thinking_tokens)
        self.show(reply)
        try:
            self.history.add(question, reply.text, reply.model)
        except OSError as error:
            log.error("История не записана: %s", error)
        return reply

    def _request(self, question):
        messages = self.history.context(question)
        try:
            return self.provider.ask(messages, self.s.system_prompt)
        except ProviderError as error:
            spare = self.s.thinking_fallback
            if (error.kind != "not_found" or self.mode != 2 or self.provider.kind not in ("api", "claude")
                    or "model" in self.overrides[2] or self.provider.model == spare):
                raise
            log.warning("Модель %s недоступна, перехожу на запасную %s", self.provider.model, spare)
            self.out(f"Модель {self.provider.model} недоступна, отвечает запасная {spare}.")
            self.provider = providers.build(2, self.s, self.provider.kind, spare)
            return self.provider.ask(messages, self.s.system_prompt)

    def show(self, reply):
        if self.mode == 2:
            self.out("\n--- Размышления ---")
            self.out(reply.thinking or "(текст размышлений модель не показала)")
            self.out("--- Ответ ---")
        self.out(reply.text)

        def num(value):
            return "нет данных" if value is None else str(value)
        line = f"[{reply.model} | {reply.seconds:.1f} с | вход {num(reply.input_tokens)} | выход {num(reply.output_tokens)}"
        if self.mode == 2:
            line += f" | из них размышления {num(reply.thinking_tokens)}"
        self.out(line + "]\n")

    def show_history(self):
        if not self.history.messages:
            self.out("История пуста.")
        for message in self.history.messages:
            who = "Вы" if message["role"] == "user" else "Помощник"
            self.out(f"{who}: {message['content']}")

    def handle(self, line):
        """Обрабатывает строку. False означает выход."""
        text = line.strip()
        if not text:
            return True
        if text.lower().rstrip("!.") in EXIT_WORDS:
            return False
        if not text.startswith("/"):
            self.ask(text)
            return True
        command, _, arg = text.partition(" ")
        arg = arg.strip()
        command = command.lower()
        if command == "/mode":
            if arg in ("1", "2"):
                self.set_mode(int(arg))
            else:
                self.out("Укажите режим: /mode 1 или /mode 2")
        elif command == "/provider":
            if arg.lower() not in ("api", "claude", "codex", "auto"):
                self.out("Укажите провайдера: api, claude, codex или auto")
            else:
                self.overrides[self.mode] = {} if arg.lower() == "auto" else {"provider": arg.lower()}
                self.set_mode(self.mode)
        elif command == "/model":
            if not arg or " " in arg or arg.startswith("-"):
                self.out("Укажите модель, например: /model claude-sonnet-5-5")
            else:
                self.overrides[self.mode]["model"] = arg
                self.set_mode(self.mode)
        elif command == "/status":
            self.out(f"Режим {self.mode}: {MODES[self.mode]}. {self.provider.label}. Сообщений в истории: {len(self.history.messages)}")
        elif command == "/history":
            self.show_history()
        elif command == "/clear":
            self.history.clear()
            self.out("История очищена.")
        elif command == "/help":
            self.out(HELP)
        else:
            self.out("Неизвестная команда. Список: /help")
        return True


def startup_log(agent, s):
    log.info("Запуск помощника. Файл .env: %s", "найден" if (BASE_DIR / ".env").exists() else "нет, значения по умолчанию")
    log.info("Ключ обычного режима: %s, ключ думающего режима: %s",
             "задан" if s.openai_key else "не задан", "задан" if s.anthropic_key else "не задан")
    log.info("Таймаут %g с, повторов SDK %s, история: %s сообщений", s.timeout, s.max_retries, len(agent.history.messages))
    for mode in (1, 2):
        provider = providers.build(mode, s, **agent.overrides[mode])
        try:
            provider.check()
            log.info("Режим %s (%s): %s", mode, MODES[mode], provider.label)
        except ProviderError as error:
            log.warning("Режим %s (%s) не готов: %s", mode, MODES[mode], error)
    if agent.history.warning:
        log.warning(agent.history.warning)


def choose_mode(default, read=input):
    while True:
        answer = read(f"Выберите режим: 1 обычная модель, 2 думающая модель (Enter = {default}): ").strip()
        if not answer:
            return default
        if answer in ("1", "2"):
            return int(answer)
        if answer.lower() in EXIT_WORDS:
            return None
        print("Введите 1 или 2.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Консольный текстовый помощник")
    parser.add_argument("--mode", type=int, choices=(1, 2), help="режим без вопроса при запуске")
    parser.add_argument("--check", action="store_true", help="показать настройки и выйти, без запросов к моделям")
    args = parser.parse_args(argv)
    try:
        s = load_settings()
    except ConfigError as error:
        print(f"Ошибка настроек: {error}", file=sys.stderr)
        return 2
    setup_logging(s.log_level)
    drop_foreign_env()
    # Предупреждение SDK об отключении модели пишем своими словами в лог запуска.
    warnings.filterwarnings("ignore", message="The model .* is deprecated")
    if s.thinking_model.endswith("claude-sonnet-4-5") or s.cli_claude_model == "claude-sonnet-4-5":
        log.warning("Claude Sonnet 4.5 отключается 30.11.2026, запасная модель: %s", s.thinking_fallback)
    agent = Agent(s)
    startup_log(agent, s)
    if args.check:
        return 0
    try:
        mode = args.mode or choose_mode(s.default_mode)
        if mode is None:
            print("До встречи!")
            return 0
        agent.set_mode(mode)
        if agent.history.messages:
            print(f"Загружена история: {len(agent.history.messages)} сообщений. Посмотреть: /history")
        print("Пишите вопрос. Команды: /help, выход: exit\n")
        while True:
            line = input("Вы: ")
            if not sys.stdin.isatty():
                print(line)  # при запуске из файла вопрос тоже виден в протоколе
            if not agent.handle(line):
                break
    except (KeyboardInterrupt, EOFError):
        print()
    print(f"До встречи! В истории {len(agent.history.messages)} сообщений.")
    log.info("Завершение работы.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
