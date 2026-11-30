import json

import pytest

import providers
from config import ConfigError, Settings, load_settings
from history import History
from providers.api import AnthropicThinkingProvider, OpenAIChatProvider, thinking_params
from providers.base import ProviderError, Reply
from providers.cli import ClaudeCliProvider, CodexCliProvider
from text_agent import Agent, choose_mode

ASK = [{"role": "user", "content": "Привет"}]
CHAT_OK = {"id": "1", "object": "chat.completion", "created": 1, "model": "gpt-test",
           "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Здравствуйте"}}],
           "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12,
                     "completion_tokens_details": {"reasoning_tokens": 3}}}
MSG_OK = {"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
          "stop_reason": "end_turn", "stop_sequence": None,
          "content": [{"type": "thinking", "thinking": "Думаю", "signature": "s"}, {"type": "text", "text": "Ответ"}],
          "usage": {"input_tokens": 39, "output_tokens": 65}}


def chat(server, retries=0, timeout=5):
    return OpenAIChatProvider("k-test", server.url + "/v1", "openai/gpt-5-mini", timeout, retries, 500)


def claude_api(server, retries=0, timeout=5, model="claude-sonnet-4-5"):
    return AnthropicThinkingProvider("k-test", server.url, model, timeout, retries, 8000, 1500, "high")


# --- API ---
def test_chat_sends_context_and_reads_usage(server):
    server.reply((200, CHAT_OK))
    r = chat(server).ask([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, *ASK], "система")
    request = server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert [m["role"] for m in request["body"]["messages"]] == ["system", "user", "assistant", "user"]
    assert request["headers"]["authorization"] == "Bearer k-test"
    assert (r.text, r.input_tokens, r.output_tokens, r.thinking_tokens) == ("Здравствуйте", 5, 7, 3)


def test_thinking_request_and_reply(server):
    server.reply((200, MSG_OK))
    r = claude_api(server).ask(ASK, "система")
    body = server.requests[0]["body"]
    assert server.requests[0]["path"] == "/v1/messages"
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1500}
    assert body["system"] == "система"
    assert (r.thinking, r.text, r.output_tokens) == ("Думаю", "Ответ", 65)


def test_thinking_params_for_new_models():
    assert thinking_params("claude-sonnet-5-5", 1500, "high")["thinking"]["type"] == "adaptive"
    assert thinking_params("anthropic/claude-sonnet-4.5", 1500, "high")["thinking"]["budget_tokens"] == 1500


@pytest.mark.parametrize("make", [chat, claude_api])
@pytest.mark.parametrize("status,kind", [(400, "request"), (401, "auth"), (402, "billing"), (403, "auth"),
                                         (404, "not_found"), (429, "rate_limit"), (500, "server"), (503, "server")])
def test_http_errors(server, make, status, kind):
    server.reply((status, {"error": {"message": "причина"}}))
    with pytest.raises(ProviderError) as e:
        make(server).ask(ASK, "s")
    assert e.value.kind == kind and "k-test" not in str(e.value)


@pytest.mark.parametrize("make,ok", [(chat, CHAT_OK), (claude_api, MSG_OK)])
def test_retry_after_429(server, make, ok):
    server.reply((429, {"error": {"message": "x"}}), (200, ok))
    assert make(server, retries=1).ask(ASK, "s").text
    assert len(server.requests) == 2


@pytest.mark.parametrize("make,ok", [(chat, CHAT_OK), (claude_api, MSG_OK)])
def test_timeout(server, make, ok):
    server.delay = 1
    server.reply((200, ok))
    with pytest.raises(ProviderError) as e:
        make(server, timeout=0.2).ask(ASK, "s")
    assert e.value.kind == "timeout"


@pytest.mark.parametrize("cls", ["chat", "claude"])
def test_no_connection(cls):
    url = "http://127.0.0.1:9"
    p = (OpenAIChatProvider("k", url, "m", 2, 0, 500) if cls == "chat"
         else AnthropicThinkingProvider("k", url, "claude-sonnet-4-5", 2, 0, 8000, 1500, "high"))
    with pytest.raises(ProviderError) as e:
        p.ask(ASK, "s")
    assert e.value.kind == "network"


@pytest.mark.parametrize("make", [chat, claude_api])
@pytest.mark.parametrize("data", [b"<html>not json", {"detail": "x"}, []])
def test_strange_200(server, make, data):
    server.reply((200, data))
    with pytest.raises(ProviderError) as e:
        make(server).ask(ASK, "s")
    assert e.value.kind in ("format", "empty")


def test_empty_and_refusal(server):
    server.reply((200, {**CHAT_OK, "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": ""}}]}))
    with pytest.raises(ProviderError, match="length"):
        chat(server).ask(ASK, "s")
    server.reply((200, {**MSG_OK, "stop_reason": "refusal", "content": []}))
    with pytest.raises(ProviderError) as e:
        claude_api(server).ask(ASK, "s")
    assert e.value.kind == "refusal"


def test_no_key_no_request(server):
    p = OpenAIChatProvider("", server.url, "m", 2, 0, 500)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        p.ask(ASK, "s")
    assert server.requests == []


# --- CLI ---
CLAUDE_OK = """
p = sys.stdin.read()
print(json.dumps({"type":"assistant","message":{"model":"claude-x","content":[{"type":"thinking","thinking":"мысль"}]}}))
print("мусор не JSON")
print(json.dumps({"type":"result","is_error":False,"result":p,"usage":{"input_tokens":2,"cache_read_input_tokens":8,"output_tokens":4,"output_tokens_details":{"thinking_tokens":3}}}))
"""


def test_claude_cli_reply(fake_cli):
    fake_cli("claude", CLAUDE_OK)
    r = ClaudeCliProvider("sonnet", 10).ask(ASK, "s")
    assert (r.text, r.thinking, r.input_tokens, r.thinking_tokens, r.model) == ("Привет", "мысль", 10, 3, "claude-x")


def test_claude_cli_gets_history(fake_cli):
    fake_cli("claude", CLAUDE_OK)
    r = ClaudeCliProvider("sonnet", 10).ask([{"role": "user", "content": "меня зовут Тест"}, {"role": "assistant", "content": "ок"}, *ASK], "s")
    assert "меня зовут Тест" in r.text and "НОВОЕ СООБЩЕНИЕ:\nПривет" in r.text


def test_cli_isolation(fake_cli, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "секрет")
    fake_cli("claude", """
sys.stdin.read()
print(json.dumps({"type":"result","is_error":False,"result":json.dumps([sys.argv, dict(os.environ), os.listdir(".")]),"usage":{}}))
""")
    argv, env, files = json.loads(ClaudeCliProvider("sonnet", 10).ask(ASK, "s").text)
    assert "ANTHROPIC_API_KEY" not in env and files == []
    assert argv[argv.index("--tools") + 1] == "" and "--strict-mcp-config" in argv


@pytest.mark.parametrize("text,status,kind", [("There's an issue with the selected model", 404, "not_found"),
                                              ("Not logged in · Please run /login", None, "auth"),
                                              ("You've hit your limit", 429, "rate_limit"), ("сбой", None, "cli")])
def test_claude_cli_errors(fake_cli, text, status, kind):
    fake_cli("claude", f"sys.stdin.read()\nprint(json.dumps({{'type':'result','is_error':True,'result':{text!r},'api_error_status':{status}}}))\nsys.exit(1)")
    with pytest.raises(ProviderError) as e:
        ClaudeCliProvider("x", 10).ask(ASK, "s")
    assert e.value.kind == kind


@pytest.mark.parametrize("cls,name", [(ClaudeCliProvider, "claude"), (CodexCliProvider, "codex")])
def test_cli_timeout_missing_and_crash(fake_cli, monkeypatch, cls, name):
    fake_cli(name, "time.sleep(20)")
    with pytest.raises(ProviderError) as e:
        cls("x", 0.5).ask(ASK, "s")
    assert e.value.kind == "timeout"
    fake_cli(name, "sys.stdin.read(); sys.stderr.write('упало'); sys.exit(3)")
    with pytest.raises(ProviderError, match="упало"):
        cls("x", 10).ask(ASK, "s")
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(ProviderError) as e:
        cls("x", 1).ask(ASK, "s")
    assert e.value.kind == "not_installed"


def test_codex_cli(fake_cli):
    fake_cli("codex", """
p = sys.stdin.read()
for e in ({"type":"item.completed","item":{"type":"error","message":"предупреждение"}},
          {"type":"item.completed","item":{"type":"reasoning","text":"кратко"}},
          {"type":"item.completed","item":{"type":"agent_message","text":p}},
          {"type":"turn.completed","usage":{"input_tokens":9,"output_tokens":5,"reasoning_output_tokens":2}}): print(json.dumps(e))
""")
    r = CodexCliProvider("m", 10, True).ask(ASK, "СИСТЕМА")
    assert "СИСТЕМА" in r.text and (r.thinking, r.thinking_tokens) == ("кратко", 2)
    command = CodexCliProvider("m", 10).command()
    assert command[command.index("--sandbox") + 1] == "read-only" and "shell_tool" in command


def test_codex_bad_model(fake_cli):
    fake_cli("codex", "sys.stdin.read()\nprint(json.dumps({'type':'turn.failed','error':{'message':\"The 'x' model is not supported\"}}))\nsys.exit(1)")
    with pytest.raises(ProviderError) as e:
        CodexCliProvider("x", 10).ask(ASK, "s")
    assert e.value.kind == "not_found"


# --- История, настройки, консоль ---
def test_history_persists_and_limits(tmp_path):
    h = History(tmp_path / "h.json", limit=3)
    for i in range(3):
        h.add(f"в{i}", f"о{i}", "m")
    again = History(tmp_path / "h.json", limit=3).load()
    assert len(again.messages) == 6
    context = again.context("новый")
    assert context[0]["role"] == "user" and [m["content"] for m in context] == ["в2", "о2", "новый"]
    assert all(set(m) == {"role", "content"} for m in context)


@pytest.mark.parametrize("bad", ["{не json", '{"a":1}', '[{"role":"system","content":"x"}]'])
def test_broken_history_is_kept_aside(tmp_path, bad):
    path = tmp_path / "h.json"
    path.write_text(bad, encoding="utf-8")
    h = History(path).load()
    assert h.messages == [] and h.warning and list(tmp_path.glob("h.json.broken-*"))


@pytest.mark.parametrize("line", ["REQUEST_TIMEOUT=abc", "DEFAULT_MODE=3", "NORMAL_PROVIDER=foo", "THINKING_BUDGET=9000"])
def test_bad_env(tmp_path, line):
    (tmp_path / ".env").write_text(line, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(tmp_path / ".env")


def test_env_example_loads_and_key_hidden(tmp_path):
    from config import BASE_DIR
    s = load_settings(BASE_DIR / ".env.example")
    assert s.default_mode == 2 and s.thinking_model == "claude-sonnet-4-5" and not s.openai_key
    assert "тайна" not in repr(Settings(openai_key="тайна"))


def test_auto_choice():
    assert providers.build(1, Settings()).kind == "codex"
    assert providers.build(2, Settings()).kind == "claude"
    assert providers.build(1, Settings(openai_key="k")).kind == "api"
    assert providers.build(2, Settings(anthropic_key="k")).kind == "api"
    assert providers.build(2, Settings(anthropic_key="k"), provider="codex", model="m").model == "m"


class Fake:
    label, kind = "подставной", "fake"

    def __init__(self, error=None):
        self.error, self.seen = error, []

    def ask(self, messages, system):
        self.seen.append(messages)
        if self.error:
            raise self.error
        return Reply("ответ", "m", "мысли", 1, 2, 1)


@pytest.fixture
def agent(tmp_path):
    lines = []
    a = Agent(Settings(history_file=tmp_path / "h.json"), out=lines.append)
    a.provider, a.lines = Fake(), lines
    return a


@pytest.mark.parametrize("word", ["exit", "EXIT", "quit", "q", "выход", "Пока!", "/exit", " стоп "])
def test_exit_words(agent, word):
    assert agent.handle(word) is False and agent.provider.seen == []


def test_dialog_keeps_context_between_modes(agent):
    agent.handle("первый")
    agent.handle("/mode 1")
    agent.provider = Fake()
    agent.handle("второй")
    assert [m["content"] for m in agent.provider.seen[0]] == ["первый", "ответ", "второй"]


def test_thinking_shown_only_in_mode_2(agent):
    agent.handle("вопрос")
    assert any("мысли" in x for x in agent.lines) and any("размышления 1" in x for x in agent.lines)
    agent.mode = 1
    agent.lines.clear()
    agent.handle("вопрос")
    assert not any("мысли" in x for x in agent.lines)


def test_error_not_saved(agent):
    agent.provider = Fake(ProviderError("timeout", "Сервер не ответил"))
    assert agent.handle("вопрос") is True
    assert agent.history.messages == [] and "Сервер не ответил" in agent.lines[-1]


def test_retired_model_falls_back(agent, monkeypatch):
    agent.provider = Fake(ProviderError("not_found", "модель снята"))
    agent.provider.kind, agent.provider.model = "claude", "claude-sonnet-4-5"
    built = []

    def fake_build(mode, s, provider=None, model=None):
        built.append(model)
        good = Fake()
        good.model = model
        return good
    monkeypatch.setattr(providers, "build", fake_build)
    agent.handle("вопрос")
    assert built == ["claude-sonnet-5-5"] and len(agent.history.messages) == 2


def test_no_fallback_for_manual_model(agent):
    agent.overrides[2]["model"] = "опечатка"
    agent.provider = Fake(ProviderError("not_found", "нет такой"))
    agent.provider.kind, agent.provider.model = "claude", "опечатка"
    agent.handle("вопрос")
    assert agent.history.messages == []


def test_proxyapi_unsupported_model_is_not_found(server):
    server.reply((400, {"detail": "Model not supported"}))
    with pytest.raises(ProviderError) as e:
        claude_api(server).ask(ASK, "s")
    assert e.value.kind == "not_found"


def test_commands(agent):
    for bad in ("/mode 5", "/mode", "/provider xyz", "/model", "/model --dangerous", "/model a b", "/чтото", "/help", "/status", "/history", ""):
        assert agent.handle(bad) is True
    assert agent.provider.seen == []
    agent.handle("/provider codex")
    agent.handle("/model gpt-6-sol")
    assert (agent.provider.kind, agent.provider.model) == ("codex", "gpt-6-sol")
    agent.handle("/mode 1")
    agent.handle("/mode 2")
    assert agent.provider.model == "gpt-6-sol"
    agent.handle("/clear")
    assert agent.history.messages == []


def test_choose_mode():
    answers = iter(["7", "1"])
    assert choose_mode(2, lambda _: next(answers)) == 1
    assert choose_mode(2, lambda _: "") == 2
    assert choose_mode(2, lambda _: "exit") is None
