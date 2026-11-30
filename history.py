"""История диалога: хранится в JSON, подгружается при запуске."""
import json
import os
import time
from pathlib import Path


class History:
    def __init__(self, path, limit=20):
        self.path = Path(path)
        self.limit = limit
        self.messages = []
        self.warning = ""

    def load(self):
        if not self.path.exists():
            return self
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not all(self._valid(m) for m in data):
                raise ValueError("неверная структура")
            self.messages = data
        except (ValueError, OSError) as error:
            backup = self.path.with_name(f"{self.path.name}.broken-{int(time.time())}")
            try:
                os.replace(self.path, backup)
                self.warning = f"Файл истории повреждён ({error}), отложен в {backup.name}."
            except OSError:
                self.warning = f"Файл истории не читается ({error})."
        return self

    @staticmethod
    def _valid(message):
        return (isinstance(message, dict)
                and message.get("role") in ("user", "assistant")
                and isinstance(message.get("content"), str))

    def context(self, question):
        """Последние сообщения плюс новый вопрос. Начинается всегда с роли user."""
        recent = [{"role": m["role"], "content": m["content"]} for m in self.messages[-self.limit:]]
        while recent and recent[0]["role"] != "user":
            recent.pop(0)
        return recent + [{"role": "user", "content": question}]

    def add(self, question, answer, model):
        """Пара пишется целиком и только после успешного ответа."""
        self.messages.append({"role": "user", "content": question})
        self.messages.append({"role": "assistant", "content": answer, "model": model})
        self._save()

    def clear(self):
        self.messages = []
        self._save()

    def _save(self):
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.messages, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
