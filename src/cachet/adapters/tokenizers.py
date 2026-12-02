"""``Tokenizer`` adapters.

``HfChatTokenizer`` renders the model's own chat template and tokenizes with the model's own
tokenizer, so block boundaries line up with what llama-server actually caches.
``CharTokenizer`` is the documented fallback when no tokenizer files are configured: it
groups characters into pseudo-tokens, which keeps prefix *equality* exact but makes block
boundaries (and so match lengths) approximate.
"""

import json
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer as HfTokenizer

from cachet.domain.errors import TokenizationError

CHAT_PATH_SUFFIX = "/chat/completions"


def _messages(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages = payload.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        msg = "`messages` must be a list of objects"
        raise TokenizationError(msg)
    return messages


def _prompt(payload: Mapping[str, Any]) -> str:
    prompt = payload.get("prompt")
    if not isinstance(prompt, str):
        msg = "`prompt` must be a string"
        raise TokenizationError(msg)
    return prompt


def _raise(message: str) -> None:
    raise TokenizationError(message)


class HfChatTokenizer:
    """Hugging Face ``tokenizers`` plus the model's Jinja chat template, sandboxed."""

    def __init__(
        self, tokenizer: HfTokenizer, chat_template: str, special: Mapping[str, str]
    ) -> None:
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = _raise
        self._template = env.from_string(chat_template)
        self._tokenizer = tokenizer
        self._special = dict(special)

    @classmethod
    def from_dir(cls, model_dir: Path) -> "HfChatTokenizer":
        """Load ``tokenizer.json`` and the template from ``tokenizer_config.json``."""
        config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        template = config.get("chat_template")
        if not isinstance(template, str):
            msg = f"{model_dir}: tokenizer_config.json has no chat_template"
            raise TokenizationError(msg)
        special = {
            k: v
            for k, v in config.items()
            if k in {"bos_token", "eos_token"} and isinstance(v, str)
        }
        return cls(HfTokenizer.from_file(str(model_dir / "tokenizer.json")), template, special)

    def render(self, path: str, payload: Mapping[str, Any]) -> str:
        """The exact text the model sees."""
        if not path.endswith(CHAT_PATH_SUFFIX):
            return _prompt(payload)
        try:
            return self._template.render(
                messages=_messages(payload), add_generation_prompt=True, tools=None, **self._special
            )
        except TemplateError as exc:
            msg = f"chat template failed: {exc}"
            raise TokenizationError(msg) from exc

    def prompt_tokens(self, path: str, payload: Mapping[str, Any]) -> Sequence[int]:
        """Token ids of the rendered prompt."""
        ids: list[int] = self._tokenizer.encode(
            self.render(path, payload), add_special_tokens=False
        ).ids
        return ids


class CharTokenizer:
    """Fallback: ``chars_per_token`` characters per pseudo-token (CRC32 of the group)."""

    def __init__(self, chars_per_token: int = 4) -> None:
        self._n = chars_per_token

    def prompt_tokens(self, path: str, payload: Mapping[str, Any]) -> Sequence[int]:
        """Pseudo-tokens of a simple role-tagged rendering of the prompt."""
        if path.endswith(CHAT_PATH_SUFFIX):
            text = "".join(
                f"<|{m.get('role', '')}|>{m.get('content', '')}" for m in _messages(payload)
            )
        else:
            text = _prompt(payload)
        data = text.encode("utf-8")
        return [zlib.crc32(data[i : i + self._n]) for i in range(0, len(data), self._n)]
