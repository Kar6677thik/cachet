from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from cachet.adapters.tokenizers import CharTokenizer, HfChatTokenizer
from cachet.domain.errors import TokenizationError

CHAT = "/v1/chat/completions"
TEMPLATE = (
    "{% for m in messages %}<{{ m.role }}> {{ m.content }} {% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
    "{% if messages | length > 3 %}{{ raise_exception('too long') }}{% endif %}"
)
VOCAB = {
    w: i for i, w in enumerate(["[UNK]", "<", ">", "system", "user", "assistant", "hi", "you"])
}
QWEN_DIR = Path(__file__).resolve().parents[3] / "models" / "qwen2.5-0.5b-instruct"


def tiny() -> HfChatTokenizer:
    tok = Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))  # noqa: S106 - not a secret
    tok.pre_tokenizer = Whitespace()
    return HfChatTokenizer(tok, TEMPLATE, {})


def test_hf_tokenizer_renders_the_template_then_tokenizes() -> None:
    payload = {"messages": [{"role": "user", "content": "hi you"}]}
    assert tiny().render(CHAT, payload) == "<user> hi you <assistant>"
    assert list(tiny().prompt_tokens(CHAT, payload)) == [1, 4, 2, 6, 7, 1, 5, 2]


def test_hf_tokenizer_completion_uses_the_raw_prompt() -> None:
    assert list(tiny().prompt_tokens("/v1/completions", {"prompt": "hi"})) == [6]


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": "nope"},
        {"messages": [{"role": "user", "content": "x"}] * 4},  # template raises
        {"prompt": None},
    ],
)
def test_bad_payloads_raise_tokenization_error(payload: dict[str, object]) -> None:
    path = "/v1/completions" if "prompt" in payload else CHAT
    with pytest.raises(TokenizationError):
        tiny().prompt_tokens(path, payload)


def test_from_dir_requires_a_chat_template(tmp_path: Path) -> None:
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(TokenizationError, match="chat_template"):
        HfChatTokenizer.from_dir(tmp_path)


def test_char_tokenizer_groups_characters_deterministically() -> None:
    tok = CharTokenizer(chars_per_token=4)
    a = tok.prompt_tokens(CHAT, {"messages": [{"role": "user", "content": "abcdefgh"}]})
    b = tok.prompt_tokens(CHAT, {"messages": [{"role": "user", "content": "abcdefgh"}]})
    assert a == b
    assert len(tok.prompt_tokens("/v1/completions", {"prompt": "abcdefgh"})) == 2


@pytest.mark.skipif(not QWEN_DIR.exists(), reason="model files not downloaded")
def test_real_qwen_template_renders_chatml() -> None:
    tok = HfChatTokenizer.from_dir(QWEN_DIR)
    text = tok.render(CHAT, {"messages": [{"role": "user", "content": "hi"}]})
    assert text.startswith("<|im_start|>system")  # Qwen adds its default system turn
    assert text.endswith("<|im_start|>assistant\n")
