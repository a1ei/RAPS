"""Model-native prompt and continuation tokenization."""

import os
import re
from pathlib import Path

from .records import read


def checkpoint():
    return os.environ["RAPS_CHECKPOINT"]


class ThinkingTokenizer:
    def __init__(self, base, model):
        self.base = base
        self.model = model
        self.native_prompts = {}

    def __getattr__(self, n):
        return getattr(self.base, n)

    def __len__(self):
        return len(self.base)

    def __call__(self, text, **kwargs):
        if self.model != "ministral3_14b":
            return self.base(text, **kwargs)
        if kwargs.get("add_special_tokens", False):
            raise ValueError("Native template already supplies BOS")
        values = [text] if isinstance(text, str) else text
        ids = [self.native_prompts[x] for x in values]
        return {"input_ids": ids[0] if isinstance(text, str) else ids}

    def encode(self, text, **kwargs):
        if self.model == "ministral3_14b" and text in self.native_prompts:
            if kwargs.get("add_special_tokens", False):
                raise ValueError("Native template already supplies BOS")
            return list(self.native_prompts[text])
        return self.base.encode(text, **kwargs)

    def apply_chat_template(self, messages, **kwargs):
        if self.model == "ministral3_14b":
            if any(m["role"] == "system" for m in messages):
                raise ValueError("Unexpected extra system prompt")
            text = Path(os.environ["RAPS_SYSTEM_PROMPT"]).read_text()
            a = text.index("[THINK]")
            b = text.index("[/THINK]")
            msg = dict(
                role="system",
                content=[
                    dict(type="text", text=text[:a]),
                    dict(type="thinking", thinking=text[a + 7 : b], closed=True),
                    dict(type="text", text=text[b + 8 :]),
                ],
            )
            opts = {**kwargs, "tokenize": True}
            opts.pop("enable_thinking", None)
            ids = self.base.apply_chat_template([msg, *messages], **opts)
            raw = self.base.decode(ids, skip_special_tokens=False)
            if (
                ids[0] != 1
                or ids[-1] != 4
                or ids.count(34) != 1
                or ids.count(35) != 1
                or "# HOW YOU SHOULD THINK AND ANSWER" not in raw
            ):
                raise RuntimeError("Official Ministral thinking template failed")
            self.native_prompts[raw] = list(ids)
            return ids if kwargs.get("tokenize", True) else raw
        kwargs["enable_thinking"] = True
        kwargs["return_dict"] = False
        result = self.base.apply_chat_template(messages, **kwargs)
        raw = (
            result
            if isinstance(result, str)
            else self.base.decode(result, skip_special_tokens=False)
        )
        if not raw.rstrip().endswith("<think>"):
            raise RuntimeError("Thinking prefix missing: " + repr(raw[-150:]))
        return result


def tokenizer(model):
    from vllm.tokenizers import get_tokenizer

    return ThinkingTokenizer(
        get_tokenizer(
            checkpoint(),
            tokenizer_mode="mistral" if model == "ministral3_14b" else "auto",
            trust_remote_code=True,
        ),
        model,
    )


class NativeTokenizer:
    def __init__(self, model, questions):
        self.model = model
        self.base = tokenizer(model)
        self.by_user = {q["problem"]: q for q in questions}
        self.prefixes = {self.display(q["prompt"]): q["prompt_ids"] for q in questions}

    @property
    def eos_token(self):
        return self.decode([self.eos_token_id], skip_special_tokens=False)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def display(self, text):
        return (
            text.replace("[THINK]", "<think>").replace("[/THINK]", "</think>")
            if self.model == "ministral3_14b"
            else text
        )

    def decode(self, ids, **kwargs):
        return self.display(self.base.decode(ids, **kwargs))

    def encode(self, text, **kwargs):
        if kwargs.get("add_special_tokens", False):
            raise ValueError("Already formatted prompt must not add BOS")
        for prompt, ids in self.prefixes.items():
            if text.startswith(prompt):
                return list(ids) + self.continuation(text[len(prompt) :])
        return self.continuation(text)

    def continuation(self, text):
        if self.model != "ministral3_14b":
            return self.base.encode(text, add_special_tokens=False)
        # Native Mistral encode() intentionally does NOT parse printed special tokens.
        # Preserve the model's actual THINK/END_THINK IDs, not textual lookalikes.
        ids = []
        for part in re.split(r"(<think>|</think>|\[THINK\]|\[/THINK\])", text):
            if part in ("<think>", "[THINK]"):
                ids.append(34)
            elif part in ("</think>", "[/THINK]"):
                ids.append(35)
            elif part:
                ids.extend(self.base.encode(part, add_special_tokens=False))
        return ids

    def apply_chat_template(self, messages, **kwargs):
        assert len(messages) == 1 and messages[0]["role"] == "user", (
            "Unexpected system prompt change"
        )
        user = messages[0]["content"]
        if user in self.by_user:
            ids = self.by_user[user]["prompt_ids"]
        else:
            ids = self.base.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            self.prefixes[self.decode(ids, skip_special_tokens=False)] = list(ids)
        return (
            list(ids)
            if kwargs.get("tokenize", True)
            else self.decode(ids, skip_special_tokens=False)
        )


def terminal_literals(model, tok):
    ids = read(Path(checkpoint()) / "generation_config.json")["eos_token_id"]
    ids = ids if isinstance(ids, list) else [ids]
    return [tok.decode([i], skip_special_tokens=False) for i in ids]


def clean(text, terminals):
    text = text.rstrip()
    while True:
        end = next((s for s in terminals if s and text.endswith(s)), None)
        if end is None:
            return text
        text = text[: -len(end)].rstrip()
