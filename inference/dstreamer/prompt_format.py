#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""THE canonical prompt format. Import it; never re-implement it.

A single definition, because a mismatch here is silent and expensive. The adapter is
trained on prompts in one exact format; format them even slightly differently at inference
and acceptance collapses without anything erroring.

EXAMPLE: calling tokenizer.apply_chat_template directly defaults to enable_thinking=True
on Qwen3 and injects a <think> block that training never saw. Acceptance and accuracy both
collapse, which looks like a broken adapter, not a formatting bug. Routing every caller
through format_prompt() prevents that.
"""

from __future__ import annotations

PLAIN_TEMPLATE = "Question: {question}\nAnswer:"


def resolve_style(tokenizer, style: str = "auto") -> str:
    """'chat' or 'plain'. auto -> chat iff the tokenizer has a chat template."""
    if style != "auto":
        assert style in ("chat", "plain"), f"unknown prompt style {style!r}"
        if style == "chat":
            assert getattr(tokenizer, "chat_template", None), (
                "style='chat' but this tokenizer has no chat_template -- a BASE model "
                "needs --prompt-style plain")
        return style
    return "chat" if getattr(tokenizer, "chat_template", None) else "plain"


def format_prompt(tokenizer, question: str, style: str = "auto",
                  enable_thinking: bool = False) -> str:
    """The prompt string fed to the model, for both generation and training context."""
    st = resolve_style(tokenizer, style)
    if st == "plain":
        return PLAIN_TEMPLATE.format(question=question)
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        # older chat templates reject enable_thinking; the template then decides
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False,
            add_generation_prompt=True)


def encode_prompt(tokenizer, question: str, style: str = "auto",
                  enable_thinking: bool = False, max_len: int | None = None):
    ids = tokenizer.encode(format_prompt(tokenizer, question, style, enable_thinking),
                           add_special_tokens=False)
    return ids[:max_len] if max_len else ids


def describe(tokenizer, style: str = "auto") -> str:
    """One line for a script banner, so the resolved style is always visible in logs."""
    st = resolve_style(tokenizer, style)
    ex = format_prompt(tokenizer, "WHAT IS 2+2?", style)
    return f"prompt_style={st}  example={ex!r}"


# ── stop markers ─────────────────────────────────────────────────────────────
#
# A base model on "Question: ...\nAnswer:" answers, then invents the NEXT question and
# answers that too, forever -- it never emits EOS (e.g. Qwen3-4B-Base): after the real
# answer, the rest is fabricated Q/A pairs.
#
# Data generation truncates completions at these markers. The decode loop does not know
# about them, so it walks straight into the region that was removed and drafts tokens the
# adapter never trained on, and acceptance drops. Hence StopChecker: stop decoding
# where the data stops, instead of hand-tuning --max-new-tokens to fit.

DEFAULT_STOPS = ["\n[Question]", "\nQuestion:", "\nQ:", "\nA:", "\n\n"]


def truncate_at_stop(tok, ids, stops):
    """(kept_ids, kept_text, char_offset) cut at the earliest marker; offset None if none.

    Cuts on TEXT because a marker can straddle a token boundary and tokenizes
    differently by context, then maps back to a token count by binary search on decode
    length (monotone in n). ONE implementation, shared by the generator and the decode
    loops -- two copies would be free to drift, and drift shows up as "loss converges,
    acceptance is zero".
    """
    txt = tok.decode(ids, skip_special_tokens=False)
    hits = [h for h in (txt.find(s) for s in stops) if h != -1]
    if not hits:
        return ids, txt, None
    cut = min(hits)
    keep = txt[:cut]
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid], skip_special_tokens=False)) < len(keep):
            lo = mid + 1
        else:
            hi = mid
    return ids[:lo], keep, cut


class StopChecker:
    """Per-row stop-marker detection for a batched decode loop.

    COST, stated plainly: hit() decodes each row's newly emitted tokens every window.
    That is one tokenizer call per row per window, charged to the emit phase. Leave it
    OFF for latency runs. It exists so ACCEPTANCE can be measured over exactly the region the adapter was trained on, rather than by hand-fitting
    --max-new-tokens to the shortest completion in the batch.

    Only a bounded tail of each row's text is kept, so a marker split across two windows
    is still caught without the buffer growing with generation length.
    """

    def __init__(self, tokenizer, stops, batch_size: int):
        self.tok = tokenizer
        self.stops = list(stops or [])
        self.keep = max((len(s) for s in self.stops), default=0) + 8
        self.tail = [""] * batch_size

    @property
    def active(self) -> bool:
        return bool(self.stops)

    def hit(self, b: int, new_ids) -> bool:
        """Feed row b's newly emitted tokens; True once a marker has appeared."""
        if not self.stops or not len(new_ids):
            return False
        self.tail[b] = (self.tail[b]
                        + self.tok.decode(list(new_ids), skip_special_tokens=False))[-self.keep:]
        return any(s in self.tail[b] for s in self.stops)

    def trim(self, ids):
        """Cut a finished row's completion at its first marker (called once per row)."""
        if not self.stops:
            return list(ids)
        kept, _, _ = truncate_at_stop(self.tok, list(ids), self.stops)
        return kept
