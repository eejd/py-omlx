# SPDX-License-Identifier: Apache-2.0
"""Forced tool calls for OpenAI ``tool_choice`` (#2877).

``"required"`` and a named function make the reply a call. The reply is
started with the opening of a call in the model's own format, as its chat
template renders an assistant turn with calls, and the model writes the rest.
That needs no grammar, so it works without xgrammar and on every engine that
renders oMLX's partial assistant turns. Where the model chooses the function,
a grammar limits the name to the offered ones when xgrammar is installed.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import Any

from ..exceptions import InvalidRequestError

logger = logging.getLogger(__name__)

# The opening of a call per tool parser, as the chat templates render it.
# Named: through the name, cut where the template's next token starts.
# Required: cut before the name, so the name's own tokens stay the model's
# (Qwen tokenizes "<function=get_weather" as "<function", "=get", "_weather").
# No opening ends in whitespace: templates trim the content of the partial
# assistant turn that carries it. Gemma 4 is left out: its partial turn lacks
# the empty thought channel of its generation prompt, and with several tools,
# or with thinking on, the model does not continue the call reliably.
_OPENINGS = {
    "qwen3_coder": ("<tool_call>\n<function={name}>", "<tool_call>\n<function"),
    "json_tools": (
        '<tool_call>\n{{"name": "{name}", "arguments":',
        '<tool_call>\n{"name": "',
    ),
}
# A call after its opening, as grammar elements: the text around the function's
# name, then the arguments and the call's end. Whatever a value holds is data,
# tool-call markers included.
_CALLS = {
    "qwen3_coder": (
        "={name}>",
        [
            {"type": "const_string", "value": "\n"},
            {
                "type": "star",
                "content": {
                    "type": "sequence",
                    "elements": [
                        {"type": "const_string", "value": "<parameter="},
                        {"type": "any_text", "excludes": [">"]},
                        {"type": "const_string", "value": ">\n"},
                        {"type": "any_text", "excludes": ["\n</parameter>"]},
                        {"type": "const_string", "value": "\n</parameter>\n"},
                    ],
                },
            },
            {"type": "const_string", "value": "</function>\n</tool_call>"},
        ],
    ),
    "json_tools": (
        '{name}", "arguments":',
        [
            {"type": "regex", "pattern": " ?"},
            {
                "type": "json_schema",
                "json_schema": {"type": "object"},
                "max_whitespace_cnt": 32,
            },
            {"type": "const_string", "value": "}\n</tool_call>"},
        ],
    ),
}


@dataclass(frozen=True)
class ForcedToolCall:
    """A reply that must be a call.

    ``opening`` is the text the reply starts with: through the function's
    name when one is named or only one tool is offered. ``close`` is the
    marker that ends a call in this format. ``single``: a named function is
    called once, so the reply ends with its call; ``"required"`` lets the
    model make more calls after the first.

    ``thinks``: the prompt opens the reasoning block, so the model reasons
    before the call.

    ``kind`` is the call format. ``names``: the offered functions, one of which
    every call the model starts must name; empty when ``single``.
    """

    opening: str
    close: str
    single: bool
    kind: str
    thinks: bool = False
    names: tuple[str, ...] = ()


def _tool_names(tools: list[dict] | None) -> list[str]:
    names = []
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    return names


def _parser_format(tokenizer: Any) -> str | None:
    parser = getattr(tokenizer, "tool_parser", None)
    module = getattr(parser, "__module__", None) or ""
    kind = module.rsplit(".", 1)[-1]
    return kind if kind in _OPENINGS else None


def resolve_forced_tool_call(
    tool_choice: Any, tools: list[dict] | None, tokenizer: Any
) -> ForcedToolCall | None:
    """Return the call a ``"required"`` or named ``tool_choice`` forces.

    None for ``"auto"``, ``"none"`` and anything else, which keep today's
    behaviour. Raises InvalidRequestError when the choice cannot be met: by
    ``tools``, or by this model's tool-call format, which must fail loudly
    rather than answer in prose as ``"auto"`` would.
    """
    if tool_choice == "required":
        name = None
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function = tool_choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str) or not name:
            raise InvalidRequestError(
                "tool_choice: a named choice needs function.name",
                field="tool_choice",
            )
    else:
        return None
    names = _tool_names(tools)
    if not names:
        raise InvalidRequestError(
            "tool_choice: a required or named choice needs tools", field="tools"
        )
    if name is not None and name not in names:
        raise InvalidRequestError(
            f"tool_choice: function {name!r} is not in tools", field="tool_choice"
        )
    kind = _parser_format(tokenizer)
    if kind is None:
        parser = getattr(tokenizer, "tool_parser", None)
        module = getattr(parser, "__module__", None) or "unknown"
        # Failing loudly beats the silent downgrade to "auto" this issue
        # reports: the client asked for a call and would get prose.
        raise InvalidRequestError(
            "tool_choice: this model's tool-call format cannot be forced "
            f"({module.rsplit('.', 1)[-1]}); use tool_choice 'auto' or 'none'",
            field="tool_choice",
        )
    single = name is not None
    if name is None and len(names) == 1:
        name = names[0]
    named, required = _OPENINGS[kind]
    opening = named.format(name=name) if name is not None else required
    close = getattr(tokenizer, "tool_call_end", None) or "</tool_call>"
    return ForcedToolCall(
        opening=opening,
        close=close,
        single=single,
        kind=kind,
        names=() if single else tuple(names),
    )


def _compile_tool_names(engine: Any, forced: ForcedToolCall) -> Any:
    """A grammar for the reply after ``forced.opening``: calls that each name one
    of ``forced.names``, and nothing else. None without a grammar backend."""
    compiler = getattr(engine, "grammar_compiler", None)
    if compiler is None:
        logger.warning(
            "tool_choice 'required': no grammar backend, so the model may name a "
            "function that is not in tools"
        )
        return None
    opening = _OPENINGS[forced.kind][1]
    name_format, arguments = _CALLS[forced.kind]
    name = {
        "type": "or",
        "elements": [
            {"type": "const_string", "value": name_format.format(name=n)}
            for n in forced.names
        ],
    }
    space = {"type": "regex", "pattern": r"[ \t\r\n]{0,32}"}
    another = [space, {"type": "const_string", "value": opening}, name, *arguments]
    elements = [
        # The only offered function is already named in the opening.
        *([name] if forced.opening == opening else []),
        *arguments,
        {"type": "star", "content": {"type": "sequence", "elements": another}},
        space,
    ]
    return compiler.compile_structural_tag(
        {
            "type": "structural_tag",
            "format": {"type": "sequence", "elements": elements},
        }
    )


def forced_call_messages(
    messages: list[dict], forced: ForcedToolCall, reasoning: str | None = None
) -> list[dict]:
    """``messages`` plus the partial assistant turn that starts the reply.

    ``reasoning`` goes in the turn's ``reasoning_content``, which the chat
    templates of models that reason in the prompt's thinking block read (and
    Qwen3.8's is the only place it reads it from).
    """
    turn = {"role": "assistant", "content": forced.opening}
    if reasoning is not None:
        turn["reasoning_content"] = reasoning
    return [*messages, turn]


def _token_count(tokenizer: Any, text: str) -> int:
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(text))


async def forced_tool_call_outputs(
    engine: Any,
    messages: list[dict],
    forced: ForcedToolCall,
    **kwargs: Any,
) -> AsyncIterator[Any]:
    """Stream a reply that is the forced call, as ``engine.stream_chat`` does.

    When the prompt opens the reasoning block (``forced.thinks``), the model
    reasons first: generation stops at the end of its reasoning, and a second
    request continues the same prompt with the reasoning, its close and the
    call's opening (the prefix cache holds the shared prompt). Otherwise
    ``messages`` already end with the partial turn holding the opening.

    The texts are those the model would have written, so the thinking and
    tool-call parsers downstream see the whole call. Usage counts the
    client's prompt as prompt tokens and the reasoning, the opening and the
    call as completion tokens; without reasoning the opening is part of the
    prompt.
    """
    tokenizer = engine.tokenizer
    stop = list(kwargs.get("stop") or [])
    if forced.single:
        # A named function is called once: the reply ends after its call.
        stop.append(forced.close)
    head = forced.opening  # text before the engine's own output
    base = None  # phase 1's last output when the model reasoned first
    if forced.thinks:
        think_end = getattr(tokenizer, "think_end", None) or "</think>"
        phase1 = {**kwargs, "stop": [think_end], "stop_skips_reasoning": False}
        last = None
        async with aclosing(engine.stream_chat(messages=messages, **phase1)) as outputs:
            async for output in outputs:
                if last is not None:
                    yield replace(last, finished=False, finish_reason=None)
                last = output
        if last is None:
            return
        if last.finish_reason != "stop":
            yield last  # out of tokens (or failed) while reasoning: no call
            return
        reasoning = last.text
        head = f"{think_end}\n\n{forced.opening}"
        base = replace(
            last,
            text=reasoning,
            completion_tokens=last.completion_tokens + _token_count(tokenizer, head),
        )
        remaining = kwargs.get("max_tokens", 256) - base.completion_tokens
        if remaining < 1:
            yield replace(last, finish_reason="length")  # no room for a call
            return
        yield replace(last, finished=False, finish_reason=None)
        messages = forced_call_messages(messages, forced, reasoning.strip())
        kwargs = {**kwargs, "is_partial": True}
        kwargs.pop("_prepared_prompt", None)
        kwargs.pop("thinking_budget", None)
        kwargs["max_tokens"] = remaining
        if kwargs.get("_request_id"):
            kwargs["_request_id"] = f"{kwargs['_request_id']}-call"
    kwargs["stop"] = stop
    if forced.names:
        grammar = await asyncio.to_thread(_compile_tool_names, engine, forced)
        if grammar is not None:
            kwargs["compiled_grammar"] = grammar
    prefix = (base.text if base is not None else "") + head
    pending = head
    async with aclosing(engine.stream_chat(messages=messages, **kwargs)) as outputs:
        async for output in outputs:
            text = prefix + output.text
            new_text = pending + (output.new_text or "")
            pending = ""
            if (
                output.finished
                and forced.single
                and output.finish_reason == "stop"
                and not text.rstrip().endswith(forced.close)
            ):
                # The stop string that ended the call is not in the text.
                text += forced.close
                new_text += forced.close
            if base is not None:
                output = replace(
                    output,
                    prompt_tokens=base.prompt_tokens,
                    completion_tokens=base.completion_tokens + output.completion_tokens,
                    cached_tokens=base.cached_tokens,
                    first_token_at=base.first_token_at,
                )
            yield replace(output, text=text, new_text=new_text)


async def forced_tool_call_output(
    engine: Any, messages: list[dict], forced: ForcedToolCall, **kwargs: Any
) -> Any:
    """The whole forced reply as one output, as ``engine.chat`` returns it.

    A streamed output carries only its new tokens' logprobs, and engines may
    set only ``generated_at`` on it.
    """
    logprobs: list = []
    first_token_at = None
    async with aclosing(
        forced_tool_call_outputs(engine, messages, forced, **kwargs)
    ) as outputs:
        async for output in outputs:
            logprobs.extend(output.logprobs or [])
            if first_token_at is None:
                first_token_at = output.first_token_at or output.generated_at
    return replace(output, logprobs=logprobs or None, first_token_at=first_token_at)
