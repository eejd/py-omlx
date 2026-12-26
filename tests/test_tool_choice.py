# SPDX-License-Identifier: Apache-2.0
"""Tests for forced tool calls (OpenAI ``tool_choice``, #2877)."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from mlx_lm.tool_parsers import gemma4, json_tools, qwen3_coder

from omlx.api.tool_choice import (
    ForcedToolCall,
    forced_call_messages,
    forced_tool_call_output,
    forced_tool_call_outputs,
    resolve_forced_tool_call,
)
from omlx.engine.base import GenerationOutput
from omlx.exceptions import InvalidRequestError


def _tool(name):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }


TOOLS = [_tool("get_weather"), _tool("get_time")]
NAMED = {"type": "function", "function": {"name": "get_time"}}


def _tokenizer(parser=qwen3_coder, start="<tool_call>", end="</tool_call>"):
    return SimpleNamespace(
        tool_parser=parser.parse_tool_call,
        tool_call_start=start,
        tool_call_end=end,
        think_end="</think>",
        encode=lambda text, add_special_tokens=False: list(text),
    )


class TestResolveForcedToolCall:
    @pytest.mark.parametrize("choice", [None, "auto", "none", "any", {"type": "x"}])
    def test_other_choices_keep_todays_behaviour(self, choice):
        assert resolve_forced_tool_call(choice, TOOLS, _tokenizer()) is None

    def test_named_function_opens_its_call_and_is_called_once(self):
        forced = resolve_forced_tool_call(NAMED, TOOLS, _tokenizer())
        assert forced == ForcedToolCall(
            opening="<tool_call>\n<function=get_time>",
            close="</tool_call>",
            single=True,
            kind="qwen3_coder",
        )

    def test_required_leaves_the_name_to_the_model(self):
        forced = resolve_forced_tool_call("required", TOOLS, _tokenizer())
        # Cut before "=": Qwen tokenizes "=get" as one token.
        assert forced.opening == "<tool_call>\n<function"
        assert forced.single is False

    def test_required_with_one_tool_names_it(self):
        forced = resolve_forced_tool_call("required", TOOLS[:1], _tokenizer())
        assert forced.opening == "<tool_call>\n<function=get_weather>"
        assert forced.single is False

    def test_hermes_json_openings(self):
        tokenizer = _tokenizer(json_tools)
        forced = resolve_forced_tool_call(NAMED, TOOLS, tokenizer)
        assert forced.opening == '<tool_call>\n{"name": "get_time", "arguments":'
        assert forced.close == "</tool_call>"
        assert resolve_forced_tool_call("required", TOOLS, tokenizer).opening == (
            '<tool_call>\n{"name": "'
        )

    def test_gemma4_is_rejected(self):
        # Measured on Gemma 4 26B-A4B: with several tools or thinking on, the
        # model does not continue a prefilled call reliably, so a forced choice
        # fails rather than answer in prose.
        tokenizer = _tokenizer(gemma4, "<|tool_call>", "<tool_call|>")
        with pytest.raises(InvalidRequestError):
            resolve_forced_tool_call(NAMED, TOOLS, tokenizer)

    @pytest.mark.parametrize("choice", ["required", NAMED])
    def test_openings_never_end_in_whitespace(self, choice):
        # Chat templates trim the partial assistant turn that carries them.
        for parser in (qwen3_coder, json_tools):
            forced = resolve_forced_tool_call(choice, TOOLS, _tokenizer(parser))
            assert forced.opening == forced.opening.rstrip()

    def test_unknown_format_is_rejected(self):
        tokenizer = _tokenizer()
        tokenizer.tool_parser = lambda text, tools=None: {}
        with pytest.raises(InvalidRequestError):
            resolve_forced_tool_call(NAMED, TOOLS, tokenizer)

    @pytest.mark.parametrize(
        ("choice", "tools", "field"),
        [
            ({"type": "function", "function": {"name": "nope"}}, TOOLS, "tool_choice"),
            ({"type": "function", "function": {}}, TOOLS, "tool_choice"),
            ("required", None, "tools"),
            (NAMED, [], "tools"),
        ],
    )
    def test_unmet_choice_is_a_request_error(self, choice, tools, field):
        with pytest.raises(InvalidRequestError) as error:
            resolve_forced_tool_call(choice, tools, _tokenizer())
        assert error.value.field == field


class TestForcedCallMessages:
    FORCED = ForcedToolCall(
        opening="<tool_call>\n<function=f>", close="", single=True, kind="qwen3_coder"
    )

    def test_opening_is_a_partial_assistant_turn(self):
        messages = [{"role": "user", "content": "hi"}]
        assert forced_call_messages(messages, self.FORCED) == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "<tool_call>\n<function=f>"},
        ]

    def test_reasoning_goes_in_reasoning_content(self):
        turn = forced_call_messages([], self.FORCED, "why")[-1]
        assert turn == {
            "role": "assistant",
            "content": "<tool_call>\n<function=f>",
            "reasoning_content": "why",
        }


class FakeEngine:
    """Records stream_chat calls and replays one scripted stream per call."""

    def __init__(self, *streams):
        self.tokenizer = _tokenizer()
        self.streams = list(streams)
        self.calls = []

    async def stream_chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        for output in self.streams.pop(0):
            yield output


def _stream(pieces, *, finish_reason="stop", prompt_tokens=10, cached_tokens=0):
    """Engine outputs for ``pieces``, one token each."""
    outputs, text = [], ""
    for i, piece in enumerate(pieces, 1):
        text += piece
        last = i == len(pieces)
        outputs.append(
            GenerationOutput(
                text=text,
                new_text=piece,
                prompt_tokens=prompt_tokens,
                completion_tokens=i,
                cached_tokens=cached_tokens,
                finished=last,
                finish_reason=finish_reason if last else None,
                first_token_at=100.0 + i,
            )
        )
    return outputs


async def _collect(engine, messages, forced, **kwargs):
    return [
        o async for o in forced_tool_call_outputs(engine, messages, forced, **kwargs)
    ]


USER = [{"role": "user", "content": "Vienna?"}]
CALL = "\n<parameter=city>\nVienna\n</parameter>\n</function>\n"


class TestForcedToolCallOutputs:
    @pytest.mark.asyncio
    async def test_without_reasoning_outputs_start_with_the_opening(self):
        forced = resolve_forced_tool_call(NAMED, TOOLS, _tokenizer())
        messages = forced_call_messages(USER, forced)
        engine = FakeEngine(_stream([CALL[:20], CALL[20:]]))

        outputs = await _collect(
            engine, messages, forced, max_tokens=64, stop=["STOP"], _request_id="r1"
        )

        call = engine.calls[0]
        assert call["messages"] == messages
        # The named function is called once: generation stops at its close.
        assert call["stop"] == ["STOP", "</tool_call>"]
        assert call["_request_id"] == "r1"
        assert outputs[0].new_text == forced.opening + CALL[:20]
        # The stop string is not in the engine's text; the call gets it back.
        assert outputs[-1].text == forced.opening + CALL + "</tool_call>"
        assert "".join(o.new_text for o in outputs) == outputs[-1].text
        assert outputs[-1].completion_tokens == 2

    @staticmethod
    async def _accepts(parser, tools):
        """Whether the grammar of a required call allows a whole reply."""
        xgr = pytest.importorskip("xgrammar")
        vocab = [chr(i) for i in range(128)] + ["<eos>"]
        forced = resolve_forced_tool_call("required", tools, _tokenizer(parser))
        engine = FakeEngine(_stream(["x"]))
        engine.grammar_compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(vocab, stop_token_ids=[128])
        )
        await _collect(engine, USER, forced, max_tokens=64)
        grammar = engine.calls[0]["compiled_grammar"]

        def accepts(text):
            assert text.startswith(forced.opening)
            matcher = xgr.GrammarMatcher(grammar)
            return matcher.accept_string(
                text[len(forced.opening) :]
            ) and matcher.accept_token(128)

        return accepts

    @staticmethod
    def _call(parser, name, value="Vienna"):
        if parser is json_tools:
            arguments = json.dumps({"city": value})
            return (
                f'<tool_call>\n{{"name": "{name}", "arguments": {arguments}}}\n</tool_call>'
            )
        return (
            f"<tool_call>\n<function={name}>\n<parameter=city>\n{value}\n"
            "</parameter>\n</function>\n</tool_call>"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parser", [qwen3_coder, json_tools])
    @pytest.mark.parametrize("tools", [TOOLS, TOOLS[:1]])
    async def test_required_limits_every_name_to_the_offered_tools(self, parser, tools):
        accepts = await self._accepts(parser, tools)
        good = self._call(parser, tools[0]["function"]["name"])
        bad = self._call(parser, "example_function")

        assert accepts(good)
        assert accepts(good + "\n" + good)
        assert not accepts(good + "\n" + bad)
        if len(tools) > 1:
            assert not accepts(bad)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parser", [qwen3_coder, json_tools])
    async def test_required_leaves_arguments_alone_and_calls_whole(self, parser):
        accepts = await self._accepts(parser, TOOLS)
        name = TOOLS[0]["function"]["name"]
        good = self._call(parser, name)

        for value in (
            "",
            "two\nlines",
            'a <tool_call> tag, "name": "x" <b>',
            "use </function> and </tool_call> here",
            "<tool_call>\n<function=example_function>\n</function>\n</tool_call>",
        ):
            reply = self._call(parser, name, value)
            assert accepts(reply)
            body = reply.removeprefix("<tool_call>").removesuffix("</tool_call>")
            parsed = parser.parse_tool_call(body.strip(), TOOLS)
            assert parsed == {"name": name, "arguments": {"city": value}}
        assert not accepts(good[: -len("\n</tool_call>")])
        # A call without its wrapper reaches the parsers too.
        assert not accepts(good + "\n<function=example_function>\n</function>")

    @pytest.mark.asyncio
    async def test_no_grammar_when_the_opening_names_the_function(self):
        forced = resolve_forced_tool_call(NAMED, TOOLS, _tokenizer())
        engine = FakeEngine(_stream([CALL]))
        engine.grammar_compiler = None

        await _collect(engine, USER, forced, max_tokens=64)

        assert "compiled_grammar" not in engine.calls[0]

    @pytest.mark.asyncio
    async def test_required_does_not_stop_after_the_first_call(self):
        forced = resolve_forced_tool_call("required", TOOLS, _tokenizer())
        engine = FakeEngine(_stream(["=get_time>", CALL, "</tool_call>"]))

        outputs = await _collect(engine, USER, forced, max_tokens=64)

        assert engine.calls[0]["stop"] == []
        assert outputs[-1].text == (
            "<tool_call>\n<function=get_time>" + CALL + "</tool_call>"
        )

    @pytest.mark.asyncio
    async def test_reasoning_comes_first_then_the_call(self):
        forced = replace(
            resolve_forced_tool_call(NAMED, TOOLS, _tokenizer()),
            thinks=True,
        )
        reasoning = ["The user", " asks the time.\n"]
        engine = FakeEngine(
            _stream(reasoning, prompt_tokens=10, cached_tokens=4),
            _stream([CALL], prompt_tokens=30, cached_tokens=10),
        )
        kwargs = {
            "max_tokens": 100,
            "stop": ["STOP"],
            "stop_skips_reasoning": True,
            "thinking_budget": 50,
            "_prepared_prompt": ("prompt", [1, 2]),
            "_request_id": "r1",
            "is_partial": False,
        }

        outputs = await _collect(engine, USER, forced, **kwargs)

        phase1, phase2 = engine.calls
        # Phase 1: the model reasons freely until it closes its reasoning.
        assert phase1["messages"] == USER
        assert phase1["stop"] == ["</think>"]
        assert phase1["stop_skips_reasoning"] is False
        assert phase1["thinking_budget"] == 50
        assert phase1["_prepared_prompt"] == ("prompt", [1, 2])
        # Phase 2 continues the same prompt with the reasoning and the opening.
        assert phase2["messages"] == [
            *USER,
            {
                "role": "assistant",
                "content": forced.opening,
                "reasoning_content": "The user asks the time.",
            },
        ]
        assert phase2["is_partial"] is True
        assert "_prepared_prompt" not in phase2
        assert "thinking_budget" not in phase2
        assert phase2["stop"] == ["STOP", "</tool_call>"]
        assert phase2["_request_id"] == "r1-call"
        bridge = "</think>\n\n" + forced.opening
        assert phase2["max_tokens"] == 100 - 2 - len(bridge)

        assert [o.finished for o in outputs] == [False, False, True]
        assert "".join(o.new_text for o in outputs) == outputs[-1].text
        assert outputs[-1].text == (
            "The user asks the time.\n" + bridge + CALL + "</tool_call>"
        )
        # Usage: the client's prompt, then reasoning + opening + call.
        assert outputs[-1].prompt_tokens == 10
        assert outputs[-1].cached_tokens == 4
        assert outputs[-1].completion_tokens == 2 + len(bridge) + 1
        assert outputs[-1].first_token_at == 102.0

    @pytest.mark.asyncio
    async def test_reasoning_that_runs_out_of_tokens_ends_the_reply(self):
        forced = replace(
            resolve_forced_tool_call(NAMED, TOOLS, _tokenizer()), thinks=True
        )
        engine = FakeEngine(_stream(["Hmm", " hmm"], finish_reason="length"))

        outputs = await _collect(engine, USER, forced, max_tokens=2)

        assert len(engine.calls) == 1
        assert outputs[-1].finish_reason == "length"
        assert outputs[-1].text == "Hmm hmm"
        assert "".join(o.new_text for o in outputs) == "Hmm hmm"

    @pytest.mark.asyncio
    async def test_reasoning_that_leaves_no_room_for_a_call_ends_with_length(self):
        forced = replace(
            resolve_forced_tool_call(NAMED, TOOLS, _tokenizer()), thinks=True
        )
        engine = FakeEngine(_stream(["Hm", "m"]))

        outputs = await _collect(engine, USER, forced, max_tokens=8)

        assert len(engine.calls) == 1
        assert outputs[-1].finished and outputs[-1].finish_reason == "length"
        assert outputs[-1].text == "Hmm"

    @pytest.mark.asyncio
    async def test_whole_output_keeps_every_logprob_and_the_first_token_time(self):
        forced = replace(
            resolve_forced_tool_call(NAMED, TOOLS, _tokenizer()), thinks=True
        )

        def stream(pieces, start):
            return [
                replace(o, logprobs=[piece], first_token_at=None, generated_at=start + i)
                for i, (o, piece) in enumerate(zip(_stream(pieces), pieces))
            ]

        engine = FakeEngine(stream(["Hm", "m"], 5.0), stream([CALL[:20], CALL[20:]], 9.0))

        output = await forced_tool_call_output(engine, USER, forced, max_tokens=512)

        assert output.logprobs == ["Hm", "m", CALL[:20], CALL[20:]]
        assert output.first_token_at == 5.0
        assert output.text.endswith("</tool_call>")
