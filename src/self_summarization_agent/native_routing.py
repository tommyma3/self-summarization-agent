"""Routing views of committed Qwen completions. Never render these back into token history."""
import json
import re
from typing import Any

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

from self_summarization_agent.benchmarks.base import AgentScaffold
from self_summarization_agent.models import Message, ToolCall
from self_summarization_agent.prompts import ACTION_TOOLS, DOCUMENT_ID_ARGUMENT
from self_summarization_agent.token_renderer import recover_json_call, unique_json_object

_CALL_OR_PROTOCOL_START = re.compile(
    r'<\s*/?\s*(?:tool_calls?|tool_response|function|parameter|analysis|summary(?:_request)?'
    r'|forced_answer_request|search|document|answer)\b'
    r'|<\||\{\s*"',
    re.IGNORECASE,
)

# vLLM deliberately recovers partial XML. Only let it extract arguments from
# complete function/parameter blocks with no unconsumed interleaved or trailing text.
_PARAMETER_TEXT = r"(?:[^<]++|<(?!/?(?:tool_call>|function[=>]|parameter[=>])))*+"
_CALL = re.compile(
    r"<tool_call>\s*<function=[a-z_]+>\s*"
    rf"(?:<parameter=[a-z_]+>{_PARAMETER_TEXT}</parameter>\s*)*"
    r"</function>\s*</tool_call>\s*"
)
_BROWSECOMP_KEYS = {"search": "query", "get_document": DOCUMENT_ID_ARGUMENT, "finish": "answer"}


def _recover_call_wrapper(body: str) -> str:
    """Recover missing outer tags around one complete function in the routing view."""
    stripped = body.strip()
    if stripped.count("<function=") != 1:
        return body
    if stripped.startswith("<function=") and (
        stripped.endswith("</function>") or stripped.endswith("</tool_call>")
    ):
        stripped = "<tool_call>" + stripped
    if stripped.startswith("<tool_call>") and stripped.endswith("</function>"):
        return stripped + "</tool_call>"
    return stripped


class _StrictQwenToolParser(Qwen3CoderToolParser):
    def _convert_param_value(self, param_value, param_name, param_config, func_name):
        # vLLM otherwise coerces literal "null" strings and falls back to Python
        # literals for invalid JSON arrays. Both can change the executed action.
        kind = param_config.get(param_name, {}).get("type")
        if kind == "string" and param_value.lower() == "null":
            return param_value
        if kind == "array":
            return json.loads(param_value, object_pairs_hook=unique_json_object)
        return super()._convert_param_value(param_value, param_name, param_config, func_name)


class NativeTurnParser:
    def __init__(self, tokenizer, *, enable_thinking: bool, scaffold: AgentScaffold | None = None):
        self.scaffold = scaffold
        self.reasoning_parser = Qwen3ReasoningParser(
            tokenizer, chat_template_kwargs={"enable_thinking": enable_thinking})
        self.request = ChatCompletionRequest(messages=[], tools=scaffold.tools if scaffold else ACTION_TOOLS)
        self.tool_parser = _StrictQwenToolParser(tokenizer, self.request.tools)

    def _valid_call(self, name: str, args: dict[str, Any]) -> bool:
        if self.scaffold:
            return self.scaffold.validate(name, args)
        key = _BROWSECOMP_KEYS.get(name)
        return key is not None and set(args) == {key} and isinstance(args[key], str)

    def _xml_calls(self, suffix: str) -> list[tuple[str, dict[str, Any]]] | None:
        position = 0
        call_count = 0
        while position < len(suffix):
            match = _CALL.match(suffix, position)
            if match is None:
                return None
            position = match.end()
            call_count += 1
        parsed = self.tool_parser.extract_tool_calls(suffix, self.request)
        if len(parsed.tool_calls) != call_count:
            return None
        calls = [(c.function.name, json.loads(c.function.arguments)) for c in parsed.tool_calls]
        # vLLM overwrites earlier occurrences of duplicate parameter names.
        if sum(len(args) for _, args in calls) != suffix.count("<parameter="):
            return None
        return calls

    def parse(self, completion: str, *, call_id: str) -> Message | None:
        try:
            reasoning, content = self.reasoning_parser.extract_reasoning(
                completion.removesuffix("<|im_end|>"), self.request)
        except ValueError:
            return None
        visible = (content or "").strip()
        message = Message(role="assistant", content=visible, reasoning_content=reasoning)
        marker = _CALL_OR_PROTOCOL_START.search(visible)
        if marker is None:
            return message
        prefix = visible[:marker.start()].rstrip()
        suffix = _recover_call_wrapper(visible[marker.start():])
        recovered = recover_json_call(suffix)
        if recovered is not None:
            calls = [recovered]
        elif "<tool_call>" in suffix:
            calls = self._xml_calls(suffix)
            if calls is None:
                return None
        else:
            return message
        if self.scaffold and (prefix or len(calls) != 1):
            return None
        if not all(self._valid_call(name, args) for name, args in calls):
            return None
        if self.scaffold is None and recovered is None:
            # BrowseComp trims XML string arguments. Terminal keystrokes retain their whitespace.
            calls = [(name, {k: v.strip() for k, v in args.items()}) for name, args in calls]
        message.content = prefix
        message.tool_calls = [
            ToolCall(id=call_id if i == 0 else f"{call_id}_{i + 1}", name=name, arguments=args)
            for i, (name, args) in enumerate(calls)
        ]
        return message
