"""Render interval starts and append-only continuations for Qwen."""
from hashlib import sha256
import json
import re
from typing import Any

from self_summarization_agent.chat_template import INITIAL_TEMPLATE_PATH as TEMPLATE_PATH, load_chat_template
from self_summarization_agent.models import Message, ToolCall
from self_summarization_agent.prompts import (
    DOCUMENT_ID_ARGUMENT,
    ConversationPrompt,
    build_forced_answer_prompt,
    build_summary_prompt,
    serialize_messages,
)
from self_summarization_agent.token_stream import TITO_CONTRACT, token_ids


SUMMARY_BODY_REGEX = r"(?:<analysis>[\s\S]*?</analysis>\s*)?(?:<summary>[\s\S]+?</summary>|[^\s<][\s\S]*)"

_NATIVE_CALL = re.compile(
    r"<tool_call>\s*<function=(search|get_document|finish)>\s*(.*?)\s*</function>\s*</tool_call>\s*",
    re.DOTALL,
)
_NATIVE_ARGUMENTS = {"search": "query", "get_document": DOCUMENT_ID_ARGUMENT, "finish": "answer"}
_NESTED_CALL_MARKUP = re.compile(r"</?(?:tool_call>|function[=>]|parameter[=>])")


def recover_call_wrapper(body: str) -> str:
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


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def recover_json_call(body: str) -> tuple[str, dict[str, Any]] | None:
    """Read one complete JSON call, optionally enclosed in tool-call markup."""
    payload = body.strip()
    if payload.startswith("<tool_call>"):
        payload = payload.removeprefix("<tool_call>").removesuffix("</tool_call>").strip()
    if not payload.startswith("{"):
        return None
    try:
        call = json.loads(payload, object_pairs_hook=unique_json_object)
        if set(call) not in ({"name", "arguments"}, {"tool_name", "arguments"}):
            return None
        name = call.get("name", call.get("tool_name"))
        args = call["arguments"]
        if isinstance(args, str):
            args = json.loads(args, object_pairs_hook=unique_json_object)
        if isinstance(name, str) and isinstance(args, dict):
            return name, args
    except ValueError:
        return None
    return None


def parse_native_completion(text: str, *, require_thinking_close: bool = False,
                            call_id: str | None = None) -> Message | None:
    """Routing view only; never used to rebuild inference tokens."""
    body = text.removesuffix("<|im_end|>").strip()
    reasoning = None
    if "</think>" in body:
        reasoning, body = body.split("</think>", 1)
        reasoning = reasoning.removeprefix("<think>").strip()
        body = body.strip()
    elif require_thinking_close or body.startswith("<think>"):
        return None
    body = recover_call_wrapper(body)
    recovered = recover_json_call(body)
    if recovered is not None:
        name, args = recovered
        key = _NATIVE_ARGUMENTS.get(name)
        if key is None or set(args) != {key} or not isinstance(args[key], str):
            return None
        return Message(role="assistant", reasoning_content=reasoning, tool_calls=[
            ToolCall(id=call_id or "call_" + sha256(text.encode()).hexdigest()[:24],
                     name=name, arguments=args)])
    if "<tool_call>" not in body:
        return Message(role="assistant", content=body, reasoning_content=reasoning)
    call_id = call_id or "call_" + sha256(text.encode()).hexdigest()[:24]
    calls = []
    position = 0
    while position < len(body):
        match = _NATIVE_CALL.match(body, position)
        if match is None:
            return None
        name, parameters = match.groups()
        argument = _NATIVE_ARGUMENTS[name]
        value = re.fullmatch(r"<parameter=" + argument + r">\s*([\s\S]*?)\s*</parameter>", parameters)
        if value is None or _NESTED_CALL_MARKUP.search(value[1]):
            return None
        calls.append(ToolCall(id=call_id if not calls else f"{call_id}_{len(calls) + 1}",
                              name=name, arguments={argument: value[1]}))
        position = match.end()
    return Message(role="assistant", content="", reasoning_content=reasoning,
                   tool_calls=calls)


class UnsupportedTokenBoundary(ValueError):
    pass


class QwenAgentTokenRenderer:
    def __init__(self, tokenizer: Any, *, enable_thinking: bool, native_tools: bool = False,
                 scaffold_fingerprint: str | None = None, forced_control: str | None = None,
                 summary_control: str | None = None) -> None:
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.native_tools = native_tools
        self.forced_control = forced_control or build_forced_answer_prompt()
        self.summary_control = summary_control or build_summary_prompt()
        approved = load_chat_template(TEMPLATE_PATH)
        if tokenizer.chat_template != approved:
            raise ValueError("TITO requires the repository qwen3_5_initial.jinja template")
        self.im_start = self._special("<|im_start|>")
        self.im_end = self._special("<|im_end|>")
        self.think_end_id = tokenizer.get_vocab().get("</think>")
        # Include the actual vocabulary/segmentation rules, not just a model path.
        backend = getattr(tokenizer, "backend_tokenizer", None)
        tokenizer_spec = backend.to_str() if backend is not None else json.dumps(
            tokenizer.get_vocab(), sort_keys=True, ensure_ascii=False)
        identity = [TITO_CONTRACT, approved, tokenizer_spec, enable_thinking, native_tools]
        if scaffold_fingerprint is not None:
            identity.extend([scaffold_fingerprint, self.forced_control, self.summary_control])
        self.fingerprint = sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()

    def _encode(self, text: str) -> tuple[int, ...]:
        return token_ids(self.tokenizer.encode(text, add_special_tokens=False))

    def _special(self, text: str) -> int:
        ids = self._encode(text)
        if len(ids) != 1 or self.tokenizer.convert_ids_to_tokens(ids[0]) != text:
            raise ValueError(f"TITO requires atomic special token {text}")
        return ids[0]

    def render_initial_state(self, prompt: ConversationPrompt) -> tuple[int, ...]:
        if any(m.role == "assistant" or m.role == "tool" for m in prompt.messages):
            raise ValueError("Initial state cannot contain sampled history")
        return token_ids(self.tokenizer.apply_chat_template(
            serialize_messages(prompt.messages), tools=list(prompt.tools) or None,
            tokenize=True, return_dict=False, add_generation_prompt=False, enable_thinking=self.enable_thinking,
        ))

    def header(self, generation_kind: str) -> tuple[int, ...]:
        if generation_kind not in {"action", "summary", "forced_answer"}:
            raise ValueError(f"Unsupported generation kind: {generation_kind}")
        prefix = ""
        if generation_kind == "summary":
            prefix = "<|im_start|>user\n" + self.summary_control.strip() + "<|im_end|>\n"
        elif generation_kind == "forced_answer":
            prefix = "<|im_start|>system\n" + self.forced_control.strip() + "<|im_end|>\n"
        return self._encode(prefix + "<|im_start|>assistant\n" + (
            "<think>\n" if self.enable_thinking else "<think>\n\n</think>\n\n"))

    def validate_completion_boundary(self, completion_ids: list[int] | tuple[int, ...],
                                     finish_reason: str | None) -> None:
        if finish_reason == "length" or not completion_ids or completion_ids[-1] != self.im_end:
            raise UnsupportedTokenBoundary("Tool continuation requires a sampled <|im_end|> terminator")

    def render_tool_result(self, message: Message, *, completion_ids: list[int] | tuple[int, ...],
                           finish_reason: str | None) -> tuple[int, ...]:
        return self.render_tool_results([message], completion_ids=completion_ids, finish_reason=finish_reason)

    def render_tool_results(self, messages: list[Message], *, completion_ids: list[int] | tuple[int, ...],
                            finish_reason: str | None) -> tuple[int, ...]:
        self.validate_completion_boundary(completion_ids, finish_reason)
        if self.native_tools:
            if not messages or any(message.role != "tool" or not message.tool_call_id for message in messages):
                raise ValueError("Native tool result must retain its linked call ID")
            body = "\n".join("<tool_response>\n" + message.content.strip() + "\n</tool_response>"
                             for message in messages)
        else:
            message, = messages
            if message.role != "user" or not message.content.startswith("<tool_response>"):
                raise ValueError("Tagged tool result must use the existing user wrapper")
            body = message.content.strip()
        # The model sampled im_end, but its following template newline is external.
        return self._encode("\n<|im_start|>user\n" + body + "<|im_end|>\n")
