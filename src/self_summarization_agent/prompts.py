from collections.abc import Iterable, Mapping
from copy import deepcopy
import json
from typing import Any

from self_summarization_agent.models import Message, ToolCall


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the retrieval index for passages relevant to the question.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A focused search query.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

DOCUMENT_ID_ARGUMENT = "docid"

DOCUMENT_TOOL = {
    "type": "function",
    "function": {
        "name": "get_document",
        "description": "Retrieve the full text of one document returned by search.",
        "parameters": {
            "type": "object",
            "properties": {
                DOCUMENT_ID_ARGUMENT: {
                    "type": "string",
                    "description": "The document identifier returned by search.",
                }
            },
            "required": [DOCUMENT_ID_ARGUMENT],
            "additionalProperties": False,
        },
    },
}

FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Submit the best-supported final answer and end the episode.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "The final answer to the user's question.",
                }
            },
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
}

ACTION_TOOLS = [SEARCH_TOOL, DOCUMENT_TOOL, FINISH_TOOL]
FORCED_ANSWER_TOOLS = [FINISH_TOOL]
FORCED_FINISH_TOOL_CHOICE = {
    "type": "function",
    "function": {"name": "finish"},
}


class ConversationPrompt(str):
    """Readable prompt text carrying the structured messages used by chat templates."""

    def __new__(
        cls,
        messages: Iterable[Message],
        *,
        tools: Iterable[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        parallel_tool_calls: bool = False,
        generation_kind: str = "action",
    ):
        copied_messages = tuple(copy_message(message) for message in messages)
        value = render_messages(copied_messages)
        prompt = super().__new__(cls, value)
        prompt.messages = copied_messages
        prompt.tools = tuple(deepcopy(list(tools or [])))
        prompt.tool_choice = deepcopy(tool_choice)
        prompt.parallel_tool_calls = parallel_tool_calls
        prompt.generation_kind = generation_kind
        return prompt

    def __getnewargs__(self) -> tuple[tuple[Message, ...]]:
        # str subclasses pickle their string value as the sole __new__ argument
        # by default, which would re-enter this constructor with a plain string.
        # Reconstruct from the structured messages instead so prompts survive
        # multiprocessing queue round-trips.
        return (self.messages,)


def copy_tool_call(tool_call: ToolCall) -> ToolCall:
    return ToolCall(
        id=tool_call.id,
        name=tool_call.name,
        arguments=deepcopy(tool_call.arguments),
        type=tool_call.type,
    )


def copy_message(message: Message) -> Message:
    return Message(
        role=message.role,
        content=message.content,
        reasoning_content=message.reasoning_content,
        tool_calls=[copy_tool_call(tool_call) for tool_call in message.tool_calls],
        tool_call_id=message.tool_call_id,
    )


def render_messages(messages: Iterable[Message]) -> str:
    rendered: list[str] = []
    for message in messages:
        body = message.content
        if message.reasoning_content:
            body = f"<think>{message.reasoning_content}</think>\n{body}"
        if message.tool_calls:
            calls = [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.name,
                        "arguments": tool_call.arguments,
                    },
                }
                for tool_call in message.tool_calls
            ]
            body = f"{body}\n{json.dumps(calls, ensure_ascii=False)}".strip()
        if message.tool_call_id:
            body = f"tool_call_id={message.tool_call_id}\n{body}"
        rendered.append(f"### {message.role.upper()}\n{body}")
    return "\n".join(rendered)


def serialize_messages(
    messages: Iterable[Message],
    *,
    for_api: bool = False,
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for message in messages:
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.reasoning_content is not None:
            # vLLM currently returns `reasoning`; Qwen tokenizers consume
            # `reasoning_content`. Retain the provider-neutral artifact name and
            # let the API adapter translate it when necessary.
            item["reasoning" if for_api else "reasoning_content"] = message.reasoning_content
        if message.tool_calls:
            item["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.name,
                        "arguments": (
                            json.dumps(tool_call.arguments, ensure_ascii=False)
                            if for_api
                            else deepcopy(tool_call.arguments)
                        ),
                    },
                }
                for tool_call in message.tool_calls
            ]
        if message.tool_call_id is not None:
            item["tool_call_id"] = message.tool_call_id
        serialized.append(item)
    return serialized


def format_tool_result(tool_result: str) -> str:
    return f"<information>{tool_result}</information>"


def format_tool_response(tool_result: str) -> str:
    return f"<tool_response>\n{format_tool_result(tool_result)}\n</tool_response>"


_FINAL_ANSWER_FORMAT = """Your final answer should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you
should cite your evidence documents inline by enclosing their docids in square brackets [] at
the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}"""


def build_system_prompt() -> str:
    return f"""You are an expert research agent. Think first, then output exactly one action:
(1) Call a search engine using format: <search> your query </search>.
(2) Call the document tool to retrieve documents using format: <document> docid </document>.
(3) Provide your final answer using the Explanation, Exact Answer, and Confidence format below.
(4) When the user prompts a summary request, compact the agent context into a summary for further steps using format: <summary> summary </summary>.

A <summary>...</summary> user message is prior agent state for the original query. On <summary_request>, do not search, retrieve, or answer; after thinking, output only one <summary>...</summary> block.

{_FINAL_ANSWER_FORMAT}
"""


def build_native_tool_system_prompt() -> str:
    return f"""You are a deep research agent. You need to answer the given question by interact
ing with a search engine, using the search tool provided. Please perform reasoning and
use the tool step by step, in an interleaved manner. You may use the search tool multiple times.
To submit your final answer, call finish(answer) exactly once. Put the entire formatted answer in the answer argument.
{_FINAL_ANSWER_FORMAT}"""


def build_forced_answer_prompt(*, native_tools: bool = False) -> str:
    instruction = ("Call finish(answer) with your entire best-supported final answer in the answer argument"
                   if native_tools else "Provide your best-supported final answer")
    return f"""<forced_answer_request>
The final-answer boundary has been reached. {instruction} using the Explanation:, Exact Answer:, and Confidence: sections specified in the system instructions. Do not search or retrieve more documents.
</forced_answer_request>"""


def build_forced_answer_system_prompt() -> str:
    """Compatibility alias for the appended forced-answer instruction."""
    return build_forced_answer_prompt()


def build_summary_prompt(*, max_summary_tokens: int | None = None) -> str:
    # Retain the keyword for compatibility with existing callers; the limit is
    # enforced by the runtime rather than disclosed in the compaction prompt.
    del max_summary_tokens
    return """You have been working on the task described above but have not yet completed it. Write a continuation summary that will allow you (or another instance of yourself) to resume work efficiently in a future context window where the conversation history will be replaced with this summary. Your summary should be structured, concise, and actionable. Include:
1. Task Overview
The user's core request and success criteria
Any clarifications or constraints they specified
2. Current State
What has been completed so far
Files created, modified, or analyzed (with paths if relevant)
Key outputs or artifacts produced
3. Important Discoveries
Technical constraints or requirements uncovered
Decisions made and their rationale
Errors encountered and how they were resolved
What approaches were tried that didn't work (and why)
4. Next Steps
Specific actions needed to complete the task
Any blockers or open questions to resolve
Priority order if multiple steps remain
5. Context to Preserve
User preferences or style requirements
Domain-specific details that aren't obvious
Any promises made to the user
Be concise but complete—err on the side of including information that would prevent duplicate work or repeated mistakes. Write in a way that enables immediate resumption of the task.
Wrap your summary in <summary></summary> tags.

CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.
- You already have all the context you need in the conversation above.
- Tool calls will be REJECTED and will waste your only turn — you will fail the task.
"""


def build_native_summary_system_prompt() -> str:
    return """You have been working on the task described above but have not yet completed it. Write a continuation summary that will allow you (or another instance of yourself) to resume work efficiently in a future context window where the conversation history will be replaced with this summary. Your summary should be structured, concise, and actionable. Include:
1. Task Overview
The user's core request and success criteria
Any clarifications or constraints they specified
2. Current State
What has been completed so far
Files created, modified, or analyzed (with paths if relevant)
Key outputs or artifacts produced
3. Important Discoveries
Technical constraints or requirements uncovered
Decisions made and their rationale
Errors encountered and how they were resolved
What approaches were tried that didn't work (and why)
4. Next Steps
Specific actions needed to complete the task
Any blockers or open questions to resolve
Priority order if multiple steps remain
5. Context to Preserve
User preferences or style requirements
Domain-specific details that aren't obvious
Any promises made to the user
Be concise but complete—err on the side of including information that would prevent duplicate work or repeated mistakes. Write in a way that enables immediate resumption of the task.
Wrap your summary in <summary></summary> tags."""


def build_summary_system_prompt(*, max_summary_tokens: int | None = None) -> str:
    """Compatibility alias for the appended compaction instruction."""
    return build_summary_prompt(max_summary_tokens=max_summary_tokens)


def build_initial_messages(user_prompt: str, *, native_tools: bool = False) -> list[Message]:
    return [
        Message(
            role="system",
            content=build_native_tool_system_prompt() if native_tools else build_system_prompt(),
        ),
        Message(role="user", content=user_prompt),
    ]


def format_compacted_summary(summary: str) -> str:
    """Mark a model-generated compressed state when it becomes the next user input."""
    return (
        "This session is being continued from a previous conversation that ran out of context. "
        "The summary below covers the earlier portion of the conversation.\n\n"
        f"<summary>\n{summary}\n</summary>"
    )


def build_compacted_messages(
    user_prompt: str,
    summary: str,
    *,
    native_tools: bool = False,
) -> list[Message]:
    return [
        Message(
            role="system",
            content=build_native_tool_system_prompt() if native_tools else build_system_prompt(),
        ),
        Message(role="user", content=user_prompt),
        Message(role="user", content=format_compacted_summary(summary)),
    ]
