"""A tool-less, stateless LLM call on the Claude subscription (plan D4).

Same transport as the guide writer (``src.guides.writer.run_with_sdk``): a fresh
``ClaudeSDKClient`` session per call, billed through ``CLAUDE_CODE_OAUTH_TOKEN`` (``sdk_env``
blanks the pay-as-you-go key). ``tools=[]`` removes every built-in tool, so the model sees only
the transcript it is given.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Protocol

from src.guides.writer import sdk_env


class LLMError(RuntimeError):
    pass


class JsonLLM(Protocol):
    model: str

    async def complete(self, system: str, prompt: str) -> str: ...


class SdkJsonLLM:
    def __init__(
        self,
        model: str,
        *,
        effort: str | None = None,
        rate_limit_pause_s: float = 90.0,
        attempts: int = 3,
    ) -> None:
        self.model = model
        self.effort = effort
        self.rate_limit_pause_s = rate_limit_pause_s
        self.attempts = attempts

    async def complete(self, system: str, prompt: str) -> str:
        last: str | None = None
        for attempt in range(self.attempts):
            text, error = await self._once(system, prompt)
            if not error:
                return text
            last = error
            # Subscription limits surface as error == "rate_limit" (memory: agent-sdk-pitfalls).
            await asyncio.sleep(self.rate_limit_pause_s * (attempt + 1))
        raise LLMError(f"{self.model}: {last}")

    async def _once(self, system: str, prompt: str) -> tuple[str, str | None]:
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ClaudeSDKClient,
            ResultMessage,
            TextBlock,
        )

        kwargs: dict[str, Any] = {}
        if self.effort:
            kwargs["effort"] = self.effort
        options = ClaudeAgentOptions(
            model=self.model,
            system_prompt=system,
            tools=[],
            max_turns=1,
            continue_conversation=False,
            resume=None,
            setting_sources=[],
            env=sdk_env(),
            **kwargs,
        )
        chunks: list[str] = []
        error: str | None = None
        try:
            async with ClaudeSDKClient(options=options) as client:
                await client.query(prompt)
                async for message in client.receive_response():
                    if isinstance(message, AssistantMessage):
                        if message.error:
                            error = str(message.error)
                        for block in message.content:
                            if isinstance(block, TextBlock):
                                chunks.append(block.text)
                    elif isinstance(message, ResultMessage) and message.is_error:
                        error = error or (
                            "; ".join(message.errors) if message.errors else message.subtype
                        )
        except Exception as exc:  # transport failures retry like rate limits
            error = f"{type(exc).__name__}: {exc}"
        return "".join(chunks), error


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any]:
    """The first JSON object in a reply, tolerating a code fence or prose around it."""
    fenced = _FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    value = json.loads(candidate[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("reply JSON is not an object")
    return value
