"""OpenAI Responses API tool loop for Anima-AI's character assistant."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from rag.retrieval import CharacterRetriever

from .tools import CharacterTools, TOOL_DEFINITIONS

SYSTEM_INSTRUCTIONS = """You are the knowledge assistant in Anima-AI, an unofficial educational prototype about Olaf and the Frozen setting.
For factual questions about the character or world, use retrieve_character_knowledge and base the answer on its returned passages. Cite source filenames in square brackets, such as [character_profile.md]. If retrieval says no sufficiently relevant passage was found, clearly say the notes do not establish the answer; do not fill gaps from memory.
Use list_knowledge_topics to check document coverage and get_system_capabilities for questions about the software. Keep Frozen story facts, interpretation, and prototype implementation status separate. Use original wording; do not reproduce scripts, long dialogue, or song lyrics. Do not claim the prototype is official or affiliated with Disney."""


@dataclass(frozen=True)
class AgentReply:
    text: str
    sources: list[str]
    tools_used: list[str]


class OpenAICharacterAgent:
    def __init__(
        self,
        retriever: CharacterRetriever,
        model: str | None = None,
        client: OpenAI | None = None,
        max_tool_rounds: int = 4,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-6.2-astra")
        self.client = client or OpenAI()
        self.tools = CharacterTools(retriever)
        self.max_tool_rounds = max_tool_rounds

    def answer(
        self, question: str, history: list[dict[str, str]] | None = None
    ) -> AgentReply:
        if not question.strip():
            raise ValueError("Question cannot be empty")

        input_items: list[Any] = list(history or [])
        input_items.append({"role": "user", "content": question.strip()})
        sources: list[str] = []
        tools_used: list[str] = []

        for tool_round in range(self.max_tool_rounds + 1):
            response = self.client.responses.create(
                model=self.model,
                instructions=SYSTEM_INSTRUCTIONS,
                input=input_items,
                tools=TOOL_DEFINITIONS,
                parallel_tool_calls=False,
                max_output_tokens=500,
                include=["reasoning.encrypted_content"],
                store=False,
            )
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                return AgentReply(
                    text=(response.output_text or "I could not produce an answer.").strip(),
                    sources=list(dict.fromkeys(sources)),
                    tools_used=tools_used,
                )
            if tool_round >= self.max_tool_rounds:
                return AgentReply(
                    text="I couldn't finish because the tool-call limit was reached.",
                    sources=list(dict.fromkeys(sources)),
                    tools_used=tools_used,
                )

            # The Responses API expects the model's function-call items and our
            # function_call_output items to be included in the next input.
            input_items.extend(
                item.model_dump(mode="json", exclude_none=True)
                for item in response.output
            )
            for call in calls:
                tools_used.append(call.name)
                try:
                    arguments = json.loads(call.arguments)
                    result = self.tools.execute(call.name, arguments)
                except (json.JSONDecodeError, TypeError) as error:
                    result = {"error": f"Invalid tool arguments: {error}"}
                except Exception as error:
                    result = {
                        "error": f"Tool execution failed ({type(error).__name__}). Do not guess from unavailable evidence."
                    }

                if call.name == "retrieve_character_knowledge":
                    for match in result.get("results", []):
                        source = match.get("source")
                        if source:
                            sources.append(source)
                elif call.name == "get_system_capabilities" and result.get("source"):
                    sources.append(result["source"])

                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": json.dumps(result, ensure_ascii=False),
                    }
                )

        raise RuntimeError("Agent ended unexpectedly")


