"""Normalize LangChain message content to plain text.

``AIMessage.content`` is a ``str`` for most providers, but providers such as
Gemini can return a list of content blocks (text, thinking, ...). Code that
calls ``.strip()`` or a regex on the raw value would crash on those.
"""
from typing import Any


def message_text(content: Any) -> str:
    """Return the text of a message's ``content`` whatever shape the provider used."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)
