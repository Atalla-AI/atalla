"""Token counting with an explicitly named tokenizer."""

import re

from ..exceptions import ExecutionError


def get_counter(spec: str):
    """Return ``(counter, description)`` for a tokenizer specification.

    * ``whitespace`` - whitespace-separated words.
    * ``regex`` - words and punctuation marks.
    * ``hf:/path/tokenizer.json`` - a local Hugging Face tokenizer file.
    * ``tiktoken:<encoding>`` - needs the optional ``tiktoken`` package.

    ``whitespace`` and ``regex`` are NOT model tokenizers.
    """
    if spec == "whitespace":
        return lambda t: len(t.split()), "whitespace words (not model tokens)"
    if spec == "regex":
        pattern = re.compile(r"\w+|[^\w\s]")
        return lambda t: len(pattern.findall(t)), "regex words/punctuation (not model tokens)"
    kind, _, value = spec.partition(":")
    try:
        if kind == "hf" and value:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(value)
            return lambda t: len(tokenizer.encode(t).ids), f"Hugging Face {value}"
        if kind == "tiktoken" and value:
            import tiktoken

            encoding = tiktoken.get_encoding(value)
            return lambda t: len(encoding.encode(t)), f"tiktoken {value}"
    except ImportError as error:
        raise ExecutionError(f"tokenizer {spec!r} needs: pip install atalla-ai[ai]") from error
    except Exception as error:  # tokenizer libraries raise bare exceptions
        raise ExecutionError(f"could not load tokenizer {spec!r}: {error}") from error
    raise ExecutionError(f"unknown tokenizer {spec!r}")
