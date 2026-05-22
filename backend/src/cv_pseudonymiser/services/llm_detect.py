"""LLM-based identifier detector.

Wraps :class:`OpenAICompatibleClient`, the versioned prompt, and a
deterministic span locator. The LLM returns ``{type, text}`` only; this
module re-derives character offsets by searching the source — that sidesteps
the "LLMs cannot count" failure mode while still leaning on the LLM for
recall.

For each returned value the locator finds every non-overlapping occurrence,
not just the first, because CVs often repeat the name or email in a page
footer. Matching is whitespace-flexible (any run of whitespace matches any
other run) so heading lines and footer lines line up despite layout drift,
but capitalisation, punctuation, and non-whitespace characters must still
match exactly. Hallucinated entities — values the LLM produced that don't
appear in the source even after whitespace flex — are dropped silently:
a slot only ever replaces text that's actually there.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ..models import IdentifierEntity
from .llm_client import LLMRawEntity, OpenAICompatibleClient

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "pseudonymise_de.txt"

# Splits the LLM-returned needle into non-whitespace tokens. The locator
# rejoins them with ``\s+`` so any run of whitespace in the source matches.
_WHITESPACE_SPLIT = re.compile(r"\s+")


@lru_cache(maxsize=1)
def load_prompt() -> str:
    """Load and cache the active prompt. Cache is per-process; restart to reload."""

    return PROMPT_PATH.read_text(encoding="utf-8")


def detect_identifiers_via_llm(
    text: str,
    *,
    client: OpenAICompatibleClient,
    system_prompt: str | None = None,
) -> list[IdentifierEntity]:
    """High-level detector: call the LLM, locate the spans, return entities.

    The returned list is sorted by start offset and contains no overlapping
    spans. Every literal occurrence of each LLM-returned value is included
    so footer / page-header copies of the same name or email do not leak.
    """

    prompt = system_prompt if system_prompt is not None else load_prompt()
    raw_entities = client.detect_identifiers(text, system_prompt=prompt)
    return locate_spans(text, raw_entities)


def _whitespace_flexible_pattern(needle: str) -> re.Pattern[str]:
    """Build a regex that matches the needle with flexible whitespace.

    Tokens (any non-whitespace runs) must match exactly; whitespace runs
    between tokens are matched as ``\\s+`` so a single space in the
    needle also matches double spaces or a newline in the source. A
    needle with no non-whitespace tokens (whitespace-only) falls back to
    an exact match — protecting against a degenerate empty pattern that
    would otherwise match every position.
    """

    tokens = [t for t in _WHITESPACE_SPLIT.split(needle.strip()) if t]
    if not tokens:
        return re.compile(re.escape(needle))
    return re.compile(r"\s+".join(re.escape(t) for t in tokens))


def locate_spans(text: str, raw_entities: list[LLMRawEntity]) -> list[IdentifierEntity]:
    """Convert LLM-returned ``{type, text}`` entries into offset-bearing entities.

    For each raw entity we scan the source for **every** non-overlapping
    occurrence (whitespace-flexible). Each occurrence becomes its own
    :class:`IdentifierEntity` with ``text`` set to the actual source
    substring at that position — so a footer copy with single spaces and
    a heading copy with double spaces both round-trip with their own
    real characters into splice and mapping rows.

    Entities the LLM hallucinated (no occurrence in the source even
    under whitespace flex) are dropped without raising — pseudonym slot
    replacement should never operate on text that does not exist.
    """

    claimed: list[tuple[int, int]] = []
    located: list[IdentifierEntity] = []

    for raw in raw_entities:
        if not raw.text:
            continue
        pattern = _whitespace_flexible_pattern(raw.text)
        for match in pattern.finditer(text):
            start, end = match.span()
            if start == end:
                # Pathological zero-width match: ignore. Only a degenerate
                # whitespace-only needle could hit this and it's already
                # blocked above, but keeping the guard is cheap.
                continue
            if _overlaps_any(start, end, claimed):
                continue
            claimed.append((start, end))
            located.append(
                IdentifierEntity(
                    type=raw.type,
                    text=text[start:end],
                    start=start,
                    end=end,
                )
            )

    located.sort(key=lambda ent: ent.start)
    return located


def _overlaps_any(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(s < end and start < e for s, e in ranges)
