"""Section-aware chunking.

Chunks never cross a section boundary, so every retrieved passage carries a reliable section label
("experience", "skills" ...). Inside a section we split on blank lines / bullets and pack units up to
``max_chars`` with a small overlap so a bullet that refers to the previous one keeps its context.
"""

from __future__ import annotations

import re

from talent_agent.domain.schemas import ResumeChunk

DEFAULT_MAX_CHARS = 900
DEFAULT_OVERLAP_UNITS = 1


def _units(section_text: str) -> list[str]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", section_text) if b.strip()]
    units: list[str] = []
    for block in blocks:
        if len(block) <= DEFAULT_MAX_CHARS:
            units.append(block)
            continue
        # Oversized block: split on bullet lines, then sentences
        lines = [ln for ln in re.split(r"\n(?=- )", block) if ln.strip()]
        for line in lines:
            if len(line) <= DEFAULT_MAX_CHARS:
                units.append(line.strip())
            else:
                units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip())
    return units


def chunk_sections(
    sections: dict[str, str],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_units: int = DEFAULT_OVERLAP_UNITS,
) -> list[ResumeChunk]:
    chunks: list[ResumeChunk] = []
    index = 0
    for section, text in sections.items():
        units = _units(text)
        current: list[str] = []
        for unit in units:
            if current and len("\n".join(current + [unit])) > max_chars:
                chunks.append(ResumeChunk(section=section, chunk_index=index, content="\n".join(current)))
                index += 1
                current = current[-overlap_units:] if overlap_units else []
                if len("\n".join(current + [unit])) > max_chars:
                    current = []
            current.append(unit)
        if current:
            chunks.append(ResumeChunk(section=section, chunk_index=index, content="\n".join(current)))
            index += 1
    return chunks
