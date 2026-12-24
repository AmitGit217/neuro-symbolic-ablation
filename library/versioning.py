"""Hash and record every library update."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from library.library import Library


def hash_library(library: Library) -> str:
    payload = {
        "version": library.version,
        "names": library.names,
        "expansions": [list(item) for item in library.expansions],
        "macros": [
            {
                "name": macro.name,
                "expansion": list(macro.expansion),
                "contributing_tasks": list(macro.contributing_tasks),
                "task_count": macro.task_count,
                "version": macro.version,
            }
            for macro in library.macros
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class LibraryVersion:
    version: int
    digest: str
    n_macros: int
    added: tuple[str, ...]


def snapshot(library: Library, added: list[str] | None = None) -> LibraryVersion:
    return LibraryVersion(
        version=library.version,
        digest=hash_library(library),
        n_macros=len(library.macros),
        added=tuple(added or ()),
    )
