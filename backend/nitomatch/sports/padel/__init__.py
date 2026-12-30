"""Doubles on a walled court.

Load the shared racket pipeline under a separate module namespace. Relative
imports bind each engine to its own geometry, caches and API even when
both are serving requests in the same process. Local modules take priority.
"""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parent.parent / "tennis"))
