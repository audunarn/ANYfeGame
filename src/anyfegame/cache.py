"""Keep recently solved structures alive between edits.

A player mostly changes loads on a structure that stands still. What depends
only on the structure is kept: the solver model, its ``AnalysisSession``
(stiffness, constraints, factorisation) and the own-weight load vector.

The key is taken from the *built* structure - node coordinates, elements with
their material, thickness or section values, and supports - so two requests
share an entry only if they would have built the same solver model. Loads and
the gravity switch are not part of it. Every request is still read and checked
by ``solve.build`` before the cache is looked at.

Not thread-safe by itself: use it only while holding the solve lock.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Hashable

MAX_ENTRIES = 4
MAX_TOTAL_DOFS = 40000  # a structure larger than this on its own is not kept


class Entry:
    """One structure: the solver model and what has been prepared for it."""

    def __init__(self, model: Any):
        from anyfesolver import AnalysisSession

        self.model = model
        self.dofs = int(model.mesh.dof_manager.total_dofs)
        self.session = AnalysisSession(model, max_factorizations=1, max_output_plans=1)
        self._weight = None

    def weight(self, gravity: tuple[float, float, float]):
        """The own-weight load vector, assembled once by the solver."""
        if self._weight is None:
            from anyfesolver import LoadCase
            from anyfesolver.matrix_assembly import assemble_load_vector

            case = LoadCase("own weight")
            case.set_gravity(*gravity)
            vector = assemble_load_vector(self.model, case)[0].copy()
            vector.setflags(write=False)
            self._weight = vector
        return self._weight

    def stiffness(self):
        return self.session.stiffness_plan(self.model).matrix

    def close(self) -> None:
        self.session.close()


class StructureCache:
    """Least recently used structures, bounded in number and total size."""

    def __init__(self, max_entries: int = MAX_ENTRIES, max_total_dofs: int = MAX_TOTAL_DOFS):
        self.max_entries = max_entries
        self.max_total_dofs = max_total_dofs
        self.entries: OrderedDict[Hashable, Entry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def take(self, key: Hashable, model: Any) -> Entry:
        """Remove and return the entry for ``key``, or a new one around ``model``.

        The caller gives it back with ``keep`` after a good solve. Anything
        else (a refusal, an exception) leaves nothing behind.
        """
        entry = self.entries.pop(key, None)
        if entry is None:
            self.misses += 1
            return Entry(model)
        self.hits += 1
        return entry

    def keep(self, key: Hashable, entry: Entry) -> None:
        if entry.dofs > self.max_total_dofs:
            entry.close()
            return
        self.entries[key] = entry
        while (
            len(self.entries) > self.max_entries
            or sum(e.dofs for e in self.entries.values()) > self.max_total_dofs
        ):
            self.entries.popitem(last=False)[1].close()

    def discard(self, key: Hashable) -> None:
        entry = self.entries.pop(key, None)
        if entry is not None:
            entry.close()

    def clear(self) -> None:
        while self.entries:
            self.entries.popitem()[1].close()
