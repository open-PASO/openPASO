"""Base class for 4C physics module generators.

All physics-specific generators inherit from BaseGenerator and provide
structured domain knowledge and YAML templates for LLM-driven simulation
setup.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseGenerator(ABC):
    """Abstract base class for all 4C physics module generators.

    Each generator encapsulates domain knowledge for a specific physics module
    (e.g., scalar transport, solid mechanics, peridynamics) and exposes it in
    a structured form that LLMs can consume to produce correct .4C.yaml input
    files.

    Subclasses must define the class-level attributes and implement the three
    abstract methods.
    """

    # ── Class-level metadata (override in every subclass) ──────────────

    module_key: str          # Registry key, e.g. "particle_pd"
    display_name: str        # Human-readable, e.g. "Peridynamics (Bond-Based)"
    problem_type: str        # 4C PROBLEM TYPE value, e.g. "Particle"

    # ── Abstract interface ─────────────────────────────────────────────

    @abstractmethod
    def get_knowledge(self) -> dict[str, Any]:
        """Return structured domain knowledge for LLM consumption.

        Expected keys (all optional but recommended):
            description          – One-paragraph module overview.
            required_sections    – List of mandatory .4C.yaml section names.
            materials            – Dict mapping material name to parameter dict.
            solver               – Solver recommendations (type, tolerances, ...).
            time_integration     – Time-stepping advice.
            pitfalls             – List of common-mistake strings.
            unit_systems         – Dict describing consistent unit sets.
            typical_experiments  – List of dicts with name + description.
        """

    @abstractmethod
    def get_template(self, variant: str = "default") -> str:
        """Return a minimal working YAML template.

        Parameters
        ----------
        variant : str
            Template variant name (see :meth:`list_variants`).

        Returns
        -------
        str
            A complete, runnable .4C.yaml input-file string.

        Raises
        ------
        ValueError
            If *variant* is not recognised by this generator.
        """

    @abstractmethod
    def list_variants(self) -> list[dict[str, str]]:
        """List available template variants.

        Returns
        -------
        list[dict]
            Each dict has at least ``name`` and ``description`` keys.
        """

    # ── Convenience helpers (not usually overridden) ───────────────────

    def get_pitfalls(self) -> list[str]:
        """Return the list of common pitfalls for this physics module."""
        return self.get_knowledge().get("pitfalls", [])

    def get_material_catalog(self) -> dict[str, Any]:
        """Return the materials sub-dictionary from the knowledge base."""
        return self.get_knowledge().get("materials", {})

    def __repr__(self) -> str:
        return f"<{type(self).__name__} module_key={self.module_key!r}>"
