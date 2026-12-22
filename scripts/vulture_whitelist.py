"""Names that Vulture must count as used by callers it cannot see.

Vulture reads this file alongside the package. A bare name here exempts every
definition of that name, so add one only when an external caller needs it and
record why. The current public API is declared in ``__all__``; no names need an
exemption.
"""
