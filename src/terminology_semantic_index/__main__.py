"""``python -P -m terminology_semantic_index`` is the command ``tsi``."""

from __future__ import annotations

import sys

from .command import main

sys.exit(main())
