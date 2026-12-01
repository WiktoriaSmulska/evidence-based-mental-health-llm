"""Extended automatic evaluation entry point.

This is a compatibility wrapper around ``04_evaluation.py``.  The original
extended script used a one-sided Wilcoxon test and generated a separate,
smaller scenario set.  Directional tests require a pre-registered hypothesis,
so the statistical protocol now lives in ``04_evaluation.py`` and uses
two-sided tests, effect sizes, 95% CIs, Holm correction, mixed-effects models,
and power analysis.

The wrapper is intentionally thin but not a stub:

* it has a proper ``main`` guard and returns an exit code;
* it writes to a **separate** default directory so an extended run cannot
  overwrite the main automatic results;
* ``--resume`` / ``--force`` are forwarded to the checkpointing logic in
  ``04_evaluation.py``.
"""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from importlib import import_module

import config

DEFAULT_OUTPUT_DIR = os.path.join(config.PROCESSED_DIR, "evaluation_extended")


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--output-dir" not in arguments:
        arguments.extend(["--output-dir", DEFAULT_OUTPUT_DIR])

    module = import_module("04_evaluation")
    module.main(arguments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
