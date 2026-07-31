# Contributing

Install hooks once with `pre-commit install` (pre-commit is in `requirements.lock`); every commit then runs ruff (lint + import sort, autofix) and black.
Run `make lint` to check the whole repo the same way CI does.
If a hook rewrites files, re-stage them and commit again.
