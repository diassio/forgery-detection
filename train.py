"""Refactored entry point.

The original monolithic implementation is preserved in `legacy_train.py`.
Use `main.py` for the new modular pipeline driven by `config.yaml`.
"""

from main import main

if __name__ == "__main__":
    main()