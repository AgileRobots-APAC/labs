from __future__ import annotations

import logging

from training.trainer.runtime import main

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
