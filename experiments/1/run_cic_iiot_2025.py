"""Training/explain launcher for the CIC-IIoT-2025 dataset.

Why a dedicated launcher instead of ``main.py --datasets cic-iiot-2025``?

  1. ``main.py`` restricts ``--datasets`` via an argparse ``choices=[...]`` list
     that does not (yet) include ``cic-iiot-2025``, so the CLI rejects it. That
     file is owned by another workstream, so rather than edit it we call
     ``run_experiment`` directly here.
  2. The PA explanation phase resolves a dataset's schema through
     ``pa_explainers.DATASET_SCHEMA_MAP``; the ``cic-iiot-2025 -> CIC-IIoT-2025``
     entry is registered here at runtime (idempotent ``setdefault``) so the run
     is self-contained even before that map is updated upstream.

Everything else (config resolution, per-mode output dirs, seeding, logging)
mirrors ``main.main()`` for a single dataset.

Env vars (all optional):
  MODELS  space-separated model list  (default: "dnn rf xgb")
  PHASE   space-separated phases      (default: "all")
  MODE    xai mode: n | p | b         (default: "p" = protocol-aware)

Run:
  uv run --no-sync python experiments/1/run_cic_iiot_2025.py
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import torch

# Make experiments/1 importable when launched from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pa_explainers  # noqa: E402
from config import load_config  # noqa: E402
from main import ALL_MODELS, run_experiment  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_cic_iiot_2025")

DATASET = "cic-iiot-2025"
SCHEMA_NAME = "CIC-IIoT-2025"


def main() -> None:
    # Ensure the PA explain phase can resolve the schema for this dataset even
    # if the shared map has not been updated upstream yet.
    pa_explainers.DATASET_SCHEMA_MAP.setdefault(DATASET, SCHEMA_NAME)

    models_env = os.environ.get("MODELS", "dnn rf xgb").split()
    phases = os.environ.get("PHASE", "all").split()
    xai_mode = os.environ.get("MODE", "p")
    modes = ["n", "p"] if xai_mode == "b" else [xai_mode]

    for mode in modes:
        config = load_config()
        config.xai_mode = mode
        mode_dir = "normal" if mode == "n" else "protocol-aware"
        config.output_dir = Path("experiments/1/results") / mode_dir
        config.models_dir = Path("experiments/1/results")

        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        config.output_dir.mkdir(parents=True, exist_ok=True)
        log_file = config.output_dir / f"cic_iiot_2025_{time.strftime('%Y%m%d_%H%M%S')}.log"
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logging.getLogger().addHandler(fh)

        logger.info("CIC-IIoT-2025 launcher")
        logger.info(f"XAI mode: {mode_dir}")
        logger.info(f"Dataset: {DATASET}")
        logger.info(f"Phases: {phases}")
        logger.info(f"Models: {models_env or ALL_MODELS}")
        logger.info(f"Output: {config.output_dir}")

        run_experiment(config, [DATASET], phases, models_env)


if __name__ == "__main__":
    main()
