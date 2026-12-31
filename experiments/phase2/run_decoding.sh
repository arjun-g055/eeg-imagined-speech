#!/bin/sh
# Phase 2 decoding, from the unified data to the figures. Run it from the repository root.
set -eu
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ALL="ds_inner bcic agu_trad agu_game"
uv run pytest -q tests/test_decoding.py
uv run python -m src.decoding.personalize main $ALL
uv run python -m src.decoding.personalize controls $ALL
uv run python -m src.decoding.personalize shift agu_trad agu_game
uv run python -m src.decoding.personalize shuffled $ALL
uv run python -m src.decoding.personalize transfer
uv run python -m src.decoding.personalize summary
uv run python -m src.decoding.decoders extras $ALL
uv run python -m src.decoding.decoders final $ALL
uv run python -m src.decoding.decoders leak
uv run python -m src.decoding.decoders classical $ALL
uv run python -m src.decoding.decoders deep agu_trad agu_game ds_inner bcic
uv run python -m src.decoding.decoders summary
uv run python -m src.decoding.figures
