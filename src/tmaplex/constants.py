"""Fixed geometry of the TMAplex predictor and its whole-slide inference.

All constants match those used to train TMAplex and to generate the virtual proteomic maps
in the accompanying manuscript; changing them produces maps that are not comparable to the
frozen CODEX-calibrated readout parameters.

Window geometry (resampled 0.5076 um/px frame)::

    |<-HALO->|<-------- WIN = 192 px (3 x 3 regions of 64 px) -------->|<-HALO->|
    |<------------------------- CROP_SIZE = 256 px ------------------------>|

The model encodes the 256 px crop resized to 384 px (24 x 24 tokens of 16 px): the outer
HALO_TOK = 3 tokens on each side absorb peripheral context; the central 18 x 18 tokens split
into 3 x 3 target subregions of CELL_TOK x CELL_TOK = 6 x 6 tokens (64 px, ~32.5 um each).
"""
from __future__ import annotations

TARGET_MPP = 0.5076          # um / pixel after resampling (same-section CODEX pixel grid)
WIN = 192                    # target window side in resampled pixels (~97.5 um)
HALO = 32                    # symmetric peripheral context halo on each side (~16.2 um)
CROP_SIZE = WIN + 2 * HALO   # 256 px model crop (~130 um)
CELL = 64                    # subregion side in resampled pixels (~32.5 um)
NC = WIN // CELL             # subregions per window side (3 -> 3x3 subregions per window)
ORIGIN = 32                  # offset of the first window in resampled pixels
STRIDE = WIN                 # non-overlapping target windows
INPUT_SIZE = 384             # MUSK input resolution (the 256 px crop is resized to 384)
PIXEL_MEAN = 0.5             # MUSK / Inception normalisation
PIXEL_STD = 0.5
EMBED_DIM = 1024             # MUSK-large token width
TOKEN_GRID = 24              # 384 / 16 patch tokens per side
HALO_TOK = TOKEN_GRID * HALO // CROP_SIZE        # 3 context tokens per side
CELL_TOK = (TOKEN_GRID - 2 * HALO_TOK) // NC     # 6 x 6 tokens per 64 px subregion
REGION_UM = CELL * TARGET_MPP                    # 32.4864 um
N_MARKERS = 33

# TMAplex decoder architecture
TAPS = (5, 11, 17, 23)       # 0-indexed MUSK encoder blocks (blocks 6, 12, 18 and 24)
FIRST_TUNED_LAYER = 18       # blocks 18..23 (+ final LayerNorm) fine-tuned; 0..17 frozen
HEAD_DIM = 256
HEAD_HEADS = 8

# Blank-window rule, evaluated on the central 192 x 192 target window (excluding halo):
BLANK_MAX_STD = 6.0
BLANK_MIN_MEAN = 240.0

# Slides scanned more coarsely than this are not up-sampled.
MAX_MPP_RATIO = 1.05

MUSK_ARCH = "musk_large_patch16_384"
MUSK_VOCAB = 64010
DEFAULT_WEIGHTS_FILENAME = "model.safetensors"

assert CROP_SIZE == 256 and HALO_TOK == 3 and CELL_TOK == 6 and CELL_TOK * NC + 2 * HALO_TOK == TOKEN_GRID
