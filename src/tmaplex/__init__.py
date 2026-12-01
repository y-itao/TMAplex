"""TMAplex: virtual spatial proteomics from routine H&E whole-slide images.

Sub-modules
-----------
``tmaplex.infer``     H&E whole-slide image -> 33-protein regional maps + window embeddings
``tmaplex.model``     TMAplex predictor (halo-buffered multi-layer MUSK, regional marker queries, co-expression residual)
``tmaplex.readouts``  regional maps -> CODEX-calibrated spatial readouts
``tmaplex.tilefuse``  window-level residual fusion multiple-instance learning (TileFuse and baselines)

Heavy dependencies (PyTorch, OpenSlide) are imported lazily so that the
readout and downstream statistical utilities work in a NumPy/SciPy-only environment.
"""

__version__ = "1.0.0"
MODEL_NAME = "TMAplex"
