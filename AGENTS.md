# Project constraints

- One trainable shared backbone, jointly optimized classification/detection/segmentation heads; never splice independent task models.
- Model quality on the fixed 468/117 training/validation split has priority. Never train/tune/select with the 65 hidden-test images, labels or outputs.
- Original data, checkpoints, logs and teacher files are read-only; use new run names and artifact directories.
- Report all three validation metrics and per-class tradeoffs, real runtime evidence, and failure cases. Do not fabricate grades, screenshots or videos.
- Keep changes minimal and test real data/coordinate/metric logic. New checkpoints require independent full validation, then freeze and test export.
- The bundled historical model is an immutable fallback. User-authorized new optimization is permitted on train/val only.
