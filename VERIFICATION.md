# Public sharing verification — 2026-12-02

- Public repository cloned with Git credential helper explicitly disabled: PASS.
- The checked-in download_checkpoint.py fetched both final and 512 Release checkpoints without an authorization header: PASS.
- Both checkpoint SHA256 values match checkpoint_downloads.json. Final SHA256 is b42575ca1cd0bb52c70ff9d40c1a74160b0646f49355972d5f3f09f141069245.
- Downloaded final weight loaded from the fresh clone and ran a real held-out validation image (ID 1): CPU, exactly one shared backbone invocation, 10 class scores, 7 displayed boxes and native 806x950 mask. This is a smoke check, not a repeated accuracy evaluation.
- Gradio launched from the fresh clone with the downloaded checkpoint: HTTP 200. Temporary verification server was then stopped.
- Nine metrics regression groups and FCOS assignment/decode/FP32-loss tests passed from the fresh clone.

Existing local Python/dependencies were reused. A clean environment install on another teammate computer has not been verified. Model validation numbers come from the fixed 117-image independent evaluation, not this one-image check. At the owner's subsequent explicit request, the complete handoff including course data, teacher files and delivery materials is now available as a public Release ZIP. It is separate from the Git source tree.

Clone/download need no collaborator invitation. Direct pushes require repository write permission; teammates can also Fork and submit a Pull Request.

## Complete archive publication

Complete handoff ZIP: 1,559,848,521 bytes, 1507 files, SHA256 351271a090a3c4065037b126ab8e2d88a2e6567ae61f3f2434d6a9116c08b698. The local ZIP passed all-entry CRC/SHA checks before upload; GitHub asset size/state and server digest are verified after upload. Use README complete-download link or download_checkpoint.py --variant complete.
