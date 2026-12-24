# Third-party software and benchmark material

LocalBench does not redistribute model checkpoints, virtual environments,
vendor inference libraries, or model-generated raw traces.

- Muse Inference is installed separately at the documented pinned version. Its
  package and dependencies retain their upstream licenses.
- Inkling Pipeline V2 uses an externally supplied compatible `mlx_vlm` backend.
  That backend is not vendored or modified by this repository. See the setup
  documentation for the tested capability requirements.
- Public benchmark questions and their answer keys remain subject to their
  original source terms. Dataset manifests record provenance. Download/setup
  commands do not grant additional redistribution or usage rights.
- Original local evaluation tasks are not official MMLU, AIME, CRUXEval,
  LiveCodeBench, GPQA or BFCL leaderboard results. The experiment documentation
  identifies the public material and the original tasks used.

Do not commit authentication tokens or private model-library paths. Review the
upstream model terms before downloading or moving checkpoints to another device.
