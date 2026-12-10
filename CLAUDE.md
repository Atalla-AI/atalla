# atalla (public SDK, Apache-2.0)

- Run tests: `scripts/dev.sh -m pytest -q` (CPU only; never initialize CUDA locally).
- No venv, uv, Docker or system installs.
- This package owns the data contracts. After model changes regenerate `schemas/`,
  then copy them into atalla-studio and atalla-firebase.
- Never claim anonymization, GPU execution or speedups without evidence.
- Public repository: no private business content, credentials or real data.
