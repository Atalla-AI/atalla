---
name: atalla-gpu-processing
description: Decide whether and how to use a GPU engine with Atalla.
---

# atalla-gpu-processing

Check `atalla capabilities --json`. Only status AVAILABLE (from `--smoke-test` on a GPU machine) means the engine works. cuDF and Sirius adapters are experimental. Never report GPU execution unless the run's `backends` says so.
