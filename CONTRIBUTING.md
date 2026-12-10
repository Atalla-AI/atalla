# Contributing

    scripts/dev.sh install      # dependencies into ./.deps, no system changes
    scripts/dev.sh -m pytest

* Keep GPU imports inside functions; `import atalla` must never load one.
* A new operation needs a params model, an executor method and a test.
* After changing models run `atalla schema export schemas`.
* Do not add benchmark or GPU claims without recorded evidence.
