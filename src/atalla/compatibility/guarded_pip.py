"""pip, with source builds refused. Run as ``python -m atalla.compatibility.guarded_pip <pip arguments>``.

``--only-binary=:all:`` covers index requirements only: a wheel that declares a direct-URL dependency still makes pip prepare that
source tree, which runs its build backend even under ``--dry-run`` (atalla#10). That one step is replaced by a refusal. A pip without
the step is refused too, so planning fails closed instead of running unguarded.
"""

from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    from pip._internal.cli.main import main as pip_main
    from pip._internal.distributions.sdist import SourceDistribution
    from pip._internal.exceptions import InstallationError

    if not callable(getattr(SourceDistribution, "prepare_distribution_metadata", None)):
        print("ERROR: atalla: this pip cannot be guarded against source builds", file=sys.stderr)
        return 1

    def refuse(self, *args, **kwargs):
        raise InstallationError(f"atalla refused a source build (no compatible wheel): {self.req.name}")

    SourceDistribution.prepare_distribution_metadata = refuse
    return pip_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
