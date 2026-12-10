"""Run one pipeline in its own process so it can be stopped."""

import json
import sys

from ..core import executor


def main() -> None:
    request = json.load(sys.stdin)
    try:
        result = executor.execute(request["spec"], request["workspace"])
    except Exception as error:  # report any failure to the parent
        result = {"error": str(error)}
    sys.stdout.write(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
