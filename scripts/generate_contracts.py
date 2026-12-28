"""Write schemas/contracts.json and schemas/runtime-openapi.json from atalla.contracts. ``--check`` fails (exit 1) when a committed file differs: this is the CI gate."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atalla import contracts  # noqa: E402

targets = {ROOT / "schemas" / "contracts.json": contracts.render(), ROOT / "schemas" / "runtime-openapi.json": contracts.render_openapi()}
if "--check" in sys.argv:
    stale = [t.name for t, text in targets.items() if not t.exists() or t.read_text() != text]
    if stale:
        print(f"{', '.join(stale)} out of date: run python scripts/generate_contracts.py and commit the result")
        raise SystemExit(1)
    print(f"contracts ok sha256={contracts.digest()}")
else:
    for target, text in targets.items():
        target.write_text(text)
        print(f"wrote {target.relative_to(ROOT)}")
    print(f"contracts sha256={contracts.digest()}")
