"""Write schemas/contracts.json from atalla.contracts. ``--check`` fails (exit 1) when the committed file differs: this is the CI gate."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atalla import contracts  # noqa: E402

target = ROOT / "schemas" / "contracts.json"
text = contracts.render()
if "--check" in sys.argv:
    if not target.exists() or target.read_text() != text:
        print("schemas/contracts.json is out of date: run python scripts/generate_contracts.py and commit the result")
        raise SystemExit(1)
    print(f"contracts ok sha256={contracts.digest()}")
else:
    target.write_text(text)
    print(f"wrote {target.relative_to(ROOT)} sha256={contracts.digest()}")
