"""Copy shared/kit.js between the <kit> markers of every piece: python3 tools/sync_kit.py"""
import pathlib, re

root = pathlib.Path(__file__).resolve().parent.parent
kit = (root / "shared/kit.js").read_text().rstrip()
for page in sorted(root.glob("*/index.html")):
    old = page.read_text()
    new, n = re.subn(r"(// <kit>[^\n]*\n).*?(// </kit>)", lambda m: m[1] + kit + "\n" + m[2], old, flags=re.S)
    if n and new != old:
        page.write_text(new)
    print(page.parent.name, "no markers" if not n else "updated" if new != old else "up to date")
