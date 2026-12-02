import json
from pathlib import Path
import sys

from mineru.render.markdown import render_markdown
from mineru.parser.base import ParseResult

work = Path(sys.argv[1])
run = work / "runs" / sys.argv[2]
pred = run / (sys.argv[2] + "-markdown")
pred.mkdir(exist_ok=True)
doc = ParseResult.from_json((run / "middle.json").read_text(encoding="utf-8")).middle_json
receipt = json.loads((work / "corpus.json").read_text(encoding="utf-8"))
assert len(doc.pages) == len(receipt["pages"])
for page, fixture in zip(doc.pages, receipt["pages"], strict=True):
    data = doc.model_copy(update={"pages": [page]})
    (pred / Path(fixture["image"]).with_suffix(".md")).write_text(render_markdown(data), encoding="utf-8")
print(f"Rendered {len(doc.pages)} Markdown files in {pred}")
