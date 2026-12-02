from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
from reportlab.pdfgen import canvas

work = Path(sys.argv[1])
annotations = json.loads((work / "OmniDocBench-v16.json").read_text(encoding="utf-8"))
by_name = {Path(page["page_info"]["image_path"]).name: page for page in annotations}
images = sorted((work / "omni/demo_data/omnidocbench_demo/images").glob("*.jpg"))
assert len(images) == 18
mixed = work / "mixed-corpus.pdf"
repeated = work / "mixed-corpus-x3.pdf"

def write(pdf, pages):
    doc = canvas.Canvas(str(pdf), invariant=True)
    for jpg in pages:
        with Image.open(jpg) as img:
            width, height = [n * 72 / 200 for n in img.size]
        doc.setPageSize((width, height))
        doc.drawImage(str(jpg), 0, 0, width, height)
        doc.showPage()
    doc.save()

write(mixed, images)
write(repeated, images * 3)
selected = [by_name[img.name] for img in images]
(work / "ground-truth.json").write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
receipt = {
    "pages": [
        {"image": img.name, "sha256": hashlib.sha256(img.read_bytes()).hexdigest(),
         "category": by_name[img.name]["page_info"]["page_attribute"]["data_source"]}
        for img in images
    ],
    "combined_pdf_sha256": hashlib.sha256(mixed.read_bytes()).hexdigest(),
    "repeated_pdf_sha256": hashlib.sha256(repeated.read_bytes()).hexdigest(),
    "annotation_categories": dict(Counter(b["category_type"] for p in selected for b in p["layout_dets"])),
}
(work / "corpus.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
print("Corpus distribution", Counter(p["category"] for p in receipt["pages"]))
