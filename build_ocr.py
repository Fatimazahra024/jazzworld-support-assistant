"""
One-off script: runs OCR on data/tariff_table.png and saves the extracted table to
data/ocr_tariff_rows.json. The deployed app reads that JSON, so the app itself does not need the OCR library.

Run it only if the tariff image changes:
    pip install rapidocr onnxruntime
    python build_ocr.py
"""
import json
from pathlib import Path

from rapidocr import RapidOCR

IMAGE = Path("data/tariff_table.png")
OUTPUT = Path("data/ocr_tariff_rows.json")


def group_into_rows(result, y_tolerance=20):
    """Group OCR text boxes into table rows (by vertical position), ordered left to right."""
    items = []
    for box, text in zip(result.boxes, result.txts):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append({"text": text, "x": min(xs), "y": sum(ys) / len(ys)})
    items.sort(key=lambda i: i["y"])

    rows = []
    for item in items:
        if rows and abs(rows[-1]["y"] - item["y"]) <= y_tolerance:
            rows[-1]["items"].append(item)
        else:
            rows.append({"y": item["y"], "items": [item]})
    return [[i["text"] for i in sorted(r["items"], key=lambda i: i["x"])] for r in rows]


engine = RapidOCR(params={"Global.log_level": "error"})
rows = group_into_rows(engine(str(IMAGE)))

header = next(r for r in rows if r[0].lower().startswith("bundle code"))
data_rows = [r for r in rows if r[0].startswith("RB-") and len(r) == len(header)]
footnote = rows[-1][0]

OUTPUT.write_text(
    json.dumps({"image": IMAGE.name, "header": header, "rows": data_rows, "footnote": footnote}, indent=2),
    encoding="utf-8",
)
print("Saved", OUTPUT)
print("Header:", header)
for r in data_rows:
    print(r)
