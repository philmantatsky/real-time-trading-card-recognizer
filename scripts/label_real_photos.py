"""Build a labeling sheet for a real-photo accuracy benchmark.

Runs every saved real crop through the recognition service and writes an HTML
review sheet: crop on the left, the model's top-3 (with reference art) on the
right. A human confirms or corrects each row; the confirmed labels become
labels.csv, the ground truth for scripts/bench_real_photos.py.

The model must NOT be trusted to label its own benchmark -- that is circular.
It only PROPOSES; the human disposes.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2                                          # noqa: E402
from cardreader import config                       # noqa: E402
from cardreader.catalog import fetch                # noqa: E402
from cardreader.recognize.client import RemoteRecognizer  # noqa: E402

OUT_DIR = config.CAPTURES_DIR / "labeling"


def main() -> int:
    cards = fetch.load_catalog()
    rec = RemoteRecognizer(cards)
    if not rec.connect():
        print("recognition service unreachable - start it in WSL first")
        return 1

    crops = sorted(
        list(config.CAPTURES_DIR.glob("crop_*.png"))
        + list(config.CAPTURES_DIR.glob("card_*.png"))
        + list(config.CAPTURES_DIR.glob("dx_*.png"))
        + list((config.CAPTURES_DIR / "web_scans").glob("*_crop.png"))
    )
    print(f"{len(crops)} crops to review")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, html = [], []
    for path in crops:
        img = cv2.imread(str(path))
        if img is None:
            continue
        results = rec.identify(img, top_k=3)
        top = results[0] if results else None
        rows.append({
            "file": path.name,
            "proposed_id": top.card["id"] if top else "",
            "proposed_name": top.card["name"] if top else "",
            "score": f"{top.score:.4f}" if top else "",
            "true_id": top.card["id"] if top else "",   # human edits this column
        })
        guesses = "".join(
            f"<td><img src='{m.card.get('image_small') or ''}' height=140>"
            f"<br>{m.card['name']}<br>{m.card['id']} · {m.score:.3f}</td>"
            for m in (results or [])
        )
        rel = path.relative_to(config.CAPTURES_DIR).as_posix()
        html.append(f"<tr><td><b>{path.name}</b><br>"
                    f"<img src='../{rel}' height=200></td>{guesses}</tr>")

    with (OUT_DIR / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (OUT_DIR / "review.html").write_text(
        "<meta charset=utf-8><title>Label review</title>"
        "<style>body{font-family:monospace;background:#111;color:#eee}"
        "td{padding:8px;border-bottom:1px solid #333;text-align:center}</style>"
        "<h2>Crop vs model's top-3. Fix true_id in labels.csv where the "
        "first guess is wrong; delete rows that are not real cards.</h2>"
        "<table>" + "".join(html) + "</table>", encoding="utf-8")

    print(f"wrote {OUT_DIR / 'review.html'}")
    print(f"wrote {OUT_DIR / 'labels.csv'} ({len(rows)} rows)")
    rec.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
