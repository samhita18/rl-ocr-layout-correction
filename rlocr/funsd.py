"""Real scanned pages: FUNSD (199 scanned forms with ground-truth text blocks).

Pipeline per form: page image -> real Tesseract OCR (line boxes) -> each OCR word is assigned to the
ground-truth FUNSD entity (text block) it falls in -> a `Doc` the agent and the metrics understand.

FUNSD has no reading-order annotation, so on these pages we report block metrics only:
  LBA      - layout block accuracy (a predicted box counts only if it is exactly one ground-truth block)
  pair F1  - word-pair F1 of "same box" vs "same ground-truth block" (partial credit)

    python -m rlocr.funsd prepare           # OCR all forms once -> data/funsd_ocr.json
"""
import io, json, os, sys
import numpy as np

from .core import Doc, Word, score_lba, score_pair_f1

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
URL = "https://huggingface.co/datasets/jinho8345/funsd/resolve/main/data/{}.parquet"
FILES = dict(train="train-00000-of-00001-bb5ba9b092cb1a6c", test="test-00000-of-00001-5e46f07ee2d54a10")


def download():
    import urllib.request
    os.makedirs(DATA, exist_ok=True)
    for split, f in FILES.items():
        dst = os.path.join(DATA, f"funsd_{split}.parquet")
        if not os.path.exists(dst):
            print("downloading FUNSD", split); urllib.request.urlretrieve(URL.format(f), dst)


def tesseract_lines(img, psm=3):
    """Real Tesseract output grouped into its own line boxes: list of [(text, x0, y0, x1, y1, conf), ...]."""
    import pytesseract
    d = pytesseract.image_to_data(img, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    lines = {}
    for k in range(len(d["text"])):
        t = d["text"][k].strip()
        if not t or float(d["conf"][k]) < 0:
            continue
        key = (d["block_num"][k], d["par_num"][k], d["line_num"][k])
        x0, y0 = d["left"][k], d["top"][k]
        lines.setdefault(key, []).append((t, x0, y0, x0 + d["width"][k], y0 + d["height"][k], float(d["conf"][k]) / 100))
    return [sorted(v, key=lambda w: w[1]) for _, v in sorted(lines.items())]


def prepare():
    """OCR every form once and store OCR lines + ground-truth entities (cached, ~2 min)."""
    import pandas as pd
    from PIL import Image
    download()
    out = os.path.join(DATA, "funsd_ocr.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    for split in ("train", "test"):
        df = pd.read_parquet(os.path.join(DATA, f"funsd_{split}.parquet"))
        for _, r in df.iterrows():
            key = f"{split}/{r['filename']}"
            if key in res:
                continue
            img = Image.open(io.BytesIO(r["img"]["bytes"])).convert("L")
            ents = []
            for words, lab in zip(r["words"], r["labels"]):
                ws = [(str(w["text"]), *map(float, w["box"])) for w in words if str(w["text"]).strip()]
                if ws:
                    ents.append(dict(label=str(lab), words=ws))
            res[key] = dict(W=img.width, H=img.height, ocr=tesseract_lines(img), entities=ents)
        json.dump(res, open(out, "w"))
        print(split, "done", sum(k.startswith(split) for k in res), "forms", flush=True)
    return res


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def to_doc(form):
    """OCR lines + FUNSD entities -> Doc. Each OCR word goes to the entity whose annotated word box overlaps
    it most (fallback: nearest entity word). Ground-truth blocks are ordered top-to-bottom, left-to-right
    (FUNSD has no reading order), so only block metrics are meaningful on these pages."""
    gw = [(e_i, w[1:]) for e_i, e in enumerate(form["entities"]) for w in e["words"]]
    gb = np.array([b for _, b in gw], float); ge = np.array([e for e, _ in gw])
    cx, cy = (gb[:, 0] + gb[:, 2]) / 2, (gb[:, 1] + gb[:, 3]) / 2
    fids, boxes, allw = {}, [], []
    for li, line in enumerate(form["ocr"]):
        ws = []
        for (t, x0, y0, x1, y1, c) in line:
            ious = [_iou((x0, y0, x1, y1), b) for b in gb]
            j = int(np.argmax(ious))
            if ious[j] <= 0:
                j = int(np.argmin((cx - (x0 + x1) / 2) ** 2 + (cy - (y0 + y1) / 2) ** 2))
            ent = int(ge[j])
            fid = fids.setdefault((li, ent), len(fids))
            ws.append(Word(t, x0, y0, x1, y1, float(c), fid, ent))
        if ws:
            boxes.append(ws); allw += ws
    used = sorted({w.block for w in allw})
    tops = {e: min((w.y0, w.x0) for w in allw if w.block == e) for e in used}
    order = sorted(used, key=lambda e: (round(tops[e][0] / 10), tops[e][1]))
    remap = {e: i for i, e in enumerate(order)}
    for w in allw:
        w.block = remap[w.block]
    K = len(order)
    block_frags = [frozenset(w.frag for w in allw if w.block == b) for b in range(K)]
    block_nwords = [sum(1 for w in allw if w.block == b) for b in range(K)]
    gt_text = "\n".join(" ".join(w.text for w in sorted([w for w in allw if w.block == b], key=lambda w: (round(w.y0 / 8), w.x0)))
                        for b in range(K))
    return Doc(ocr_words=boxes, gt_text=gt_text, n_blocks=K, block_nwords=block_nwords, block_frags=block_frags,
               frag_key={fs: i for i, fs in enumerate(block_frags)}, W=float(form["W"]), H=float(form["H"]),
               layout="funsd")


def load_docs(split, max_boxes=None):
    forms = json.load(open(os.path.join(DATA, "funsd_ocr.json")))
    docs = [to_doc(f) for k, f in sorted(forms.items()) if k.startswith(split)]
    return [d for d in docs if max_boxes is None or len(d.ocr_words) <= max_boxes]


def block_scores(nodes, doc):
    return dict(LBA=score_lba(nodes, doc), pairF1=score_pair_f1(nodes, doc))


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
