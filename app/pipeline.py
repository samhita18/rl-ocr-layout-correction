"""pipeline.py - PDF page -> Tesseract boxes -> four methods (Raw / Heuristic / RL / RL + text correction)."""
import io, pickle, re
from collections import Counter
import numpy as np, pandas as pd, torch
from PIL import Image
import rl_ocr_core as core

METHODS = ["Raw OCR", "Fixed heuristic rules", "RL agent (GAT + PPO)", "RL agent + text correction"]

# ---------------------------------------------------------------- the .pkl file
def save_agent_pkl(path, model, benchmark=None, per_layout=None, notes=""):
    """Save everything the dashboard needs into ONE pickle file."""
    payload = dict(format_version=1, state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                   cfg=dict(core.CFG), node_features=core.NODE_FEATURES, benchmark=benchmark, per_layout=per_layout, notes=notes)
    with open(path, "wb") as f: pickle.dump(payload, f)

def load_agent_pkl(path_or_file):
    payload = pickle.load(open(path_or_file, "rb")) if isinstance(path_or_file, str) else pickle.load(path_or_file)
    model = core.ActorCritic(fin=payload["node_features"], hid=payload["cfg"]["hid"], heads=payload["cfg"]["heads"])
    model.load_state_dict(payload["state_dict"]); model.eval()
    return model, payload

# ---------------------------------------------------------------- PDF / OCR
def render_pdf_page(pdf_bytes, page_no=0, dpi=150):
    import fitz
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    n_pages = len(doc); page = doc[page_no]
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    ref = re.sub(r"\s+", " ", page.get_text("text")).strip()          # embedded text layer (digital PDFs only)
    return img, ref, n_pages

def tesseract_boxes(img, psm=6, min_conf=0):
    """-> list of lines, each a list of (text, x0, y0, x1, y1, conf in [0,1]) in image pixels."""
    import pytesseract
    d = pytesseract.image_to_data(img, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    lines = {}
    for k in range(len(d["text"])):
        t = d["text"][k].strip()
        if not t or float(d["conf"][k]) < min_conf: continue
        key = (d["block_num"][k], d["par_num"][k], d["line_num"][k])
        x0, y0 = d["left"][k], d["top"][k]
        lines.setdefault(key, []).append((t, x0, y0, x0 + d["width"][k], y0 + d["height"][k], max(float(d["conf"][k]), 0) / 100))
    return [sorted(v, key=lambda w: w[1]) for _, v in sorted(lines.items())]

# ---------------------------------------------------------------- lexicon built from the uploaded document itself
def set_document_lexicon(lines, min_count=2, min_conf=0.9):
    cnt = Counter()
    for ln in lines:
        for (t, *_, c) in ln:
            if c >= min_conf and re.fullmatch(r"[A-Za-z]{4,}", t): cnt[t.lower()] += 1
    vocab = sorted(w for w, n in cnt.items() if n >= min_count)
    core.VOCAB, core.VOCAB_SET = vocab, set(vocab); core._LEX_CACHE.clear()
    return len(vocab)

def _norm(s): return re.sub(r"\s+", " ", s).strip()

# ---------------------------------------------------------------- the whole comparison for one page
def compare_methods(img, model, psm=6, reference_text="", target_font_px=16.0, progress=None):
    lines = tesseract_boxes(img, psm=psm)
    if not lines: return None
    hs = [w[4] - w[2] if False else (w[4] - w[2]) for ln in lines for w in ln]
    s = target_font_px / max(float(np.median([h for h in hs if h > 0])), 1.0)          # match the training scale
    scaled = [[(t, x0 * s, y0 * s, x1 * s, y1 * s, c) for (t, x0, y0, x1, y1, c) in ln] for ln in lines]
    W, H = img.width * s, img.height * s
    boxes = [[core.Word(t, x0, y0, x1, y1, c) for (t, x0, y0, x1, y1, c) in ln] for ln in scaled]
    doc = core.Doc(ocr_words=boxes, gt_text="", n_blocks=0, block_nwords=[], block_frags=[], frag_key={}, W=W, H=H, has_gt=False)
    n_vocab = set_document_lexicon(lines)
    layouts = {}
    if progress: progress(0.1, "raw OCR")
    layouts["Raw OCR"] = (core.raw_layout(doc), False)
    if progress: progress(0.3, "heuristic rules")
    layouts["Fixed heuristic rules"] = (core.heuristic_layout(doc), False)
    if progress: progress(0.5, "RL agent")
    nodes_rl = core.run_policy(doc, model)
    layouts["RL agent (GAT + PPO)"] = (nodes_rl, False)
    layouts["RL agent + text correction"] = (nodes_rl, True)
    out = dict(lines=lines, scale=s, n_ocr_boxes=len(lines), n_words=sum(len(l) for l in lines), lexicon_size=n_vocab, methods={})
    ref = _norm(reference_text)
    for name in METHODS:
        nodes, lex = layouts[name]
        text = core.render_nodes(nodes, lex=lex)
        row = dict(blocks=len(nodes))
        if ref:
            row["CER"] = core.cer(_norm(text), ref); row["WER"] = core.wer(_norm(text), ref)
        out["methods"][name] = dict(nodes=nodes, text=text, metrics=row)
    # reading-order agreement between methods: fraction of word pairs in the same relative order (vs RL agent)
    out["has_reference"] = bool(ref)
    return out

def metrics_table(result):
    return pd.DataFrame({k: v["metrics"] for k, v in result["methods"].items()}).T
