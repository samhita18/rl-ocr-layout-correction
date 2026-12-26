"""rl_ocr_core.py - model, environment and baselines extracted from the notebook (auto-generated)."""
import os, re, io, math, time, json, zlib, random, copy, warnings
from dataclasses import dataclass, field, replace
from collections import Counter
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from rapidfuzz.distance import Levenshtein as _Lev
from rapidfuzz import process as _rf_process
warnings.filterwarnings("ignore")
CFG = dict(nmax=48, knn=4, hid=64, heads=4)

# ---------------------------------------------------------------------------
# Text metrics: CER and WER   (the layout metrics ROA / LBA come after the data structures)
# ---------------------------------------------------------------------------
def cer(pred: str, gt: str) -> float:
    # Character Error Rate = edit distance / #reference characters.
    return _Lev.distance(pred, gt) / max(1, len(gt))

def wer(pred: str, gt: str) -> float:
    # Word Error Rate = word-level edit distance / #reference words.
    p, g = pred.split(), gt.split()
    return _Lev.distance(p, g) / max(1, len(g))

# ---------------------------------------------------------------------------
# Vocabulary + word / node data structures
# ---------------------------------------------------------------------------
VOCAB = '''
analysis algorithm approach architecture attention accuracy adaptive agent alignment annotation baseline benchmark
boundary candidate character classifier cluster coherent column compute confidence context correction coverage
dataset decision detection diagram document dynamic efficient embedding engine entity environment error evaluation
extraction feature filter framework function generalize gradient graph heuristic hierarchy image improve indexing
inference input interface iteration language layout learning lexicon library linear margin matrix memory method
metric model module network neural noise normalize object observation operator optimize output paragraph parameter
pattern pipeline policy position prediction probability process quality query ranking recognition recovery reduce
region reinforcement relation representation resolution retrieval reward robust sample scanning segment semantic
sequence similarity simulation spatial stability statistic structure supervised system table technique template
testing threshold token training transform tuning update validation variable vector visual weight window
page line text word block title header footer caption figure index search answer record report result study
system value search total small large first second third early later often rarely always simple complex strong weak
clear noisy sparse dense final local global shared hidden stable robust direct partial common general specific
reading order merge split reorder retain agent state action policy reward graph node edge layout correct
'''.split()
VOCAB = sorted(set(VOCAB))
VOCAB_SET = set(VOCAB)

@dataclass
class Word:
    text: str                 # text as returned by the OCR engine (may contain OCR noise)
    x0: float; y0: float; x1: float; y1: float
    conf: float               # OCR confidence in [0, 1]
    frag: int = -1            # ground-truth text-line id   (only used for rewards / metrics)
    block: int = -1           # ground-truth block id (= its rank in the true reading order)

class Node:
    # One OCR bounding box = one node of the spatial graph. Immutable: edit actions build new Nodes.
    def __init__(self, words, sort=False):
        ws = sorted(words, key=lambda w: w.x0) if sort else list(words)
        self.words = ws
        self.x0 = min(w.x0 for w in ws); self.y0 = min(w.y0 for w in ws)
        self.x1 = max(w.x1 for w in ws); self.y1 = max(w.y1 for w in ws)
        self.n = len(ws)
        self.fh = float(np.median([w.y1 - w.y0 for w in ws]))      # font height
        self.conf = float(np.mean([w.conf for w in ws]))
        self.single_row = (self.y1 - self.y0) <= 1.6 * self.fh      # one text row (candidate for Split)
        gaps = [ws[k + 1].x0 - ws[k].x1 for k in range(self.n - 1)] if self.single_row else []
        self.max_gap = max(gaps) if gaps else 0.0
        self.gap_idx = int(np.argmax(gaps)) if gaps else -1
        self.frags = frozenset(w.frag for w in ws)
        self.bc = Counter(w.block for w in ws)                      # words per ground-truth block
        self.ret = False                                            # "retained" flag (set by RETAIN)
        self._text = {}; self._emb = None
    @property
    def w(self): return self.x1 - self.x0
    @property
    def h(self): return self.y1 - self.y0

_LEX_CACHE = {}
def lexicon_fix(tok: str) -> str:
    # Replace an (assumed noisy) token by the closest vocabulary word if it is within edit distance 2.
    m = re.match(r"^([A-Za-z0-9]+)([.,;:!?\-]*)$", tok)
    if not m: return tok
    core, tail = m.groups()
    if core.isdigit() or len(core) < 3: return tok
    low = core.lower()
    if low in VOCAB_SET: return tok
    if low not in _LEX_CACHE:
        r = _rf_process.extractOne(low, VOCAB, scorer=_Lev.distance, score_cutoff=2)
        _LEX_CACHE[low] = r[0] if r else None
    best = _LEX_CACHE[low]
    if best is None: return tok
    if core[0].isupper(): best = best.capitalize()
    return best + tail

def assemble_text(words, lex=False) -> str:
    # words -> string. Joins hyphen-broken words across lines; optionally applies lexicon correction
    # to low-confidence words (text-correction step).
    toks = []                                               # [text, conf, prev_word]
    for w in words:
        if toks and toks[-1][0].endswith("-") and len(toks[-1][0]) > 1 \
                and w.text[:1].islower() and w.y0 >= toks[-1][2].y1 - 1:
            toks[-1] = [toks[-1][0][:-1] + w.text, min(toks[-1][1], w.conf), w]
        else:
            toks.append([w.text, w.conf, w])
    out = []
    for t, c, _ in toks:
        out.append(lexicon_fix(t) if (lex and c < 0.8) else t)
    return " ".join(out)

def render_nodes(nodes, lex=False) -> str:
    # The page text = node texts in the current reading order, one per line.
    return "\n".join(assemble_text(n.words, lex) for n in nodes)

def text_embedding(text: str, dim: int = 16) -> np.ndarray:
    # Light-weight text embedding: hashed character tri-grams (L2 normalised).
    # (Drop-in replaceable by a sentence-transformer embedding if desired.)
    v = np.zeros(dim, np.float32)
    t = "^" + text.lower() + "$"
    for k in range(len(t) - 2):
        v[zlib.crc32(t[k:k + 3].encode()) % dim] += 1.0
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v

# ---------------------------------------------------------------------------
# Synthetic page generator (ground truth + OCR-style damage)
# ---------------------------------------------------------------------------
W_PAGE, H_PAGE = 800.0, 1100.0
LAYOUTS = ["single", "two_col", "single_table", "two_col_table"]
CONFUSE = {"l": "1", "i": "l", "o": "0", "e": "c", "a": "o", "s": "5", "t": "f", "u": "v", "h": "b", "m": "rn", "n": "ri"}

@dataclass
class Doc:
    ocr_words: list            # list[list[Word]]  initial OCR boxes in the (wrong) OCR reading order
    gt_text: str               # ground-truth page text (blocks joined by '\n', in reading order)
    n_blocks: int
    block_nwords: list         # words per GT block
    block_frags: list          # frozenset of text-line ids per GT block
    frag_key: dict             # frozenset(text-line ids) -> block id
    W: float = W_PAGE; H: float = H_PAGE
    layout: str = ""
    has_gt: bool = True
    gt_words: list = field(default_factory=list)       # clean words (for rendering / demos)
    figures: list = field(default_factory=list)        # figure rectangles (for plots)

def _wrap(tokens, maxc, rng, hyph_p):
    # Greedy word wrap with optional end-of-line hyphenation of long words.
    lines, cur, curlen, toks = [], [], 0, list(tokens)
    while toks:
        w = toks.pop(0)
        add = len(w) + (1 if cur else 0)
        if curlen + add <= maxc:
            cur.append(w); curlen += add; continue
        room = maxc - curlen - (1 if cur else 0)
        if cur and len(w) >= 8 and room >= 4 and rng.random() < hyph_p:
            k = min(room - 1, len(w) - 3)
            if k >= 3:
                cur.append(w[:k] + "-"); lines.append(cur); cur, curlen = [], 0
                toks.insert(0, w[k:]); continue
        if cur: lines.append(cur)
        cur, curlen = [w], len(w)
    if cur: lines.append(cur)
    return lines

def _sentence(rng, lo=7, hi=13):
    n = int(rng.integers(lo, hi + 1))
    ws = [VOCAB[j] for j in rng.integers(0, len(VOCAB), n)]
    ws[0] = ws[0].capitalize()
    if n > 6 and rng.random() < 0.3: ws[int(rng.integers(2, n - 2))] += ","
    ws[-1] += "."
    return ws

def _corrupt(tok, rng):
    idx = [k for k, ch in enumerate(tok) if ch.lower() in CONFUSE and ch.isalpha()]
    if not idx: return tok
    k = idx[int(rng.integers(0, len(idx)))]
    return tok[:k] + CONFUSE[tok[k].lower()] + tok[k + 1:]

def gen_doc(rng, layout=None) -> Doc:
    W, H, cw, fh, P, M, GAP = W_PAGE, H_PAGE, 8.0, 16.0, 24.0, 60.0, 44.0
    layout = layout or str(rng.choice(LAYOUTS, p=[0.2, 0.35, 0.2, 0.25]))
    two = layout.startswith("two"); has_table = layout.endswith("table")
    noise = rng.uniform(0.02, 0.12)                 # per-word corruption probability
    p_glue = rng.uniform(0.2, 1.0)                  # P(two column lines are glued into one box)
    p_tglue = rng.uniform(0.3, 1.0)                 # P(a table row is glued into one box)
    ordered_ok = two and rng.random() < 0.25        # OCR already read column-by-column (easy page)
    if ordered_ok: p_glue = 0.0
    hyph_p = rng.uniform(0.0, 0.4)
    blocks = []                                     # ground-truth blocks, in reading order

    # ---- title (may wrap onto two lines) --------------------------------------------------
    ttl = [VOCAB[j].capitalize() for j in rng.integers(0, len(VOCAB), int(rng.integers(4, 9)))]
    tl = _wrap(ttl, 26 if rng.random() < 0.5 else 52, rng, 0.0)
    lines = []
    for k, tk in enumerate(tl):
        s = " ".join(tk)
        lines.append(dict(tokens=tk, x=(W - len(s) * 13) / 2, y=40 + k * 36, cw=13.0, fh=26.0, row=None, col=None))
    blocks.append(dict(kind="title", lines=lines, orig=ttl))
    body_y0 = 40 + len(tl) * 36 + 50

    # ---- body: one or two columns of paragraphs (+ optional figure gap with caption) -----
    ncol = 2 if two else 1
    colw = (W - 2 * M - (ncol - 1) * GAP) / ncol
    maxc = int(colw // cw)
    target = int(rng.integers(9, 14)) if two else int(rng.integers(12, 19))
    fig_col0 = rng.random() < 0.5
    figures, col_end, fig_no = [], [], 1
    for c in range(ncol):
        r, first_par, x = 0, True, M + c * (colw + GAP)
        while True:
            sents = sum([_sentence(rng) for _ in range(int(rng.integers(2, 4)))], [])
            ln = _wrap(sents, maxc, rng, hyph_p)
            if r + len(ln) > target:
                if first_par:
                    sents = _sentence(rng); ln = _wrap(sents, maxc, rng, hyph_p)
                else:
                    break
            lines = [dict(tokens=t, x=x, y=body_y0 + (r + k) * P, cw=cw, fh=fh, row=r + k, col=c) for k, t in enumerate(ln)]
            blocks.append(dict(kind="para", lines=lines, orig=sents))
            r += len(ln) + 1
            if first_par and c == 0 and fig_col0:
                figures.append((x, body_y0 + r * P - 6, colw, 4 * P - 8)); r += 4
                cap, tot = ["Figure", f"{fig_no}:"], 9
                for j in rng.integers(0, len(VOCAB), 4):
                    if tot + 1 + len(VOCAB[j]) <= maxc: cap.append(VOCAB[j]); tot += 1 + len(VOCAB[j])
                cap[-1] = cap[-1] + "." if len(cap) > 2 else cap[-1]
                blocks.append(dict(kind="caption", lines=[dict(tokens=cap, x=x, y=body_y0 + r * P, cw=cw, fh=fh, row=r, col=c)], orig=cap))
                r += 2; fig_no += 1
            first_par = False
            if r >= target: break
        col_end.append(r)

    # ---- optional table (3 columns, header + body rows); every cell is its own GT block --
    if has_table:
        r0 = max(col_end) + 1
        heads = list(rng.choice(["Model", "Method", "Score", "Recall", "Metric", "Value", "Size", "Time"], 3, replace=False))
        nrow = int(rng.integers(3, 6)); tw = (W - 2 * M) / 3
        for rr in range(nrow):
            for c in range(3):
                if rr == 0: tk = [heads[c]]
                elif c == 0: tk = [VOCAB[int(rng.integers(0, len(VOCAB)))].capitalize()]
                else: tk = [f"{rng.uniform(0, 1):.2f}"] if rng.random() < 0.6 else [f"{int(rng.integers(10, 99))}.{int(rng.integers(0, 9))}"]
                blocks.append(dict(kind="cell", lines=[dict(tokens=tk, x=M + c * tw, y=body_y0 + (r0 + rr) * P, cw=cw, fh=fh, row=r0 + rr, col=("t", c))], orig=tk))

    # ---- turn blocks into Word objects (clean + noisy) ---------------------------------
    frag_words, frag_meta, gt_words, fid = {}, {}, [], 0
    for bid, blk in enumerate(blocks):
        for ln in blk["lines"]:
            x, ws = ln["x"], []
            for tok in ln["tokens"]:
                x1 = x + len(tok) * ln["cw"]
                clean = Word(tok, x, ln["y"], x1, ln["y"] + ln["fh"], 0.99, fid, bid)
                bad = (rng.random() < noise) and not tok.replace(".", "").isdigit()
                txt = _corrupt(tok, rng) if bad else tok
                if bad: conf = rng.uniform(0.35, 0.8) if rng.random() < 0.85 else rng.uniform(0.9, 0.99)
                else:   conf = rng.uniform(0.88, 0.995) if rng.random() < 0.95 else rng.uniform(0.5, 0.8)
                ws.append(Word(txt, x, ln["y"], x1, ln["y"] + ln["fh"], float(conf), fid, bid))
                gt_words.append(clean)
                x += (len(tok) + 1) * ln["cw"]
            frag_words[fid] = ws; frag_meta[fid] = ln; fid += 1

    # ---- OCR boxes: one per text line, with glued columns / table rows ----------------
    boxes, used = [], set()
    by_row = {}
    for f, m in frag_meta.items():
        if m["row"] is not None: by_row.setdefault(m["row"], []).append(f)
    for row, fs in sorted(by_row.items()):
        cols = [f for f in fs if isinstance(frag_meta[f]["col"], int)]
        tcell = [f for f in fs if isinstance(frag_meta[f]["col"], tuple)]
        if len(cols) == 2 and rng.random() < p_glue:
            boxes.append(frag_words[cols[0]] + frag_words[cols[1]]); used.update(cols)
        if len(tcell) == 3 and rng.random() < p_tglue:
            boxes.append(sum([frag_words[f] for f in sorted(tcell, key=lambda f: frag_meta[f]["col"][1])], [])); used.update(tcell)
    for f in range(fid):
        if f not in used: boxes.append(frag_words[f])
    if ordered_ok:      # engine returned perfect column-wise order: keep GT order (boxes are unglued here)
        boxes.sort(key=lambda b: b[0].frag)
    else:               # classic failure: sort by (row, x) -> reads across the columns
        boxes.sort(key=lambda b: (round(min(w.y0 for w in b) / 12.0), min(w.x0 for w in b)))
    for k in range(len(boxes) - 1):                  # a few random neighbour swaps
        if rng.random() < 0.03: boxes[k], boxes[k + 1] = boxes[k + 1], boxes[k]

    # ---- ground-truth bookkeeping ---------------------------------------------------------
    block_frags, block_nwords = [], []
    for bid, blk in enumerate(blocks):
        fs = frozenset(f for f, ws in frag_words.items() if ws[0].block == bid)
        block_frags.append(fs); block_nwords.append(sum(len(frag_words[f]) for f in fs))
    gt_text = "\n".join(" ".join(b["orig"]) for b in blocks)
    return Doc(ocr_words=boxes, gt_text=gt_text, n_blocks=len(blocks), block_nwords=block_nwords,
               block_frags=block_frags, frag_key={fs: i for i, fs in enumerate(block_frags)},
               layout=layout, gt_words=gt_words, figures=figures)

# ---------------------------------------------------------------------------
# Layout scoring (used for rewards AND for the final ROA / LBA metrics)
# ---------------------------------------------------------------------------
def score_pair_f1(nodes, doc) -> float:
    # Dense shaping score: word-pair F1 of "same node" vs "same ground-truth block".
    same_total = sum(n * (n - 1) // 2 for n in doc.block_nwords)
    tp = pairs = 0
    for nd in nodes:
        pairs += nd.n * (nd.n - 1) // 2
        tp += sum(c * (c - 1) // 2 for c in nd.bc.values())
    prec = tp / pairs if pairs else 1.0
    rec = tp / same_total if same_total else 1.0
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

def node_matches_block(nd, doc):
    # returns block id if this node is *exactly* one ground-truth block, else -1
    b = doc.frag_key.get(nd.frags, -1)
    if b < 0: return -1
    return b if nd.n >= 0.7 * doc.block_nwords[b] and nd.n <= 1.3 * doc.block_nwords[b] + 1 else -1

def score_lba(nodes, doc) -> float:
    # Layout Block Accuracy = F1(predicted blocks, ground-truth blocks), exact-match based.
    matched = {node_matches_block(nd, doc) for nd in nodes} - {-1}
    tp = sum(1 for nd in nodes if node_matches_block(nd, doc) >= 0)
    prec = tp / max(1, len(nodes)); rec = len(matched) / max(1, doc.n_blocks)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

def score_roa(nodes, doc) -> float:
    # Reading Order Accuracy = concordance of GT block pairs; a block's position = first node containing it.
    pos = np.full(doc.n_blocks, np.inf)
    for k, nd in enumerate(nodes):
        for b in nd.bc:
            if 0 <= b < doc.n_blocks and k < pos[b]: pos[b] = k
    pos[np.isinf(pos)] = len(nodes) + 1
    iu = np.triu_indices(doc.n_blocks, 1)
    a, b = pos[iu[0]], pos[iu[1]]
    return float(((a < b) + 0.5 * (a == b)).mean()) if len(a) else 1.0

def evaluate_nodes(nodes, doc, lex=False) -> dict:
    # All four project metrics for one page.
    pred = render_nodes(nodes, lex)
    return dict(CER=cer(pred, doc.gt_text), WER=wer(pred, doc.gt_text),
                ROA=score_roa(nodes, doc), LBA=score_lba(nodes, doc))

# ---------------------------------------------------------------------------
# Geometry helpers shared by the environment and the heuristic baseline
# ---------------------------------------------------------------------------
def geometry(nodes):
    # Pairwise geometry: x-overlap ratio, below / above neighbour of every node.
    N = len(nodes)
    x0 = np.array([n.x0 for n in nodes]); x1 = np.array([n.x1 for n in nodes])
    y0 = np.array([n.y0 for n in nodes]); y1 = np.array([n.y1 for n in nodes])
    fh = np.array([n.fh for n in nodes])
    ov = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    minw = np.minimum((x1 - x0)[:, None], (x1 - x0)[None, :]).clip(1e-6)
    ovr = ov / minw                                              # horizontal overlap ratio
    dy = y0[None, :] - y1[:, None]                               # [i, j] = how far j starts below i ends
    cand = (ovr >= 0.5) & (dy > -0.35 * fh[:, None]) & ~np.eye(N, dtype=bool)
    dyc = np.where(cand, dy, np.inf)
    below = np.where(np.isfinite(dyc.min(1)), dyc.argmin(1), -1)
    above = np.where(np.isfinite(dyc.min(0)), dyc.argmin(0), -1)
    return dict(x0=x0, x1=x1, y0=y0, y1=y1, fh=fh, ovr=ovr, dy=dy, below=below, above=above)

def merge_nodes(upper, lower):
    return Node(upper.words + lower.words)

def split_node(nd):
    # split a single-row node at its widest horizontal gap
    k = nd.gap_idx + 1
    return Node(nd.words[:k]), Node(nd.words[k:])

NODE_FEATURES = 16 + 32   # 32 geometric / lexical cues + 16-dim hashed text embedding

# ---------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------
ACTIONS = ["RETAIN", "MERGE", "SPLIT", "REORDER"]
A_RETAIN, A_MERGE, A_SPLIT, A_REORDER = range(4)

# reward constants (slide 8: intermediate penalties + terminal reward)
R_STEP, R_INVALID, R_ILLOGICAL = -0.01, -0.20, -0.20
R_RETAIN_OK, R_RETAIN_BAD = 0.05, -0.20
ALPHA_POT, TERMINAL_SCALE = 4.0, 3.0

class LayoutEnv:
    # Sequential layout editor.  Action = (node index, action type) encoded as idx * 4 + type.
    #   RETAIN  : freeze the node (it is judged final)
    #   MERGE   : merge the node with the box directly below it (same column)  -> fixes broken lines
    #   SPLIT   : split a single-row node at its widest horizontal gap          -> fixes glued columns / cells
    #   REORDER : swap the node with its successor in the reading order         -> fixes the reading sequence
    def __init__(self, nmax=CFG["nmax"], knn=CFG["knn"], seed=0):
        self.nmax, self.knn = nmax, knn
        self.rng = np.random.default_rng(seed)
        self.doc, self.nodes = None, []
        self.obs_dim = NODE_FEATURES

    # ---------------- bookkeeping -----------------------------------------------------
    def reset(self, doc=None):
        self.doc = doc if doc is not None else gen_doc(self.rng)
        self.nodes = [Node(list(b)) for b in self.doc.ocr_words]
        self.t, self.max_steps = 0, 3 * len(self.nodes) + 30
        self.ep_return = 0.0
        self.phi = self._phi()
        self._refresh()
        return self.observe()

    def _phi(self):
        # potential function = quality of the current layout (needs ground truth)
        if not self.doc.has_gt: return 0.0
        return 0.5 * score_pair_f1(self.nodes, self.doc) + 0.5 * score_roa(self.nodes, self.doc)

    def _refresh(self):
        self.geo = geometry(self.nodes)

    # ---------------- observation = spatial graph ---------------------------------------
    def observe(self):
        nodes, N, g, doc = self.nodes, len(self.nodes), self.geo, self.doc
        Wp, Hp = doc.W, doc.H
        feats = np.zeros((self.nmax, NODE_FEATURES), np.float32)
        # fill = width relative to the widest overlapping box (last line of a paragraph is short)
        wid = g["x1"] - g["x0"]
        fill = np.array([wid[i] / max(wid[g["ovr"][i] >= 0.5].max(), 1e-6) for i in range(N)])
        below, above = g["below"], g["above"]
        for i, nd in enumerate(nodes):
            b, a = int(below[i]), int(above[i])
            nxt, prv = (i + 1 if i + 1 < N else -1), (i - 1 if i > 0 else -1)
            txt = assemble_text(nd.words)
            last, first = txt[-1:], txt[:1]
            f = [nd.x0 / Wp, nd.y0 / Hp, nd.x1 / Wp, nd.y1 / Hp, nd.w / Wp, nd.h / Hp, nd.fh / 30.0, nd.conf,
                 min(nd.n, 20) / 20.0, min(nd.max_gap / Wp * 10, 1.0), float(nd.single_row),
                 float(last in ".?!:"), float(last == "-"), float(first.isupper()),
                 sum(ch.isdigit() for ch in txt) / max(1, len(txt)),
                 float(nd.ret), i / max(1, N), float(i == N - 1),
                 float(b >= 0),
                 min(max(g["dy"][i, b], -1), 100) / 100.0 if b >= 0 else 1.0,
                 g["ovr"][i, b] if b >= 0 else 0.0,
                 (nodes[b].x0 - nd.x0) / Wp if b >= 0 else 0.0,
                 float(assemble_text(nodes[b].words)[:1].isupper()) if b >= 0 else 0.0,
                 float(b >= 0 and b == nxt),
                 float(a >= 0), float(a >= 0 and a == prv),
                 float(nxt >= 0 and above[nxt] >= 0 and above[nxt] != i),
                 ((nodes[nxt].y0 - nd.y1) / Hp if nxt >= 0 else 0.0), ((nodes[nxt].x0 - nd.x0) / Wp if nxt >= 0 else 0.0),
                 ((nd.y0 - nodes[prv].y1) / Hp if prv >= 0 else 0.0), ((nd.x0 - nodes[prv].x0) / Wp if prv >= 0 else 0.0)]
            if nd._emb is None: nd._emb = text_embedding(txt)        # cached text embedding
            feats[i, :31] = f
            feats[i, 31] = fill[i]
            feats[i, 32:] = nd._emb
        # edges: K-nearest neighbours of box centres + reading-order links + above/below links + self loops
        adj = np.zeros((self.nmax, self.nmax), bool)
        cx, cy = (g["x0"] + g["x1"]) / 2 / Wp, (g["y0"] + g["y1"]) / 2 / Hp
        d = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2
        np.fill_diagonal(d, np.inf)
        for i in range(N):
            for j in np.argsort(d[i])[: self.knn]:
                if np.isfinite(d[i, j]): adj[i, j] = adj[j, i] = True
            if i + 1 < N: adj[i, i + 1] = adj[i + 1, i] = True
            if below[i] >= 0: adj[i, below[i]] = adj[below[i], i] = True
        adj[np.arange(self.nmax), np.arange(self.nmax)] = True
        nmask = np.zeros(self.nmax, bool); nmask[:N] = True
        return dict(feats=feats, adj=adj, nmask=nmask, amask=self.action_mask())

    def action_mask(self):
        # structurally possible actions (semantically illogical ones are allowed but penalised)
        N, m = len(self.nodes), np.zeros((self.nmax, 4), bool)
        for i, nd in enumerate(self.nodes):
            if nd.ret: continue
            m[i, A_RETAIN] = True
            m[i, A_MERGE] = self.geo["below"][i] >= 0
            m[i, A_SPLIT] = nd.single_row and nd.n >= 2 and N < self.nmax
            m[i, A_REORDER] = i < N - 1
        return m.reshape(-1)

    # ---------------- transition ----------------------------------------------------------
    def step(self, action):
        nodes, doc = self.nodes, self.doc
        i, a = divmod(int(action), 4)
        r, illogical, changed = R_STEP, False, False
        if i >= len(nodes) or not self.action_mask()[i * 4 + a]:
            r += R_INVALID                                           # impossible action: no state change
        elif a == A_RETAIN:
            nd = nodes[i]; nd.ret = True
            if doc.has_gt: r += R_RETAIN_OK if node_matches_block(nd, doc) >= 0 else R_RETAIN_BAD
        elif a == A_MERGE:
            j = int(self.geo["below"][i])
            if nodes[j].ret:                                         # cannot merge into a frozen box
                r += R_INVALID
            else:
                if doc.has_gt and not (set(nodes[i].bc) == set(nodes[j].bc) and len(nodes[i].bc) == 1):
                    illogical = True                                 # merges text from different blocks
                new = merge_nodes(nodes[i], nodes[j]); p = min(i, j)
                nodes[p] = new; del nodes[max(i, j)]; changed = True
        elif a == A_SPLIT:
            L, R = split_node(nodes[i])
            if doc.has_gt and (set(L.bc) & set(R.bc)):
                illogical = True                                     # cuts through a single block / text line
            nodes[i] = L; nodes.insert(i + 1, R); changed = True
        elif a == A_REORDER:
            nodes[i], nodes[i + 1] = nodes[i + 1], nodes[i]; changed = True
        if illogical: r += R_ILLOGICAL
        self.t += 1
        done = all(n.ret for n in nodes) or self.t >= self.max_steps
        if changed: self._refresh()
        info = {}
        if doc.has_gt:
            phi = self._phi(); r += ALPHA_POT * (phi - self.phi); self.phi = phi
            if done:                                                 # terminal reward vs ground truth
                m = evaluate_nodes(nodes, doc)
                score = 0.25 * m["LBA"] + 0.25 * m["ROA"] + 0.25 * (1 - min(m["CER"], 1)) + 0.25 * (1 - min(m["WER"], 1))
                r += TERMINAL_SCALE * score; info = dict(m, score=score)
        self.ep_return += r
        obs = self.observe() if not done else None
        return obs, float(r), done, info

# ---------------------------------------------------------------------------
# Baseline 1: fixed heuristic rules (hand-designed thresholds, no learning)
# ---------------------------------------------------------------------------
def heuristic_layout(doc):
    nodes = [Node(list(b)) for b in doc.ocr_words]
    # rule 1: split any one-row box that contains a gap wider than 36 px
    done = False
    while not done:
        done = True
        for i, nd in enumerate(nodes):
            if nd.single_row and nd.n >= 2 and nd.max_gap > 36:
                L, R = split_node(nd); nodes[i] = L; nodes.insert(i + 1, R); done = False; break
    # rule 2: merge a line into the one below if the vertical gap is small, edges aligned, no sentence end
    done = False
    while not done:
        done = True
        g = geometry(nodes)
        for i, nd in enumerate(nodes):
            j = int(g["below"][i])
            if j < 0: continue
            m = nodes[j]
            aligned = abs(m.x0 - nd.x0) <= 12 or abs((m.x0 + m.x1) / 2 - (nd.x0 + nd.x1) / 2) <= 12
            last = assemble_text(nd.words)[-1:]
            if (m.y0 - nd.y1) <= 10 and aligned and last not in ".?!:" and nd.w > 0.25 * doc.W and m.w > 0.1 * doc.W:
                nodes[min(i, j)] = merge_nodes(nd, m); del nodes[max(i, j)]; done = False; break
    # rule 3: reading order = top-to-bottom, then left-to-right
    nodes.sort(key=lambda n: (round(n.y0 / 12.0), n.x0))
    return nodes

def raw_layout(doc):
    return [Node(list(b)) for b in doc.ocr_words]

# ---------------------------------------------------------------------------
# GAT actor-critic
# ---------------------------------------------------------------------------
class GATLayer(nn.Module):
    # Multi-head graph attention (Velickovic et al.), dense version for small padded graphs.
    def __init__(self, din, dout, heads):
        super().__init__()
        self.h, self.d = heads, dout
        self.W = nn.Linear(din, heads * dout, bias=False)
        self.a_src = nn.Parameter(torch.empty(1, 1, heads, dout)); self.a_dst = nn.Parameter(torch.empty(1, 1, heads, dout))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
    def forward(self, x, adj):                                   # x: B,N,din   adj: B,N,N (bool)
        B, N, _ = x.shape
        Wx = self.W(x).view(B, N, self.h, self.d)
        es = (Wx * self.a_src).sum(-1); ed = (Wx * self.a_dst).sum(-1)       # B,N,H
        e = F.leaky_relu(es.unsqueeze(2) + ed.unsqueeze(1), 0.2)               # B,N(i),N(j),H
        e = e.masked_fill(~adj.unsqueeze(-1), -1e9)
        att = torch.softmax(e, dim=2)
        return torch.einsum("bijh,bjhd->bihd", att, Wx).reshape(B, N, self.h * self.d)

class ActorCritic(nn.Module):
    def __init__(self, fin=NODE_FEATURES, hid=CFG["hid"], heads=CFG["heads"], n_act=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(fin, hid), nn.ELU())
        self.g1, self.g2 = GATLayer(hid, hid // heads, heads), GATLayer(hid, hid // heads, heads)
        self.n1, self.n2 = nn.LayerNorm(hid), nn.LayerNorm(hid)
        self.actor = nn.Sequential(nn.Linear(2 * hid, hid), nn.ELU(), nn.Linear(hid, n_act))
        self.critic = nn.Sequential(nn.Linear(2 * hid, hid), nn.ELU(), nn.Linear(hid, 1))
        nn.init.orthogonal_(self.actor[-1].weight, 0.01); nn.init.zeros_(self.actor[-1].bias)
    def forward(self, feats, adj, nmask, amask):
        B, N, _ = feats.shape
        h = self.inp(feats)
        h = h + F.elu(self.g1(self.n1(h), adj))
        h = h + F.elu(self.g2(self.n2(h), adj))
        m = nmask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~nmask.unsqueeze(-1), -1e9).max(1).values
        logits = self.actor(torch.cat([h, mean.unsqueeze(1).expand(-1, N, -1)], -1)).reshape(B, N * 4)
        logits = logits.masked_fill(~amask, -1e9)
        value = self.critic(torch.cat([mean, mx], -1)).squeeze(-1)
        return logits, value

def to_tensors(obs_list):
    return (torch.from_numpy(np.stack([o["feats"] for o in obs_list])),
            torch.from_numpy(np.stack([o["adj"] for o in obs_list])),
            torch.from_numpy(np.stack([o["nmask"] for o in obs_list])),
            torch.from_numpy(np.stack([o["amask"] for o in obs_list])))

def oracle_action(env):
    nodes, g, N = env.nodes, env.geo, len(env.nodes)
    for i, nd in enumerate(nodes):                                   # 1) split glued boxes
        if nd.ret or not (nd.single_row and nd.n >= 2) or N >= env.nmax: continue
        if len(nd.bc) > 1:
            L, R = split_node(nd)
            if not (set(L.bc) & set(R.bc)): return i * 4 + A_SPLIT
    for i, nd in enumerate(nodes):                                   # 2) merge lines of the same block
        j = int(g["below"][i])
        if j >= 0 and not nd.ret and not nodes[j].ret and len(nd.bc) == 1 and set(nd.bc) == set(nodes[j].bc):
            return i * 4 + A_MERGE
    keys = [min(nd.bc) for nd in nodes]                              # 3) fix reading order
    for i in range(N - 1):
        if keys[i] > keys[i + 1] and not nodes[i].ret: return i * 4 + A_REORDER
    for i, nd in enumerate(nodes):                                   # 4) freeze what is done
        if not nd.ret: return i * 4 + A_RETAIN
    return 0

@torch.no_grad()
def run_policy(doc, model=None, mode="greedy", seed=0, return_actions=False):
    env = LayoutEnv(nmax=max(CFG["nmax"], len(doc.ocr_words) + 16), seed=seed); obs = env.reset(doc); rng = np.random.default_rng(seed)   # (the GAT is size-agnostic, so nmax can grow)
    counts = Counter(); done = False
    while not done:
        if mode == "random":
            valid = np.flatnonzero(obs["amask"]); a = int(rng.choice(valid))
        elif mode == "oracle":
            a = oracle_action(env)
        else:
            f, ad, nm, am = to_tensors([obs])
            logits, _ = model(f, ad, nm, am)
            a = int(logits.argmax(-1)) if mode == "greedy" else int(torch.distributions.Categorical(logits=logits).sample())
        counts[ACTIONS[a % 4]] += 1
        obs, _, done, _ = env.step(a)
    return (env.nodes, counts) if return_actions else env.nodes

def doc_from_layout_annotations(ocr_lines, gt_boxes, W, H, gt_text=None):
    # ocr_lines: list of lines, each a list of (text, x0, y0, x1, y1, conf)
    # gt_boxes : list of (x0, y0, x1, y1), one per ground-truth block, IN READING ORDER
    gb = np.array(gt_boxes, float)
    def block_of(cx, cy):
        inside = np.flatnonzero((gb[:, 0] <= cx) & (cx <= gb[:, 2]) & (gb[:, 1] <= cy) & (cy <= gb[:, 3]))
        if len(inside): return int(inside[np.argmin((gb[inside, 2] - gb[inside, 0]) * (gb[inside, 3] - gb[inside, 1]))])
        d = np.maximum(0, np.maximum(gb[:, 0] - cx, cx - gb[:, 2])) ** 2 + np.maximum(0, np.maximum(gb[:, 1] - cy, cy - gb[:, 3])) ** 2
        return int(np.argmin(d))
    fids, boxes, wl = {}, [], []
    for li, line in enumerate(ocr_lines):
        ws = []
        for (t, x0, y0, x1, y1, c) in line:
            b = block_of((x0 + x1) / 2, (y0 + y1) / 2)
            fid = fids.setdefault((li, b), len(fids))                 # a text line cut by a block boundary = 2 fragments
            ws.append(Word(t, x0, y0, x1, y1, float(c), fid, b))
        boxes.append(ws); wl += ws
    used = sorted({w.block for w in wl}); remap = {b: i for i, b in enumerate(used)}
    for w in wl: w.block = remap[w.block]
    K = len(used)
    block_frags = [frozenset(w.frag for w in wl if w.block == b) for b in range(K)]
    block_nwords = [sum(1 for w in wl if w.block == b) for b in range(K)]
    if gt_text is None:                                               # "silver" text: OCR words grouped by GT block
        gt_text = "\n".join(" ".join(w.text for w in sorted([w for w in wl if w.block == b], key=lambda w: (round(w.y0 / 8), w.x0))) for b in range(K))
    return Doc(ocr_words=boxes, gt_text=gt_text, n_blocks=K, block_nwords=block_nwords, block_frags=block_frags,
               frag_key={fs: i for i, fs in enumerate(block_frags)}, W=W, H=H, layout="annotated")

# ---------------------------------------------------------------------------
# (b) Render a page to an image, OCR it with Tesseract, convert to line boxes
# ---------------------------------------------------------------------------
def render_page_image(doc):
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib.font_manager as fm
    font_path = fm.findfont("DejaVu Sans Mono"); fonts = {}
    img = Image.new("L", (int(doc.W), int(doc.H)), 255); dr = ImageDraw.Draw(img)
    for (x, y, w, h) in doc.figures: dr.rectangle([x, y, x + w, y + h], outline=120, fill=225)
    for w in doc.gt_words:
        size = round((w.x1 - w.x0) / max(len(w.text), 1) / 0.602, 1)
        if size not in fonts: fonts[size] = ImageFont.truetype(font_path, size)
        dr.text((w.x0, w.y0), w.text, font=fonts[size], fill=0)
    return img

def tesseract_lines(img, psm=6, scale=2):
    import pytesseract
    from PIL import Image
    big = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    d = pytesseract.image_to_data(big, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    lines = {}
    for k in range(len(d["text"])):
        t = d["text"][k].strip()
        if not t or float(d["conf"][k]) < 0: continue
        key = (d["block_num"][k], d["par_num"][k], d["line_num"][k])
        x0, y0 = d["left"][k] / scale, d["top"][k] / scale
        lines.setdefault(key, []).append((t, x0, y0, x0 + d["width"][k] / scale, y0 + d["height"][k] / scale, float(d["conf"][k]) / 100))
    return [sorted(v, key=lambda w: w[1]) for k, v in sorted(lines.items())]

def correct_page(ocr_lines, W, H, model, text_correction=True):
    # PLUG-AND-PLAY WRAPPER: any OCR engine's lines -> corrected page text.
    # ocr_lines: list of boxes; each box = list of (text, x0, y0, x1, y1, conf).
    boxes = [[Word(t, x0, y0, x1, y1, c) for (t, x0, y0, x1, y1, c) in line] for line in ocr_lines]
    doc = Doc(ocr_words=boxes, gt_text="", n_blocks=0, block_nwords=[], block_frags=[], frag_key={}, W=W, H=H, has_gt=False)
    nodes = run_policy(doc, model)
    return render_nodes(nodes, lex=text_correction), nodes

