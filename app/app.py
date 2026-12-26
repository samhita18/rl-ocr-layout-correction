"""Streamlit dashboard: upload a paper (PDF) and compare Raw OCR / Heuristic / RL agent / RL + text correction.
Run:  streamlit run app.py
"""
import io, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
import streamlit as st
import pipeline as P

st.set_page_config(page_title="RL Post-OCR Layout Correction", layout="wide")
st.title("RL-based Post-OCR Layout & Text Correction")
st.caption("Upload a paper (PDF) → Tesseract boxes → Raw OCR vs fixed heuristic rules vs RL agent (GAT + PPO) vs RL agent + text correction")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Inputs")
    pkl_path = st.text_input("Trained agent (.pkl)", "rl_ocr_agent.pkl")
    pdf_file = st.file_uploader("Paper (PDF)", type=["pdf"])
    psm = st.selectbox("Tesseract page segmentation", [6, 3, 4, 11],
                       format_func=lambda v: {6: "6 - single block (stress test: glues columns)", 3: "3 - automatic (Tesseract's own columns)",
                                              4: "4 - single column of variable sizes", 11: "11 - sparse text"}[v])
    dpi = st.slider("Render DPI", 100, 250, 150, 25)

@st.cache_resource
def get_agent(path):
    return P.load_agent_pkl(path)

try:
    model, payload = get_agent(pkl_path)
except Exception as e:
    st.error(f"Could not load '{pkl_path}': {e}"); st.stop()

tab_cmp, tab_layout, tab_text, tab_bench, tab_about = st.tabs(["Comparison", "Layouts", "Extracted text", "Benchmark (synthetic test set)", "About / limits"])

# ------------------------------------------------------------------ benchmark tab (always available)
with tab_bench:
    bm = payload.get("benchmark")
    if bm is None: st.info("This .pkl has no stored benchmark.")
    else:
        st.write("Held-out **synthetic** pages with known ground truth (" + str(payload.get("notes", "")) + ").")
        st.dataframe(bm.round(3).style.background_gradient(cmap="RdYlGn_r", subset=["CER", "WER"]).background_gradient(cmap="RdYlGn", subset=["ROA", "LBA"]))
        fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
        for ax, m in zip(axs, ["CER", "WER", "ROA", "LBA"]):
            ax.bar(range(len(bm)), bm[m], color=["#9e9e9e", "#ffb74d", "#7e57c2", "#26a69a"]); ax.set_xticks(range(len(bm)))
            ax.set_xticklabels(["Raw", "Heur.", "RL", "RL+txt"], fontsize=8); ax.set_title(m + (" ↓" if m in ("CER", "WER") else " ↑"))
            for k, v in enumerate(bm[m]): ax.text(k, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        plt.tight_layout(); st.pyplot(fig)

with tab_about:
    st.markdown("""
**What the numbers on an uploaded paper mean**
* The agent was trained only on *synthetic* pages. How well it transfers to real papers is **not proven** by the benchmark tab.
* A real paper has **no ground truth** here, so **ROA and LBA cannot be computed**. If the PDF has an embedded text layer, CER/WER are computed against that text as a **proxy reference** (it can contain its own errors, e.g. math symbols, ligatures, reading order); scanned PDFs have no reference, so only box counts and the visual/text outputs are shown.
* "Text correction" uses a lexicon built **from the uploaded document itself** (words seen ≥2 times with high OCR confidence), applied to low-confidence words only.
* Tesseract mode 6 deliberately glues columns (a stress test); mode 3 lets Tesseract handle columns itself and is usually already good on clean papers.
""")

if pdf_file is None:
    for t in (tab_cmp, tab_layout, tab_text):
        with t: st.info("Upload a PDF in the sidebar to start.")
    st.stop()

# ------------------------------------------------------------------ run
pdf_bytes = pdf_file.getvalue()
try:
    _, _, n_pages = P.render_pdf_page(pdf_bytes, 0, 50)
except Exception as e:
    st.error(f"Could not read the PDF: {e}"); st.stop()
with st.sidebar:
    page_no = st.number_input("Page", 1, n_pages, 1) - 1
    st.caption(f"{n_pages} page(s)")

@st.cache_data(show_spinner=False)
def run_page(pdf_bytes, page_no, dpi, psm, _model_id):
    img, ref, _ = P.render_pdf_page(pdf_bytes, page_no, dpi)
    res = P.compare_methods(img, model, psm=psm, reference_text=ref)
    return img, ref, res

with st.spinner("Running OCR and the four pipelines…"):
    try:
        img, ref, res = run_page(pdf_bytes, int(page_no), dpi, psm, id(model))
    except Exception as e:
        st.error(f"OCR failed - is Tesseract installed? ({e})"); st.stop()
if res is None:
    st.warning("Tesseract found no text on this page."); st.stop()

# ------------------------------------------------------------------ comparison tab
with tab_cmp:
    c1, c2, c3 = st.columns(3)
    c1.metric("Tesseract line boxes", res["n_ocr_boxes"]); c2.metric("Words", res["n_words"])
    c3.metric("Reference text (PDF text layer)", "available" if res["has_reference"] else "none (scanned?)")
    tbl = P.metrics_table(res)
    st.subheader("Comparison of the four methods")
    if res["has_reference"]:
        st.dataframe(tbl.style.format({"CER": "{:.3f}", "WER": "{:.3f}", "blocks": "{:.0f}"}).background_gradient(cmap="RdYlGn_r", subset=["CER", "WER"]))
        fig, axs = plt.subplots(1, 3, figsize=(14, 3.2)); cols = ["#9e9e9e", "#ffb74d", "#7e57c2", "#26a69a"]
        for ax, m in zip(axs, ["CER", "WER", "blocks"]):
            ax.bar(range(len(tbl)), tbl[m], color=cols); ax.set_xticks(range(len(tbl))); ax.set_xticklabels(["Raw", "Heuristic", "RL", "RL+text"], fontsize=8)
            ax.set_title(m + (" vs PDF text layer (lower = better)" if m != "blocks" else " (number of output blocks)"), fontsize=9)
            for k, v in enumerate(tbl[m]): ax.text(k, v, f"{v:.3f}" if m != "blocks" else f"{int(v)}", ha="center", va="bottom", fontsize=8)
        plt.tight_layout(); st.pyplot(fig)
        st.caption("CER/WER are against the PDF's own text layer (a proxy, whitespace-normalised). ROA and LBA need ground-truth layout and are only available on the synthetic benchmark.")
    else:
        st.dataframe(tbl); st.caption("No embedded text layer → no CER/WER. Compare the layouts and the text visually.")
    st.download_button("Download table (CSV)", tbl.to_csv().encode(), "comparison.csv")

# ------------------------------------------------------------------ layouts tab
def draw(ax, nodes, s, title):
    ax.imshow(img.convert("L"), cmap="gray", alpha=0.35); cmap = plt.get_cmap("tab20")
    for k, nd in enumerate(nodes):
        ax.add_patch(mpatches.Rectangle((nd.x0 / s, nd.y0 / s), nd.w / s, nd.h / s, fc=cmap(k % 20), alpha=0.35, ec=cmap(k % 20), lw=0.8))
    c = np.array([((n.x0 + n.x1) / 2 / s, (n.y0 + n.y1) / 2 / s) for n in nodes])
    ax.plot(c[:, 0], c[:, 1], "-", color="crimson", lw=0.8, alpha=0.8)
    for k, nd in enumerate(nodes): ax.text(nd.x0 / s, nd.y0 / s, str(k + 1), fontsize=6, color="navy", va="bottom")
    ax.set_title(f"{title}\n{len(nodes)} blocks", fontsize=9); ax.axis("off")

with tab_layout:
    st.write("Numbers = reading order, red line = reading path, one colour per block.")
    fig, axs = plt.subplots(1, 3, figsize=(17, 8))
    for ax, name in zip(axs, ["Raw OCR", "Fixed heuristic rules", "RL agent (GAT + PPO)"]):
        draw(ax, res["methods"][name]["nodes"], res["scale"], name)
    plt.tight_layout(); st.pyplot(fig)
    st.caption("'RL agent + text correction' has the same layout as 'RL agent'; it only changes low-confidence words.")

# ------------------------------------------------------------------ text tab
with tab_text:
    cols = st.columns(4)
    for col, name in zip(cols, P.METHODS):
        with col:
            st.markdown(f"**{name}**"); st.text_area(name, res["methods"][name]["text"], height=520, label_visibility="collapsed")
            st.download_button("Download .txt", res["methods"][name]["text"].encode(), name.split(" (")[0].replace(" ", "_") + ".txt", key=name)
    if res["has_reference"]:
        with st.expander("Reference: PDF text layer"): st.write(ref[:6000])
