"""Paper to Ledger: story-driven presentation dashboard + live phone demo.
Run from the project folder:  streamlit run app/app.py --server.address 0.0.0.0"""
import os, re, json, sqlite3, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
from p2l.paths import RESULTS, CONFIGS, DATA, PROC
from p2l import cost
from p2l.calibrate import cp_upper

st.set_page_config(page_title="Paper to Ledger", page_icon="🧾", layout="wide")
EV, EVD, N_TEST = RESULTS / "eval", RESULTS / "evidence", 461
TRUST = json.load(open(CONFIGS / "trust.json")); DIAL5 = float(TRUST["dials"]["D"]["5%"])
NAVY, TEAL, GREEN, RED, AMBER, GREY = "#12355b", "#0f766e", "#15803d", "#b91c1c", "#b45309", "#94a3b8"
px.defaults.template = "plotly_white"; px.defaults.color_discrete_sequence = [NAVY, TEAL, AMBER, RED, GREEN, GREY]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown {font-family: 'Inter', sans-serif;}
.block-container {padding-top: 1.6rem; max-width: 1250px;}
#MainMenu, footer {visibility: hidden;}
.kicker {color:#0f766e; font-weight:700; letter-spacing:.09em; text-transform:uppercase; font-size:.78rem;}
.h1 {font-size:2.1rem; font-weight:800; color:#12355b; line-height:1.15; margin:.15rem 0 .35rem;}
.lead {font-size:1.08rem; color:#334155; margin-bottom:1.1rem; max-width:62rem;}
.card {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:.95rem 1.1rem; box-shadow:0 1px 3px rgba(15,23,42,.06); height:100%;}
.kv {font-size:1.9rem; font-weight:800; color:#12355b; line-height:1.1;}
.kl {color:#334155; font-size:.92rem; margin-top:.25rem;}
.src {display:inline-block; margin-top:.55rem; font-size:.7rem; color:#475569; background:#f1f5f9; border-radius:999px; padding:.12rem .55rem;}
.good {color:#15803d !important;} .bad {color:#b91c1c !important;} .warn {color:#b45309 !important;}
.quote {font-size:1.35rem; font-weight:700; color:#12355b; border-left:5px solid #0f766e; padding:.35rem 1rem; margin:1.1rem 0;}
.pill {display:inline-block; background:#e0f2f1; color:#0f766e; font-weight:600; border-radius:999px; padding:.1rem .6rem; font-size:.8rem; margin-right:.3rem;}
</style>""", unsafe_allow_html=True)

# ---------------- helpers ----------------
def csv(path, **k): return pd.read_csv(path, **k)
def jload(path): return json.load(open(path))
def chapter(n, title, lead):
    st.markdown(f'<div class="kicker">{n}</div><div class="h1">{title}</div><div class="lead">{lead}</div>', unsafe_allow_html=True)
def kpi(col, value, label, source, tone=""):
    col.markdown(f'<div class="card"><div class="kv {tone}">{value}</div><div class="kl">{label}</div><span class="src">📎 {source}</span></div>', unsafe_allow_html=True)
def quote(text): st.markdown(f'<div class="quote">{text}</div>', unsafe_allow_html=True)
def hood(md):
    with st.expander("🔧 Under the hood (technical detail)"): st.markdown(md)
def nearest(df, dial): return df.iloc[(df.dial - dial).abs().argmin()]

@st.cache_data
def dial_table(): return csv(RESULTS / "cost_vs_dial_test.csv")
@st.cache_data
def ext_table():
    e = csv(RESULTS / "final_test_extraction.csv", index_col=0)
    ci = e["doc acc 95% CI"].str.replace("%", "").str.split("–", expand=True).astype(float) / 100
    e["lo"], e["hi"] = ci[0], ci[1]
    return e
@st.cache_data
def docs_cached():
    from p2l.prep import load_docs
    return load_docs()

ROWNAME = {"0 Baseline: regex + Tesseract (brief)": "Today: keyword rules on a basic scanner",
           "1 Regex + docTR OCR (CNN+RNN)": "Keyword rules on our AI text reader",
           "2 BiLSTM-CRF (RNN)": "Second-opinion model (RNN)",
           "3 BiLSTM-CRF + vendor master": "Second-opinion model + supplier list",
           "4 LayoutLMv3 (transformer DNN)": "Document model (deep neural network)",
           "5 LayoutLMv3 + vendor master": "Document model + supplier list",
           "Ceiling: true tags on docTR words": "Best possible with this reading quality"}
FIELD = {"vendor_name": "Supplier", "invoice_date": "Date", "total": "Total", "subtotal": "Subtotal", "total_tax": "Tax"}
CHECKNAME = {"mandatory_present": "Required fields present", "total_reconciles": "Subtotal + tax = total",
             "lines_sum_match": "Line items add up", "qty_x_price": "Qty × price = amount", "total_ge_items": "Total ≥ any single line",
             "date_sane": "Date is sensible", "total_positive": "Total > 0", "gstin_valid": "GSTIN checksum (Indian bills)"}

def posting_rows():
    p = csv(RESULTS / "final_test_posting.csv", index_col=0); rows = []
    nm = {"A": "Today's keyword rules", "B": "Second-opinion model alone", "C": "Document model alone", "D": "Our pipeline (both models must agree)"}
    for sysn, r in p.iterrows():
        for ceil in p.columns:
            m = re.match(r"([\d.]+)% touchless \((\d+)/(\d+) wrong = ([\d.]+)%, ≤([\d.]+)%\)", str(r[ceil]))
            if not m: continue
            c = float(re.findall(r"\d+", ceil)[0]) / 100
            rows.append({"system": nm[sysn[0]], "agreed error ceiling": f"{c:.0%}", "posted with no touch": float(m[1]) / 100,
                         "errors among posted": float(m[4]) / 100, "within ceiling?": "✅ yes" if float(m[4]) / 100 <= c else "❌ no"})
    return pd.DataFrame(rows)

def man_cost(a=None): return cost.per_invoice(a or cost.load(), 0, 0, 0, 0)["total"]

# ---------------- chapters ----------------
def c0_title():
    st.markdown('<div class="kicker">AAIML term project · Group 6 · IIM Visakhapatnam</div>', unsafe_allow_html=True)
    st.markdown('<div class="h1" style="font-size:2.8rem">🧾 Paper to Ledger</div>', unsafe_allow_html=True)
    st.markdown('<div class="lead" style="font-size:1.3rem">Reading bills and receipts of any layout, and posting them to the books <b>automatically, only when it is safe</b>.</div>', unsafe_allow_html=True)
    e = ext_table(); base, ours = e.iloc[0], e.loc["5 LayoutLMv3 + vendor master"]
    r = nearest(dial_table(), DIAL5); best = dial_table()["Rs/invoice"].min(); man = man_cost()
    k = st.columns(4)
    kpi(k[0], f"{base['doc accuracy']:.0%} → {ours['doc accuracy']:.0%}", "bills with every key field right (today's rules → our pipeline)", "locked test · 461 bills · notebook 10")
    kpi(k[1], f"0% → {ours['line-item F1']:.0%}", "line items captured (F1 score)", "locked test · 100 itemised bills · nb 10")
    kpi(k[2], f"{r.touchless:.0%}", f"posted with no human touch, with {r.err_posted:.1%} errors, under a 5% ceiling", "locked test · nb 10–11")
    kpi(k[3], f"₹{man:.0f} → ₹{best:.0f}", f"cost per bill vs manual keying ({best / man - 1:.0%})", "cost model · nb 11 · assumptions stated")
    st.write("")
    st.markdown("**The story:** why it matters in India → why it is hard → why today's approach fails → our idea → how it works → "
                "results on bills it has never seen → economics → live demo → governance")

def c1_why():
    chapter("Chapter 1 · Why it matters", "India still runs on paper bills, and keying them is slow, costly and error-prone",
            "GST has digitised large businesses, but most suppliers are small and their bills arrive as paper, photos or PDFs.")
    ext = jload(EVD / "external_sources.json"); a = cost.load(); man = man_cost(a)
    k = st.columns(3)
    kpi(k[0], "~1.70 crore", "GST-registered businesses; 3,053 crore invoice uploads processed so far", "PIB, Ministry of Finance (Sept 2026)")
    kpi(k[1], "10 crore+", "MSMEs on the Udyam portals, ~99% of them micro enterprises", "PIB, Ministry of MSME (Oct 2026)")
    kpi(k[2], "Only > ₹5 cr", "turnover for which B2B e-invoicing is mandatory; below that, paper/PDF bills persist", "Lok Sabha answer, Ministry of Finance")
    st.write("")
    k = st.columns(3)
    kpi(k[0], f"₹{man:.0f}", "to key one bill manually (≈4 min of an AP executive + 1% keying errors)", "our cost model · AmbitionBox salaries")
    kpi(k[1], "~₹39", "of AP labour per bill in India (all AP tasks), an independent cross-check", "APQC 12,000 bills/FTE/yr × Indian salary")
    kpi(k[2], f"₹{man * a['invoices_per_month'] / 1e5:.1f} lakh / month", f"keying cost for a firm handling {a['invoices_per_month']:,} bills a month", "our cost model · nb 11")
    quote("Global benchmark: the best AP teams process a bill at roughly ¼ the cost of the average. Automation of capture is the first lever.")
    st.caption("Ardent Partners 2025 (US-centric, fully loaded, entire AP process): average ~₹890 vs best-in-class ~₹265 per invoice. "
               "Not comparable with our capture-only ₹ figures; shown for the size of the gap.")
    with st.expander("📚 Sources"):
        for s in ext:
            if s["group"] in ("India", "India (derived)", "Global"): st.markdown(f"- {s['claim']} — [{s['source']}]({s['url']})")

def c2_hard():
    chapter("Chapter 2 · Why it is hard", "Every supplier prints a different bill",
            "Layouts vary, the same number appears several times, and phone photos are hard to read.")
    f = jload(EVD / "dataset_facts.json"); docs = docs_cached(); byid = {d["id"]: d for d in docs}
    k = st.columns(4)
    kpi(k[0], f"{f['receipts']:,}", "real bills used (Malaysian scans + Indonesian phone photos)", "public datasets SROIE + CORD · nb 00–02")
    kpi(k[1], f"{f['distinct_vendors_sroie']}", "different suppliers (layouts) in one dataset alone", "SROIE · nb 13")
    kpi(k[2], f"{f['share_total_printed_2plus']['sroie']:.0%}", "of bills print the total amount 2+ times: which one is the total?", "SROIE · nb 13")
    kpi(k[3], f"{int(f['median_words']['sroie'])}", "pieces of text on a typical bill to sort through", "SROIE median · nb 13")
    st.write("")
    gal = jload(EVD / "gallery_ids.json"); cols = st.columns(6)
    for c, i in zip(cols, gal): c.image(str(PROC / byid[i]["image"]), use_column_width=None)
    st.markdown("**Reading is the first hurdle.** The same phone photo, read by a basic scanner vs our AI text reader:")
    o = jload(EVD / "ocr_example.json"); c1, c2 = st.columns([1, 2])
    c1.image(str(PROC / o["image"]), width=260)
    c2.markdown(f"**What the bill says**  \n`{o['true']}`")
    c2.markdown(f"**Basic scanner** ({o['recall_tesseract']:.0%} of words right)  \n`{o['tesseract'] or '(nothing readable)'}`")
    c2.markdown(f"**AI text reader** ({o['recall_doctr']:.0%} of words right)  \n`{o['doctr']}`")
    hood("- **Data:** SROIE (ICDAR 2019; 987 Malaysian receipts; supplier, date, total) and CORD v2 (1,000 Indonesian receipt photos; line items). Fixed splits, seed 2026: "
         "train 1,026 · dev 200 · calib 300 · **locked test 461**.\n- **Data bug found & fixed:** the public SROIE copy cut each text line at its first comma (5% of lines, 6.7% of characters lost); rebuilt from the original competition files.\n"
         "- **Labels:** SROIE answers were located on the page by fuzzy matching (supplier 985/987, date 979, total 986), then copied onto the AI reader's words (93–100% coverage).\n"
         "- **Why Malaysian/Indonesian?** The largest public labelled receipt datasets; English-script, thermal-paper retail bills similar to Indian ones. Indian bills are tested live.")

def c3_today():
    chapter("Chapter 3 · Today's approach and why it fails", "Keyword rules on scanned text get fewer than 1 in 5 bills fully right",
            "Today's common approach: scan the bill, then hand-written rules such as 'take the number on the line that says TOTAL'.")
    e = ext_table(); post = posting_rows(); b = post[post.system == "Today's keyword rules"].iloc[0]
    k = st.columns(3)
    kpi(k[0], f"{e.iloc[0]['doc accuracy']:.1%}", "of bills with every key field right", "locked test · 461 bills · nb 10", "bad")
    kpi(k[1], f"{b['errors among posted']:.0%}", "of the bills its own rules would accept are still wrong, so nothing can be auto-posted", "locked test · nb 10", "bad")
    kpi(k[2], f"{e.iloc[1]['doc accuracy']:.1%}", "with a far better text reader: no real improvement (p = 0.69)", "locked test · McNemar test · nb 10", "warn")
    quote("The problem is not reading. It is understanding which number means what.")
    fo = csv(EVD / "field_outcomes_test.csv"); fo["field "] = fo.field.map(FIELD) + " (" + fo.source + ")"
    m = fo.melt(id_vars=["system", "field "], value_vars=["correct", "wrong value", "not found"], var_name="outcome", value_name="share")
    fig = px.bar(m, x="share", y="field ", color="outcome", facet_col="system", orientation="h",
                 color_discrete_map={"correct": GREEN, "wrong value": RED, "not found": AMBER}, title="What happens to each field (locked test)")
    fig.update_layout(xaxis_tickformat=".0%", xaxis2_tickformat=".0%", height=360, legend_title=""); st.plotly_chart(fig)
    st.markdown("**Real failures of the rule-based approach** (locked test):")
    st.dataframe(csv(EVD / "baseline_failures_test.csv"), hide_index=True)
    hood("Baseline exactly as in the brief: regular expressions over raw **Tesseract 5** OCR. Supplier = first mostly-letters line; date = first date pattern; "
         "total = bottom-up search for 'grand/rounded/nett total … total' (never subtotal), else the largest amount. No line items. "
         "Swapping in docTR OCR: 18.9% → 20.0%, McNemar exact p = 0.69 (53 vs 48 discordant bills).")

def c4_idea():
    chapter("Chapter 4 · Our idea", "Automate only when sure. Pre-fill everything else.",
            "Every bill gets one of three outcomes, and every decision comes with a reason a clerk or an auditor can read.")
    k = st.columns(3)
    kpi(k[0], "✅ POST", "sure enough: goes straight to the ledger", "no human touch", "good")
    kpi(k[1], "👀 REVIEW", "a clerk checks the pre-filled fields, with the reason shown", "~1 min instead of ~4", "warn")
    kpi(k[2], "📸 RETAKE", "photo too blurry, dark or glary to trust", "5 seconds, not a wrong entry", "bad")
    st.write("")
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", color="#12355b", fontname="Helvetica", fontsize=12, margin="0.18,0.1"]; edge [color="#475569"];
     photo [label="📱 Bill photo\\nor scan", fillcolor="#ffffff"];
     l1 [label="1 · Photo quality check\\n(CNN)"]; l2 [label="2 · AI text reader\\n(CNN + RNN)"];
     l3 [label="3 · Understanding the bill\\nDocument model (deep neural network)\\n+ second-opinion model (RNN)"];
     l4 [label="4 · Accounting checks\\n+ supplier list lookup"]; l5 [label="5 · Decision rule\\nboth models agree + confidence dial"];
     post [label="✅ POST to ledger", fillcolor="#d9f2d9"]; review [label="👀 Human review\\n(pre-filled, with reason)", fillcolor="#fde2c8"]; retake [label="📸 Retake", fillcolor="#f8d7da"];
     photo -> l1 -> l2 -> l3 -> l4 -> l5 -> post; l1 -> retake [style=dashed]; l5 -> review [style=dashed]; }""")
    q = csv(RESULTS / "quality_test.csv").iloc[0]; o = csv(RESULTS / "ocr_comparison_dev.csv"); e = ext_table()
    ch = csv(EVD / "checks_evidence_dev.csv").set_index("check"); hard = ch.loc[["mandatory_present", "total_reconciles"]]
    vt = csv(EVD / "vendor_threshold_dev.csv").set_index("threshold")
    st.dataframe(pd.DataFrame([
        ["1 · Photo quality check", "CNN", "Stops unreadable photos before they cause wrong entries", f"{q.test_accuracy:.1%} of bad photos caught · {q.false_rejection:.1%} good photos wrongly rejected"],
        ["2 · AI text reader", "CNN + RNN", "Reads the words and where they sit on the page", f"{o['docTR word recall'].mean():.0%} of words read right vs {o['Tesseract word recall'].mean():.0%} for a basic scanner"],
        ["3 · Document model", "Deep neural network", "Decides which word is the supplier, date, tax, total, line item", f"{e.loc['5 LayoutLMv3 + vendor master', 'doc accuracy']:.0%} of unseen bills fully right"],
        ["3 · Second-opinion model", "RNN", "An independent reading; disagreement = warning", f"{e.loc['3 BiLSTM-CRF + vendor master', 'doc accuracy']:.0%} fully right on its own"],
        ["4 · Accounting checks", "Rules", "Catches missing fields and totals that don't add up", f"{int(hard['catches (fails on wrong)'].sum())} wrong bills caught, {int(hard['false alarms (fails on correct)'].sum())} false alarms (of 200 dev bills)"],
        ["4 · Supplier list lookup", "Retrieval", "Fixes misspelt supplier names using the approved supplier list", f"supplier accuracy {vt.loc['no lookup', 'Document model']:.0%} → {vt.loc['0.7', 'Document model']:.0%}"],
        ["5 · Decision rule", "Statistics", "Posts only when both models agree and confidence clears the dial", "only design that held its error ceiling on unseen bills (chapter 6)"]],
        columns=["Layer", "Technique", "What it does", "Evidence"]), hide_index=True)
    st.caption("No generative AI in the pipeline: the second-opinion model plays the 'independent check' role at zero cost per bill, offline, with data staying in India.")

def c5_how():
    chapter("Chapter 5 · How each layer works", "Five layers, each earning its place with evidence", "Open a tab per layer.")
    t = st.tabs(["1 · Photo quality", "2 · Text reader", "3 · Understanding", "4 · Checks & supplier list", "5 · Decision rule"])
    with t[0]:
        st.markdown("Trained by **showing the model good bills with simulated defects**: blur, darkness, glare. Bad photos are asked to be retaken *before* anything is read.")
        st.image(str(RESULTS / "quality_examples.png"))
        q = csv(RESULTS / "quality_test.csv").iloc[0]; k = st.columns(2)
        kpi(k[0], f"{q.test_accuracy:.1%}", "of simulated bad/good photos classified correctly", "461 test bills × 4 versions · nb 12", "good")
        kpi(k[1], f"{q.false_rejection:.1%}", "of genuinely good photos wrongly asked to retake", "461 untouched test bills · nb 12")
        st.dataframe(csv(RESULTS / "quality_confusion.csv", index_col=0))
        hood("MobileNetV3-Small (ImageNet-pretrained CNN, ~2.5M parameters) fine-tuned 4 epochs on the Mac GPU; classes good / blurry / dark / glare; defects re-drawn randomly every epoch (data augmentation). Caveat: defects are simulated; real bad shots to be added.")
    with t[1]:
        o = csv(RESULTS / "ocr_comparison_dev.csv").rename(columns={"source": "bills", "Tesseract word recall": "basic scanner: words right",
            "docTR word recall": "AI reader: words right", "Tesseract sec/receipt": "basic scanner: seconds", "docTR sec/receipt": "AI reader: seconds"})
        o["bills"] = o["bills"].map({"sroie": "Scanned (Malaysia)", "cord": "Phone photos (Indonesia)"})
        st.dataframe(o, hide_index=True)
        st.markdown("The AI reader is about as good on **phone photos** as on scans, which matters for a phone-first India.")
        hood("docTR: **DBNet** (ResNet-50 CNN) finds word boxes; **CRNN** (VGG-16 CNN → bidirectional LSTM, CTC decoding) reads each word. Pretrained. Baseline scanner: Tesseract 5.")
    with t[2]:
        st.markdown("The **document model** looks at every word **together with its position on the page and the page image**, and labels it: supplier, date, subtotal, tax, total, item name, quantity, amount, or other. "
                    "A **second-opinion model** of a different kind does the same independently.")
        docs = docs_cached(); gal = jload(EVD / "gallery_ids.json")
        from p2l.prep import draw_tags
        c1, c2 = st.columns(2)
        c1.image(draw_tags(next(d for d in docs if d["id"] == gal[1]), width=420), caption="what the model learns: coloured words = fields")
        c2.image(draw_tags(next(d for d in docs if d["id"] == gal[4]), width=420), caption="line items: names, quantities, amounts")
        e = ext_table()
        k = st.columns(3)
        kpi(k[0], f"{e.loc['5 LayoutLMv3 + vendor master', 'doc accuracy']:.1%}", "document model: bills fully right", "locked test · nb 10", "good")
        kpi(k[1], f"{e.loc['3 BiLSTM-CRF + vendor master', 'doc accuracy']:.1%}", "second-opinion model: bills fully right", "locked test · nb 10")
        kpi(k[2], f"{e.loc['Ceiling: true tags on docTR words', 'doc accuracy']:.1%}", "best possible with this reading quality: the rest is lost to reading errors", "locked test · nb 10")
        hood("- **Document model:** LayoutLMv3-base (Microsoft; transformer over text + 2-D position + image patches), fine-tuned on a Colab T4 GPU, 10 epochs, best = epoch 3 by dev loss. Long bills split into overlapping 500-token windows. Licence CC BY-NC-SA (coursework use).\n"
             "- **Second opinion:** BiLSTM-CRF built from scratch (word embedding + character CNN + 13 layout features → 2-layer bidirectional LSTM → CRF with Viterbi decoding), 1.09M parameters, best = epoch 7.\n"
             "- Both trained on what they will see in use (AI-reader words) plus clean words (augmentation); tags turned into fields by a shared decoder (validated at 99.5% on true tags).")
        c = st.columns(2)
        b = csv(RESULTS / "bilstm_training_log.csv")
        c[0].plotly_chart(px.line(b, x="epoch", y=["train_loss", "dev_loss"], title="Second-opinion model: learning curve (stops improving after epoch 7)", height=300))
        try:
            from huggingface_hub import hf_hub_download
            from p2l.layoutlm import HF_MODEL
            log = pd.DataFrame(json.load(open(hf_hub_download(HF_MODEL, "training_log.json"))))
            tr, ev = log.dropna(subset=["loss"]), log.dropna(subset=["eval_loss"])
            f = go.Figure([go.Scatter(x=tr.epoch, y=tr.loss, name="train"), go.Scatter(x=ev.epoch, y=ev.eval_loss, name="dev")])
            f.update_layout(title="Document model: learning curve (best at epoch 3)", height=300, template="plotly_white"); c[1].plotly_chart(f)
        except Exception:
            c[1].info("Document-model learning curve needs internet (stored on Hugging Face).")
    with t[3]:
        ch = csv(EVD / "checks_evidence_dev.csv"); ch["check"] = ch.check.map(CHECKNAME)
        st.markdown("**Accounting checks** an AP clerk would do by eye. Two are strong evidence of an error; others are noisy and only weakly used.")
        st.dataframe(ch, hide_index=True)
        vm = jload(EVD / "vendor_master.json"); vt = csv(EVD / "vendor_threshold_dev.csv")
        st.markdown(f"**Supplier list lookup:** a misspelt name like *MR. D.I.Y. (M) SON BHD* is matched to the approved supplier *MR. D.I.Y. (M) SDN BHD*. "
                    f"List built from {vm['master_size']} historical suppliers; {vm['dev_known']}/{vm['dev_n']} dev bills came from a known supplier.")
        m = vt.melt(id_vars="threshold", var_name="model", value_name="supplier accuracy")
        fig = px.line(m, x="threshold", y="supplier accuracy", color="model", markers=True, title="Supplier accuracy by matching strictness (0.7 chosen)", height=320)
        fig.update_layout(yaxis_tickformat=".0%"); st.plotly_chart(fig)
        hood("Checks return pass / fail / not applicable, with currency-aware tolerances (₹1, RM 0.05, Rp 100). Supplier lookup: character 2–4-gram TF-IDF vectors + cosine similarity; threshold chosen on dev (too loose snaps new suppliers to wrong names).")
    with t[4]:
        ag = csv(EVD / "agreement_test.csv")
        a_ = ag[ag.agree == True].iloc[0]; d_ = ag[ag.agree == False].iloc[0]
        st.markdown("**Rule:** POST only if required fields are present **and** totals reconcile **and** both models agree **and** the least-confident field clears the **dial**. Otherwise REVIEW, with the reason.")
        k = st.columns(2)
        kpi(k[0], f"{a_.accuracy:.0%}", f"accuracy when the two models agree ({int(a_.receipts)} bills)", "locked test · nb 13", "good")
        kpi(k[1], f"{d_.accuracy:.0%}", f"accuracy when they disagree ({int(d_.receipts)} bills)", "locked test · nb 13", "bad")
        df = dial_table()
        dial = st.slider("Move the confidence dial (higher = stricter)", float(df.dial.min()), 1.0, DIAL5, 0.001, format="%.3f")
        r = nearest(df, dial); n = int(round(r.touchless * N_TEST)); e_ = int(round(r.err_posted * n))
        k = st.columns(4)
        kpi(k[0], f"{r.touchless:.0%}", f"posted with no touch ({n} of {N_TEST})", "locked test")
        kpi(k[1], f"{(e_ / n if n else 0):.1%}", f"errors among posted ({e_} bills)", "locked test")
        kpi(k[2], f"≤ {cp_upper(e_, n):.1%}" if n else "—", "true error rate, with 95% confidence", "statistical bound")
        kpi(k[3], f"{r.acc_reviewed:.0%}", "of bills sent to review are already fully pre-filled", "locked test")
        s = df.sort_values("touchless")
        f = go.Figure([go.Scatter(x=s.touchless, y=s.err_posted, name="our pipeline", line=dict(color=NAVY, width=3)),
                       go.Scatter(x=[r.touchless], y=[r.err_posted], mode="markers", marker=dict(size=15, color=RED), name="current dial")])
        for c in (0.02, 0.05, 0.10): f.add_hline(y=c, line_dash="dot", line_color=GREY, annotation_text=f"{c:.0%} ceiling")
        f.update_layout(title="More automation means more risk: the dial picks the trade-off", xaxis_title="share posted with no touch",
                        yaxis_title="errors among posted", xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=380, template="plotly_white")
        st.plotly_chart(f)
        rr = csv(EVD / "review_reasons_test.csv")
        st.plotly_chart(px.bar(rr, x="share", y="reason", color="dial", barmode="group", orientation="h", title="Why bills go to review (locked test)", height=330).update_layout(xaxis_tickformat=".0%"))
        hood("Dial chosen on the separate calibration split (300 bills) and verified once on the locked test split. The 95% bound is a one-sided Clopper–Pearson interval. "
             "We also tried a learned calibrator (logistic regression on ~20 signals); with only 36 dev errors it over-fitted and was hard to audit, so the transparent rule was kept.")

def c6_results():
    chapter("Chapter 6 · Results on bills the system has never seen", "From 1 in 5 bills right to 3 in 4, and only the full design keeps its promise",
            "The locked test set (461 bills) was used once, at the end, after every design choice was frozen.")
    e = ext_table(); lab = [ROWNAME[i] for i in e.index]
    col = [RED, AMBER, TEAL, TEAL, NAVY, NAVY, GREY]
    fig = go.Figure(go.Bar(x=e["doc accuracy"], y=lab, orientation="h", marker_color=col, text=[f"{v:.0%}" for v in e["doc accuracy"]], textposition="outside",
                           error_x=dict(type="data", symmetric=False, array=e.hi - e["doc accuracy"], arrayminus=e["doc accuracy"] - e.lo, color="#334155")))
    fig.update_layout(title="Bills with every key field right (bars: 95% plausible range)", xaxis_tickformat=".0%", xaxis_range=[0, 1],
                      yaxis={"categoryorder": "array", "categoryarray": lab[::-1]}, height=420, template="plotly_white")
    st.plotly_chart(fig)
    sig = csv(RESULTS / "final_test_significance.csv")
    k = st.columns(3)
    s1 = sig.iloc[0]; s2 = sig.iloc[2]
    kpi(k[0], f"{int(s1['only A right'])} vs {int(s1['only B right'])}", "bills only our pipeline got right vs only today's rules got right", "statistically significant · p < 0.0001", "good")
    kpi(k[1], f"{int(s2['only A right'])} vs {int(s2['only B right'])}", "document model vs second-opinion model", "statistically significant · p < 0.0001")
    kpi(k[2], f"{e.loc['Ceiling: true tags on docTR words', 'doc accuracy'] - e.loc['5 LayoutLMv3 + vendor master', 'doc accuracy']:.0%}",
        "gap to the best possible with this reading quality: most remaining error is in reading, not understanding", "locked test · nb 10")
    st.markdown("**Can it be trusted to post on its own?** Dials were set on separate data and checked here:")
    pr = posting_rows(); pr = pr[pr.system != "Today's keyword rules"]
    st.dataframe(pr.style.format({"posted with no touch": "{:.0%}", "errors among posted": "{:.1%}"}), hide_index=True)
    quote("Single models drift over the agreed error ceiling on unseen bills. Requiring two independent models to agree is what keeps the promise.")
    tx = csv(EVD / "error_taxonomy_dev.csv")
    st.plotly_chart(px.bar(tx, x="receipts", y="error type", orientation="h", title="What still goes wrong when both models agree (dev bills)", height=280))
    hood("Significance: exact McNemar test on paired bill-level outcomes. Ranges: 2,000-sample bootstrap. 'Fully right' = supplier, date, total (Malaysian) or subtotal, tax, total (Indonesian), with ±0.01 on amounts and ≥ 90% name similarity.")

def c7_econ():
    chapter("Chapter 7 · Economics", "What it is worth: cost per bill, in rupees",
            "Move the sliders to your own assumptions; every figure recalculates. Automation levels come from the locked test.")
    a = cost.load(); c = st.columns(3)
    a["clerk_monthly_salary"] = c[0].slider("AP executive salary (₹/month)", 15000, 60000, int(a["clerk_monthly_salary"]), 1000)
    a["manual_minutes"] = c[0].slider("Minutes to key one bill", 1.0, 10.0, float(a["manual_minutes"]), 0.5)
    a["review_minutes"] = c[1].slider("Minutes to verify a pre-filled bill", 0.25, 5.0, float(a["review_minutes"]), 0.25)
    a["cost_per_error"] = c[1].slider("Cost of one wrong entry (₹)", 50, 2000, int(a["cost_per_error"]), 50)
    a["invoices_per_month"] = c[2].slider("Bills per month", 1000, 100000, int(a["invoices_per_month"]), 1000)
    a["human_error_rate"] = c[2].slider("Human keying error rate", 0.0, 0.05, float(a["human_error_rate"]), 0.005)
    cc, df = cost.compute_costs(a), dial_table().copy()
    df["Rs"] = [cost.per_invoice(a, r.touchless, r.err_posted, r.acc_reviewed, cc["own"], a["own_fixed_monthly"], a["own_one_time"])["total"] for r in df.itertuples()]
    best = df.loc[df.Rs.idxmin()]; man = man_cost(a)
    base_acc = csv(EV / "baseline_regex_test_perdoc.csv").doc_correct.mean()
    reg = cost.per_invoice(a, 0, 0, base_acc, cc["own"], a["own_fixed_monthly"], a["own_one_time"])["total"]
    buy = lambda k: cost.per_invoice(a, best.touchless, best.err_posted, best.acc_reviewed, cc[k], a["buy_fixed_monthly"], a["buy_one_time"])["total"]
    npv = cost.npv_vs_manual(a, best.Rs, man, a["own_one_time"]); be_err = a["review_minutes"] * cost.rs_per_minute(a) / a["cost_per_error"]
    k = st.columns(4)
    kpi(k[0], f"₹{man:.2f}", "manual keying, per bill", "cost model")
    kpi(k[1], f"₹{best.Rs:.2f}", f"our pipeline at its cost-optimal setting ({best.Rs / man - 1:.0%})", "locked-test automation levels", "good" if best.Rs < man else "bad")
    kpi(k[2], f"₹{npv['NPV 3y (Rs)'] / 1e5:.1f} lakh", f"3-year NPV vs manual · payback {npv['payback (months)'] or '—'} months", "12% discount rate")
    kpi(k[3], f"{be_err:.1%}", "auto-posting pays only for bills with error risk below this (= review cost ÷ error cost)", "break-even rule")
    opts = {"Manual keying": man, "Today's keyword rules (review all)": reg, f"Our pipeline ({best.touchless:.0%} posted, rest pre-filled)": best.Rs,
            "Buy: AWS Textract (same automation)": buy("textract"), "Buy: GenAI API (same automation)": buy("gemini")}
    c1, c2 = st.columns(2)
    f = px.bar(x=list(opts.values()), y=list(opts.keys()), orientation="h", text_auto=".2f", labels={"x": "₹ per bill", "y": ""}, title="₹ per bill, all-in", height=360,
               color=list(opts.keys()), color_discrete_sequence=[GREY, RED, NAVY, AMBER, AMBER])
    f.update_layout(showlegend=False, yaxis={"categoryorder": "array", "categoryarray": list(opts)[::-1]}); c1.plotly_chart(f)
    s = df.sort_values("touchless")
    g = go.Figure([go.Scatter(x=s.touchless, y=s.Rs, name="our pipeline", line=dict(color=NAVY, width=3)),
                   go.Scatter(x=[best.touchless], y=[best.Rs], mode="markers", marker=dict(size=15, color=RED), name="cost-optimal")])
    g.add_hline(y=man, line_dash="dot", line_color=GREY, annotation_text="manual keying")
    g.update_layout(title="Posting more is not always cheaper: errors cost money", xaxis_title="share posted with no touch", yaxis_title="₹ per bill",
                    xaxis_tickformat=".0%", height=360, template="plotly_white"); c2.plotly_chart(g)
    own_fix = a["own_fixed_monthly"] + a["own_one_time"] / a["horizon_months"]; buy_fix = a["buy_fixed_monthly"] + a["buy_one_time"] / a["horizon_months"]
    quote("Most of the saving comes from AI pre-filling (1 minute to check instead of 4 to type). Full auto-posting adds value only where the error risk is below the break-even line.")
    st.info(f"**Build vs buy:** our own system beats a per-page API above ~{(own_fix - buy_fix) / (cc['textract'] - cc['own']):,.0f} bills/month "
            f"(machine cost ₹{cc['own']:.3f} vs ₹{cc['textract']:.2f} per page), and keeps data in India with no vendor lock-in.")
    with st.expander("📚 Assumptions & sources"):
        for s_ in jload(EVD / "external_sources.json"):
            if s_["group"] in ("Prices", "India"): st.markdown(f"- {s_['claim']} — [{s_['source']}]({s_['url']})")
        st.markdown("- Minutes per bill, error cost, build/run costs: **our assumptions**, to be replaced by a timing study and practitioner interviews (see sensitivity analysis in notebook 11).")

@st.cache_resource(show_spinner="Loading models (first time ~20 s)…")
def get_pipe():
    import pillow_heif; pillow_heif.register_heif_opener()
    from p2l.pipeline import Pipeline
    return Pipeline()

def db():
    con = sqlite3.connect(DATA / "ledger.db", timeout=10, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS ledger (ts REAL, decision TEXT, vendor TEXT, date TEXT, total REAL, tax REAL, items INTEGER, quality TEXT, seconds REAL, reasons TEXT)")
    return con

def log_scan(res):
    p = res.get("fields") or {}; con = db()
    con.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (time.time(), res["decision"], p.get("vendor_name"), p.get("invoice_date"), p.get("total"), p.get("total_tax"),
                len(p.get("line_items") or []), res["quality"], res["timings"].get("total", sum(res["timings"].values())), "; ".join(res["reasons"])))
    con.commit(); con.close()

def c8_demo():
    chapter("Chapter 8 · Live demo", "Scan a bill", "Your photo is processed on this laptop only (no cloud AI). Fields go to a local demo ledger, deleted after the session. Please avoid bills with personal details.")
    c1, c2 = st.columns(2)
    locale = c1.selectbox("Bill from", ["IN", "MY", "ID"], format_func={"IN": "India (₹)", "MY": "Malaysia (RM)", "ID": "Indonesia (Rp)"}.get)
    dial = c2.slider("Confidence dial", 0.80, 1.0, DIAL5, 0.005, format="%.3f")
    f = st.file_uploader("Take a photo of a bill (on a phone this opens the camera)", type=["jpg", "jpeg", "png", "heic", "heif", "webp"])
    if f is None: return
    key = f"{f.name}-{f.size}-{locale}"
    if st.session_state.get("last_key") != key:
        from PIL import Image, ImageOps
        pipe = get_pipe(); img = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); img.thumbnail((2000, 2000))
        with st.spinner("Reading the bill…"): res = pipe.run(img, locale=locale, dial=dial)
        st.session_state["last_key"], st.session_state["res"] = key, res; log_scan(res)
    res = st.session_state["res"]
    from p2l.gate import decide
    decision, reasons = decide(res["signals"], dial) if "signals" in res else (res["decision"], res["reasons"])
    if decision == "POST": st.success("✅ **POSTED to ledger**: no human touch needed")
    elif decision == "REVIEW": st.warning("👀 **Sent to review, pre-filled**: " + "; ".join(reasons))
    else: st.error("📸 **Please retake**: " + "; ".join(reasons))
    from p2l.pipeline import highlight
    from p2l.features import same
    c1, c2 = st.columns(2)
    c1.image(highlight(res), caption=f"photo quality: {res['quality']}")
    if "fields" in res:
        p, q = res["fields"], res["second"]
        names = [("vendor_name", "Supplier"), ("invoice_date", "Date"), ("subtotal", "Subtotal"), ("total_tax", "Tax"), ("discount", "Discount"), ("other_charges", "Service charge"), ("total", "Total")]
        c2.dataframe(pd.DataFrame([{"Field": lab, "Value": "" if p.get(k_) is None else str(p.get(k_)), "Model confidence": p["_conf"].get(k_),
                                    "Reading confidence": p["_ocr_conf"].get(k_), "Second opinion agrees": "✓" if same(k_, p.get(k_), q.get(k_)) else "✗"} for k_, lab in names]), hide_index=True)
        if p.get("line_items"):
            c2.markdown("**Line items**"); c2.dataframe(pd.DataFrame(p["line_items"]).drop(columns="conf", errors="ignore"), hide_index=True)
    c2.markdown("**Seconds per layer**"); c2.dataframe(pd.Series(res["timings"]).round(2).rename("seconds"))

def c9_ledger():
    chapter("Chapter 9 · Live ledger", "Every scan from every phone, in one place", "Refreshes every 3 seconds.")
    @st.fragment(run_every=3)
    def live():
        con = db(); df = pd.read_sql("SELECT * FROM ledger ORDER BY ts DESC", con); con.close()
        if df.empty: st.info("No scans yet: open the demo chapter on a phone."); return
        k = st.columns(4)
        kpi(k[0], f"{len(df)}", "bills scanned", "live"); kpi(k[1], f"{(df.decision == 'POST').mean():.0%}", "posted with no touch", "live", "good")
        kpi(k[2], f"{(df.decision == 'REVIEW').mean():.0%}", "sent to review, pre-filled", "live", "warn"); kpi(k[3], f"{df.seconds.median():.1f} s", "median time per bill", "live")
        df["time"] = pd.to_datetime(df.ts, unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%H:%M:%S")
        st.dataframe(df[["time", "decision", "vendor", "date", "total", "tax", "items", "quality", "seconds", "reasons"]], hide_index=True)
    live()
    if st.button("Clear ledger"):
        con = db(); con.execute("DELETE FROM ledger"); con.commit(); con.close(); st.rerun()

def c10_gov():
    chapter("Chapter 10 · Governance, limits and roadmap", "How a CFO would deploy this safely", "Automation is a control decision, not only a technology decision.")
    c = st.columns(3)
    c[0].markdown('<div class="card"><b>🔒 Controls</b><br>• Every decision logged: model version, dial, signals, reason, reviewer<br>• Value cap: bills above a set amount are always reviewed<br>'
                  '• Duplicate check (supplier + bill no. + amount)<br>• Segregation of duties: posting ≠ payment approval</div>', unsafe_allow_html=True)
    c[1].markdown('<div class="card"><b>🇮🇳 Data protection (DPDP Act 2023)</b><br>• All processing on company machines; no foreign AI service<br>• Consent and purpose limitation for bill images<br>'
                  '• Retention: images purged after posting; fields kept per accounting law</div>', unsafe_allow_html=True)
    c[2].markdown('<div class="card"><b>🚦 Rollout</b><br>• 4 weeks shadow mode (predict, don\'t post)<br>• Then auto-post low-value bills only<br>• Widen as audited error stays under the ceiling<br>'
                  '• Weekly audit sample of posted bills; re-set dial quarterly</div>', unsafe_allow_html=True)
    st.write("")
    c = st.columns(3)
    c[0].markdown('<div class="card"><b>👥 People</b><br>• AP executives move from typing to reviewing and resolving exceptions<br>• KPI shifts from "bills keyed" to "exceptions resolved"<br>• Reviewer corrections become new training data</div>', unsafe_allow_html=True)
    c[1].markdown('<div class="card"><b>⚠️ Honest limitations</b><br>• Trained on Malaysian/Indonesian retail bills; Indian GST invoices need an Indian labelled set<br>• Statistical certainty needs larger audited samples (bounds are wide at 2%)<br>'
                  '• Photo-quality model trained on simulated defects<br>• Cost assumptions need a timing study and interviews</div>', unsafe_allow_html=True)
    c[2].markdown('<div class="card"><b>🛣️ Roadmap</b><br>• Indian bill dataset from reviewer corrections<br>• Read the GST e-invoice QR code as a fast, exact path<br>• Connect the ERP supplier master (GSTIN-based)<br>• Tally / SAP posting connector</div>', unsafe_allow_html=True)
    quote("Automate only when sure, show the reason when not, and let the error ceiling be set by the cost of an error.")

def c11_evidence():
    chapter("Appendix · Evidence locker", "Where every number comes from", "All code and outputs are in the project repository, notebooks 00–13.")
    st.dataframe(pd.DataFrame([
        ["Data, splits, label coverage, comma-bug fix", "00–02, 05", "data/processed/docs.jsonl, results/projection_coverage.csv"],
        ["Today's rule-based baseline", "03", "results/eval/baseline_regex_*"],
        ["Text reader comparison", "04", "results/ocr_comparison_dev.csv"],
        ["Ceilings and decoder validation", "05", "results/eval/ceiling_*"],
        ["Document model training", "06 (Colab GPU)", "Hugging Face model repo: training_log.json, dev_metrics.csv"],
        ["Second-opinion model training", "07", "results/bilstm_training_log.csv"],
        ["Predictions on dev / calib / test", "08", "results/preds/*.json"],
        ["Checks, supplier list, decision rule, dials", "09", "configs/trust.json, results/gate_*"],
        ["Locked test results and significance", "10", "results/final_test_*.csv"],
        ["Cost per bill, NPV, sensitivity, optimal dial", "11", "results/cost_*.csv, configs/cost.json"],
        ["Photo quality model", "12", "results/quality_*.csv"],
        ["Evidence for this presentation", "13", "results/evidence/*"]], columns=["Claim", "Notebook", "File"]), hide_index=True)
    st.markdown("**External sources**")
    st.dataframe(pd.DataFrame(jload(EVD / "external_sources.json")), hide_index=True, column_config={"url": st.column_config.LinkColumn("link")})

CHAPTERS = {"Title": c0_title, "1 · Why it matters": c1_why, "2 · Why it is hard": c2_hard, "3 · Today's approach fails": c3_today,
            "4 · Our idea": c4_idea, "5 · How it works": c5_how, "6 · Results": c6_results, "7 · Economics": c7_econ,
            "8 · Live demo": c8_demo, "9 · Live ledger": c9_ledger, "10 · Governance & roadmap": c10_gov, "Evidence locker": c11_evidence}
NAMES = list(CHAPTERS)
st.sidebar.markdown("### 🧾 Paper to Ledger"); st.sidebar.caption("AAIML · Group 6 · IIM Visakhapatnam")
st.sidebar.radio("Story", NAMES, key="page")
CHAPTERS[st.session_state.page]()
i = NAMES.index(st.session_state.page)
if i < len(NAMES) - 1:
    st.write(""); st.button(f"Next → {NAMES[i + 1]}", type="primary", on_click=lambda: st.session_state.update(page=NAMES[i + 1]))
