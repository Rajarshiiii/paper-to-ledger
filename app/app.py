"""Paper to Ledger: presentation dashboard (+ live demo when models are available locally).
Local:  streamlit run app/app.py --server.address 0.0.0.0"""
import os, re, sys, json, sqlite3, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))       # works locally and on Streamlit Cloud
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go, plotly.io as pio
from scipy.stats import beta
from p2l.paths import RESULTS, CONFIGS, DATA, MODELS
from p2l import cost

st.set_page_config(page_title="Paper to Ledger", layout="wide")
APP = Path(__file__).resolve().parent; AS = APP / "assets"
EV, EVD, N_TEST = RESULTS / "eval", RESULTS / "evidence", 461
TRUST = json.load(open(CONFIGS / "trust.json")); DIAL5 = float(TRUST["dials"]["D"]["5%"])
INK, NAVY, GREY, LIGHT, BURG = "#1f2937", "#1f3a5f", "#9aa3ae", "#e5e7eb", "#7a2e2e"
FONT = "Times New Roman, Times, Georgia, serif"
pio.templates["p2l"] = go.layout.Template(layout=dict(font=dict(family=FONT, size=15, color=INK), colorway=[NAVY, GREY, BURG, "#5b6b82", "#c9ced6"],
                                                   title=dict(font=dict(size=17)), paper_bgcolor="white", plot_bgcolor="white"))
pio.templates.default = "simple_white+p2l"

st.markdown(f"""<style>
html, body, p, li, label, td, th, h1, h2, h3, h4, .stMarkdown, .stCaption {{font-family: {FONT} !important;}}
.block-container {{padding-top: 1.8rem; max-width: 1220px;}}
#MainMenu, footer {{visibility: hidden;}}
.kicker {{color:#5b6b82; font-weight:700; letter-spacing:.12em; text-transform:uppercase; font-size:.8rem;}}
.h1 {{font-size:2.25rem; font-weight:700; color:{NAVY}; line-height:1.15; margin:.2rem 0 .45rem;}}
.lead {{font-size:1.16rem; color:#374151; margin-bottom:1.2rem; max-width:60rem; line-height:1.45;}}
.card {{background:#fff; border:1px solid {LIGHT}; border-top:3px solid {NAVY}; padding:.9rem 1.1rem; height:100%;}}
.card.grey {{border-top-color:{GREY};}} .card.burg {{border-top-color:{BURG};}}
.kv {{font-size:1.95rem; font-weight:700; color:{NAVY}; line-height:1.1;}}
.kv.burg {{color:{BURG};}} .kv.grey {{color:#5b6b82;}}
.kl {{color:#374151; font-size:1rem; margin-top:.3rem; line-height:1.35;}}
.src {{display:block; margin-top:.55rem; font-size:.78rem; color:#6b7280; font-style:italic;}}
.ct {{font-weight:700; color:{NAVY}; font-size:1.05rem; margin-bottom:.35rem;}}
.card ul {{margin:.2rem 0 0 1.05rem; padding:0;}} .card li {{margin-bottom:.25rem; color:#374151;}}
.quote {{font-size:1.3rem; color:{NAVY}; border-left:3px solid {NAVY}; padding:.3rem 1rem; margin:1.2rem 0; font-style:italic;}}
</style>""", unsafe_allow_html=True)

# ---------- helpers ----------
def csv(path, **k): return pd.read_csv(path, **k)
def jload(path): return json.load(open(path))
def cp_upper(e, n, alpha=0.05): return 1.0 if e >= n else float(beta.ppf(1 - alpha, e + 1, n - e))
def chapter(kicker, title, lead):
    st.markdown(f'<div class="kicker">{kicker}</div><div class="h1">{title}</div><div class="lead">{lead}</div>', unsafe_allow_html=True)
def kpi(col, value, label, source, tone="", note=False):
    col.markdown(f'<div class="card {tone}"><div class="kv {tone}">{value}</div><div class="kl">{label}</div><span class="src">{"" if note else "Source: "}{source}</span></div>', unsafe_allow_html=True)
def card(col, title, items, tone=""):
    li = "".join(f"<li>{x}</li>" for x in items)
    col.markdown(f'<div class="card {tone}"><div class="ct">{title}</div><ul>{li}</ul></div>', unsafe_allow_html=True)
def quote(t): st.markdown(f'<div class="quote">{t}</div>', unsafe_allow_html=True)
def hood(md):
    with st.expander("Technical detail"): st.markdown(md)
def gap(): st.write("")
def nearest(df, dial): return df.iloc[(df.dial - dial).abs().argmin()]
def man_cost(a=None): return cost.per_invoice(a or cost.load(), 0, 0, 0, 0)["total"]

@st.cache_data
def dial_table(): return csv(RESULTS / "cost_vs_dial_test.csv")
@st.cache_data
def ext_table():
    e = csv(RESULTS / "final_test_extraction.csv", index_col=0)
    ci = e["doc acc 95% CI"].str.replace("%", "").str.split("–", expand=True).astype(float) / 100
    e["lo"], e["hi"] = ci[0], ci[1]; return e

ROWNAME = {"0 Baseline: regex + Tesseract (brief)": "Today: keyword rules on standard OCR",
           "1 Regex + docTR OCR (CNN+RNN)": "Keyword rules on our deep-learning OCR",
           "2 BiLSTM-CRF (RNN)": "Second-opinion model (RNN)",
           "3 BiLSTM-CRF + vendor master": "Second-opinion model + supplier lookup",
           "4 LayoutLMv3 (transformer DNN)": "Document understanding model (DNN)",
           "5 LayoutLMv3 + vendor master": "Document understanding model + supplier lookup",
           "Ceiling: true tags on docTR words": "Upper limit set by OCR quality"}
FIELD = {"vendor_name": "Supplier", "invoice_date": "Date", "total": "Total", "subtotal": "Subtotal", "total_tax": "Tax"}
CHECKNAME = {"mandatory_present": "Required fields present", "total_reconciles": "Subtotal + tax = total", "lines_sum_match": "Line items add up",
             "qty_x_price": "Quantity x price = amount", "total_ge_items": "Total not below any line", "date_sane": "Date is plausible",
             "total_positive": "Total above zero", "gstin_valid": "GSTIN checksum (Indian bills)"}
REASON = {"low confidence": "Low confidence on a field", "models disagree": "The two models disagree", "missing mandatory field": "A required field is missing",
          "total does not reconcile": "Totals don't add up", "POSTED (no reason)": "Posted without review"}

def posting_rows():
    p = csv(RESULTS / "final_test_posting.csv", index_col=0); rows = []
    nm = {"A": "Today's keyword rules", "B": "Second-opinion model alone", "C": "Document model alone", "D": "Our pipeline (both models must agree)"}
    for sysn, r in p.iterrows():
        for ceil in p.columns:
            m = re.match(r"([\d.]+)% touchless \((\d+)/(\d+) wrong = ([\d.]+)%, ≤([\d.]+)%\)", str(r[ceil]))
            if not m: continue
            c = float(re.findall(r"\d+", ceil)[0]) / 100
            rows.append({"System": nm[sysn[0]], "Agreed error ceiling": f"{c:.0%}", "Posted without review": float(m[1]) / 100,
                         "Errors among posted": float(m[4]) / 100, "95% upper bound on errors": float(m[5]) / 100, "Observed within ceiling": "Yes" if float(m[4]) / 100 <= c else "No"})
    return pd.DataFrame(rows)

# ---------- chapters ----------
def c0_overview():
    st.markdown('<div class="kicker">AAIML term project · Group 6 · IIM Visakhapatnam</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="h1" style="font-size:3rem">Paper to Ledger</div>', unsafe_allow_html=True)
    st.markdown('<div class="lead" style="font-size:1.35rem">Reading supplier bills of any layout, and posting them to the books only when we are sure they are right.</div>', unsafe_allow_html=True)
    e = ext_table(); base, ours = e.iloc[0], e.loc["5 LayoutLMv3 + vendor master"]
    r = nearest(dial_table(), DIAL5); best = nearest(dial_table(), float(TRUST["economic_dial"]))["Rs/invoice"]; man = man_cost()
    k = st.columns(4)
    kpi(k[0], f"{base['doc accuracy']:.0%} → {ours['doc accuracy']:.0%}", "bills with every key field right, today's method vs ours", "held-back test set, 461 bills (nb 10)")
    kpi(k[1], f"0% → {ours['line-item F1']:.0%}", "line items captured (F1 score)", "held-back test set, 100 itemised bills (nb 10)")
    kpi(k[2], f"{r.touchless:.0%}", f"of bills posted without review, with {r.err_posted:.1%} errors, under a 5% error ceiling", "held-back test set (nb 10, 11)")
    kpi(k[3], f"₹{man:.0f} → ₹{best:.0f}", f"cost per bill against manual keying ({best / man - 1:.0%}), at the setting chosen on calibration data", "cost model with stated assumptions (nb 11)")
    gap(); c = st.columns(3)
    card(c[0], "Objective and requirements", ["Extract supplier, date, line items, tax and total from bills of any layout",
                              "Post only the bills we are confident about; send the rest to a person",
                              "Judge it on cost per bill and on the share posted untouched at an agreed error rate",
                              "Beat the usual method: keyword rules applied to OCR text"])
    card(c[1], "What we built", ["A fine-tuned photo check that rejects blurred or dark images (CNN)",
                                  "A pretrained deep-learning OCR that reads phone photos as well as scans (CNN + RNN)",
                                  "A fine-tuned model that works out which number is what (deep neural network), checked by a second model we built from scratch (RNN)",
                                  "Accounting checks and a supplier-list lookup",
                                  "A transparent rule that decides: post, review, or retake"])
    card(c[2], "How we tested it", ["1,987 real receipts from two public datasets",
                                     "Models trained on 1,026 bills and tuned on 200 others; the posting threshold set on a further 300",
                                     "Final judgement on 461 bills kept aside until every choice was frozen",
                                     "Scored against the datasets' official answers", "Every figure on screen names the notebook that produced it"], "grey")
    gap()
    st.markdown("**Order of this presentation:** why it matters in India · why it is hard · why today's method falls short · our approach · how each stage works · results on unseen bills · economics · live demo · governance")

def c1_why():
    chapter("Chapter 1 · Why it matters", "Most Indian businesses still receive bills on paper",
            "GST has pushed large firms to electronic invoices. Their thousands of smaller suppliers, and every expense receipt, still arrive as paper, photos or PDFs, and someone types them in.")
    ext = jload(EVD / "external_sources.json"); a = cost.load(); man = man_cost(a)
    k = st.columns(3)
    kpi(k[0], "~1.70 crore", "GST-registered businesses; 3,053 crore invoice uploads processed by the GST system so far", "PIB, Ministry of Finance, Sept 2026")
    kpi(k[1], "10 crore+", "MSMEs registered on the Udyam portals, about 99% of them micro enterprises", "PIB, Ministry of MSME, Oct 2026")
    kpi(k[2], "Above ₹5 crore", "turnover at which B2B e-invoicing becomes mandatory. Below it, bills can stay on paper", "Lok Sabha answer, Ministry of Finance")
    gap(); c = st.columns(2)
    card(c[0], "Where the paper comes from", ["Suppliers below the e-invoicing threshold", "Restaurant, fuel, travel and hotel receipts in expense claims",
                                              "Utility, rent and service bills", "Branches and site offices sending photographed bills"])
    card(c[1], "What it costs to key them by hand", [f"About <b>₹{man:.0f} per bill</b> for data entry alone, our estimate (salary sourced; 4 minutes per bill, 1% errors and ₹500 per error are our assumptions)",
                                                    "About <b>₹39 per bill</b> of total AP staff cost, as a cross-check (APQC: 12,000 bills per AP employee a year, at the same Indian salary)",
                                                    f"About <b>₹{man * a['invoices_per_month'] / 1e5:.1f} lakh a month</b> in keying for a firm handling {a['invoices_per_month']:,} bills"])
    quote("Internationally, the best AP teams spend roughly a quarter to a third of what an average team spends per invoice. Capturing bills automatically is the first step.")
    st.caption("Ardent Partners 2025: average about ₹890 and best-in-class about ₹265 per invoice. These are US, fully loaded, end-to-end AP figures, so not comparable with our data-entry-only rupee figures; shown only for the size of the gap.")
    with st.expander("Sources"):
        for s in ext:
            if s["group"] in ("India", "India (derived)", "Global"): st.markdown(f"- {s['claim']} — [{s['source']}]({s['url']})")

def c2_hard():
    chapter("Chapter 2 · Why it is hard", "No two suppliers print the same bill",
            "Layouts change from shop to shop, the same amount appears several times, and phone photos are often hard to read.")
    f = jload(EVD / "dataset_facts.json")
    k = st.columns(4)
    kpi(k[0], f"{f['receipts']:,}", "real bills studied: Malaysian scans and Indonesian phone photos", "public datasets SROIE and CORD (nb 00–02)")
    kpi(k[1], f"{f['distinct_vendors_sroie']}", "distinct supplier names, and so layouts, in one dataset alone", "SROIE (nb 13)")
    kpi(k[2], f"{f['share_total_printed_2plus']['sroie']:.0%}", "of bills print the total amount two or more times", "SROIE (nb 13)")
    kpi(k[3], f"{int(f['median_words']['sroie'])}", "words on a typical bill", "SROIE median (nb 13)")
    gap(); cols = st.columns(6)
    for i, c in enumerate(cols): c.image(str(AS / f"gallery_{i}.jpg"))
    st.caption("Six bills from the held-back test set: scans and phone photos, short and long.")
    gap(); st.markdown("**Reading the text is the first hurdle.** The same photo, read by standard OCR and by our deep-learning OCR:")
    o = jload(EVD / "ocr_example.json"); c1, c2 = st.columns([1, 2])
    c1.image(str(AS / "ocr_example.jpg"), width=250)
    c2.markdown(f"**What the bill says**  \n`{o['true']}`")
    c2.markdown(f"**Standard OCR** ({o['recall_tesseract']:.0%} of words right)  \n`{o['tesseract'] or '(nothing usable)'}`")
    c2.markdown(f"**Our deep-learning OCR** ({o['recall_doctr']:.0%} of words right)  \n`{o['doctr']}`")
    st.caption("This photo shows the largest difference among development photos. On average, standard OCR reads 41% of words on photos and ours 91%.")
    hood("- **Data:** SROIE (ICDAR 2019; 987 Malaysian receipts; supplier, date, total) and CORD v2 (1,000 Indonesian receipt photos with line items). Fixed splits, seed 2026: train 1,026 · dev 200 · calib 300 · held-back test 461.\n"
         "- **A data problem we found and fixed:** the public SROIE copy cut each text line at its first comma (5% of lines, 6.7% of characters lost). We rebuilt it from the original competition files.\n"
         "- **Labels:** SROIE answers were located on the page by fuzzy matching (supplier 985/987, date 979, total 986), then transferred to the OCR words (93–100% coverage).\n"
         "- **Why these datasets:** they are the largest public labelled receipt sets, with English-script, thermal-paper retail bills much like Indian ones. Indian bills are tested in the live demo.")

def c3_today():
    chapter("Chapter 3 · Today's method and why it falls short", "Keyword rules get fewer than one bill in five completely right",
            "The usual approach: run OCR on the bill, then apply hand-written rules such as 'take the number on the line that says TOTAL'.")
    e = ext_table(); post = posting_rows(); b = post[post.System == "Today's keyword rules"].iloc[0]
    k = st.columns(3)
    kpi(k[0], f"{e.iloc[0]['doc accuracy']:.1%}", "of bills with every key field right", "held-back test set, 461 bills (nb 10)", "burg")
    kpi(k[1], f"{b['Errors among posted']:.0%}", "of bills that pass basic checks (required fields found, totals add up) are still wrong, so none can safely be posted automatically", "held-back test set (nb 10)", "burg")
    kpi(k[2], f"{e.iloc[1]['doc accuracy']:.1%}", "with our much better OCR underneath: no meaningful change (p = 0.69)", "held-back test set, McNemar test (nb 10)", "grey")
    quote("Reading the text is not the main problem. Knowing which number means what is.")
    fo = csv(EVD / "field_outcomes_test.csv"); fo["Field"] = fo.field.map(FIELD) + " (" + fo.source + ")"
    m = fo.melt(id_vars=["system", "Field"], value_vars=["correct", "wrong value", "not found"], var_name="Outcome", value_name="share")
    fig = px.bar(m, x="share", y="Field", color="Outcome", facet_col="system", orientation="h", color_discrete_map={"correct": NAVY, "wrong value": BURG, "not found": GREY},
                 title="What happens to each field on the held-back test set")
    fig.for_each_annotation(lambda a_: a_.update(text=a_.text.split("=")[-1]))
    fig.update_layout(xaxis_tickformat=".0%", xaxis2_tickformat=".0%", height=360, legend_title=""); st.plotly_chart(fig)
    st.markdown("**Examples where the rules went wrong** (held-back test set):")
    bf = csv(EVD / "baseline_failures_test.csv"); bf["field"] = bf.field.map(FIELD)
    st.dataframe(bf.rename(columns={"receipt": "Bill", "field": "Field", "rule-based read": "Keyword rules read", "truth": "Actual", "our pipeline": "Our pipeline read"}), hide_index=True)
    hood("Baseline exactly as specified in the project requirements: regular expressions over raw Tesseract 5 OCR. Supplier = first mostly-letters line; date = first date pattern; "
         "total = search from the bottom for 'grand/rounded/nett total … total' (never subtotal), else the largest amount; no line items. "
         "With docTR OCR instead: 18.9% → 20.0%, exact McNemar p = 0.69 (53 vs 48 discordant bills).")

def c4_idea():
    chapter("Chapter 4 · Our approach", "Post a bill only when we are sure. Pre-fill the rest for a person to check.",
            "Each bill ends in one of three outcomes, and each decision comes with a reason that a clerk or an auditor can read.")
    k = st.columns(3)
    kpi(k[0], "Post", "Confident enough: goes straight to the ledger", "no human time needed", note=True)
    kpi(k[1], "Review", "A clerk checks fields that are already filled in, and sees why it was flagged", "about 1 minute instead of 4 (our assumption)", "grey", note=True)
    kpi(k[2], "Retake", "The photo is too blurred, dark or washed out to trust", "a few seconds, instead of a wrong entry", "burg", note=True)
    gap()
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="transparent"; node [shape=box, style="filled", fillcolor="#f5f6f8", color="#1f3a5f", fontname="Times-Roman", fontsize=13, margin="0.2,0.12"]; edge [color="#6b7280"];
     photo [label="Bill photo\\nor scan", fillcolor="#ffffff"];
     l1 [label="1. Photo check\\n(CNN)"]; l2 [label="2. Text reading\\n(deep-learning OCR: CNN + RNN)"];
     l3 [label="3. Field understanding\\ndocument model (deep neural network)\\n+ second-opinion model (RNN)"];
     l4 [label="4. Accounting checks\\n+ supplier lookup"]; l5 [label="5. Decision rule\\nmodels agree + confidence dial"];
     post [label="Post to ledger", fillcolor="#e3e8f0"]; review [label="Review, pre-filled\\nwith the reason", fillcolor="#ffffff"]; retake [label="Retake photo", fillcolor="#ffffff"];
     photo -> l1 -> l2 -> l3 -> l4 -> l5 -> post; l1 -> retake [style=dashed]; l5 -> review [style=dashed]; }""")
    q = csv(RESULTS / "quality_test.csv").iloc[0]; o = csv(RESULTS / "ocr_comparison_dev.csv"); e = ext_table()
    ch = csv(EVD / "checks_evidence_dev.csv").set_index("check"); hard = ch.loc[["mandatory_present", "total_reconciles"]]
    vt = csv(EVD / "vendor_threshold_dev.csv"); vt["threshold"] = vt["threshold"].astype(str); vt = vt.set_index("threshold")
    st.dataframe(pd.DataFrame([
        ["1. Photo check", "CNN", "Stops unusable photos before they turn into wrong entries", f"{q.test_accuracy:.1%} of photos classified correctly; {q.false_rejection:.1%} of good photos wrongly rejected"],
        ["2. Text reading", "CNN + RNN", "Reads each word and where it sits on the page", f"{o['docTR word recall'].mean():.0%} of words read correctly, against {o['Tesseract word recall'].mean():.0%} for standard OCR (average of scans and photos, development set)"],
        ["3. Document understanding model", "Deep neural network", "Works out which words are the supplier, date, tax, total and line items", f"{e.loc['5 LayoutLMv3 + vendor master', 'doc accuracy']:.0%} of unseen bills fully right (with supplier lookup)"],
        ["3. Second-opinion model", "RNN", "Reads the same bill independently; disagreement is a warning", f"{e.loc['3 BiLSTM-CRF + vendor master', 'doc accuracy']:.0%} fully right on its own (with supplier lookup)"],
        ["4. Accounting checks", "Rules", "Flags missing fields and totals that don't add up", f"'required fields' caught {int(hard.loc['mandatory_present', 'catches (fails on wrong)'])} wrong bills ({int(hard.loc['mandatory_present', 'false alarms (fails on correct)'])} false alarm); 'totals add up' caught {int(hard.loc['total_reconciles', 'catches (fails on wrong)'])} ({int(hard.loc['total_reconciles', 'false alarms (fails on correct)'])} false alarm), on 200 development bills"],
        ["4. Supplier lookup", "Retrieval", "Matches a misspelt supplier name to the approved supplier list", f"supplier accuracy {vt.loc['no lookup', 'Document model']:.0%} → {vt.loc['0.7', 'Document model']:.0%} (development set)"],
        ["5. Decision rule", "Statistics", "Posts only when both models agree and confidence clears the dial", "the only design whose observed errors stayed within every ceiling on unseen bills (chapter 6)"]],
        columns=["Stage", "Technique", "What it does", "Evidence"]), hide_index=True)
    st.caption("There is no generative AI in the pipeline. The second-opinion model provides the independent check, at no cost per bill, without internet, and without data leaving the company.")

def c5_how():
    chapter("Chapter 5 · How each stage works", "Each stage has to earn its place", "One tab per stage, with the evidence for it.")
    t = st.tabs(["1. Photo check", "2. Text reading", "3. Field understanding", "4. Checks and supplier lookup", "5. Decision rule"])
    with t[0]:
        st.markdown("The model learned from good bills that we deliberately blurred, darkened or washed out. A bad photo is sent back for a retake before anything is read.")
        st.image(str(RESULTS / "quality_examples.png"))
        q = csv(RESULTS / "quality_test.csv").iloc[0]; k = st.columns(2)
        kpi(k[0], f"{q.test_accuracy:.1%}", "of good and damaged photos classified correctly", "461 test bills × 4 versions (nb 12)")
        kpi(k[1], f"{q.false_rejection:.1%}", "of genuinely good photos wrongly sent back", "461 untouched test bills (nb 12)", "grey")
        st.dataframe(csv(RESULTS / "quality_confusion.csv", index_col=0))
        hood("MobileNetV3-Small (CNN pretrained on ImageNet, about 2.5M parameters), fine-tuned for 4 epochs on the Mac GPU to four classes: good, blurry, dark, glare. Damage is re-drawn at random every epoch. Limitation: the damage is simulated; real bad photos still need to be added.")
    with t[1]:
        o = csv(RESULTS / "ocr_comparison_dev.csv").rename(columns={"source": "Bills", "Tesseract word recall": "Standard OCR: words right", "docTR word recall": "Our OCR: words right",
                                                                     "Tesseract sec/receipt": "Standard OCR: seconds", "docTR sec/receipt": "Our OCR: seconds"})
        o["Bills"] = o["Bills"].map({"sroie": "Scans (Malaysia)", "cord": "Phone photos (Indonesia)"})
        st.dataframe(o, hide_index=True)
        st.markdown("Our OCR reads phone photos about as well as scans. Standard OCR loses more than half the words on photos, which matters when bills arrive from a phone.")
        hood("docTR: DBNet (ResNet-50 CNN) finds the word boxes; CRNN (VGG-16 CNN feeding a bidirectional LSTM, CTC decoding) reads each word. Pretrained weights. Standard OCR = Tesseract 5.")
    with t[2]:
        st.markdown("The document model looks at each word **together with its position on the page and the image**, and labels it: supplier, date, subtotal, tax, total, item, quantity, amount, or nothing. "
                    "The second-opinion model, a different kind of network, does the same thing independently.")
        e = ext_table(); c1, c2 = st.columns(2)
        c1.image(str(AS / "tagged_0.jpg"), caption="What the model learns: each coloured box is a labelled field")
        c2.image(str(AS / "tagged_1.jpg"), caption="Line items: names, quantities and amounts")
        k = st.columns(3)
        kpi(k[0], f"{e.loc['5 LayoutLMv3 + vendor master', 'doc accuracy']:.1%}", "document model (with supplier lookup): bills fully right", "held-back test set (nb 10)")
        kpi(k[1], f"{e.loc['3 BiLSTM-CRF + vendor master', 'doc accuracy']:.1%}", "second-opinion model (with supplier lookup): bills fully right", "held-back test set (nb 10)", "grey")
        kpi(k[2], f"{e.loc['Ceiling: true tags on docTR words', 'doc accuracy']:.1%}", "approximate upper limit with this OCR (correct labels applied to OCR words)", "held-back test set (nb 10)", "grey")
        c = st.columns(2)
        b = csv(RESULTS / "bilstm_training_log.csv")
        c[0].plotly_chart(px.line(b, x="epoch", y=["train_loss", "dev_loss"], title="Second-opinion model: stops improving after epoch 7", height=300).update_layout(legend_title=""))
        log = pd.DataFrame(jload(RESULTS / "layoutlmv3_training_log.json")); tr, ev = log.dropna(subset=["loss"]), log.dropna(subset=["eval_loss"])
        f = go.Figure([go.Scatter(x=tr.epoch, y=tr.loss, name="training"), go.Scatter(x=ev.epoch, y=ev.eval_loss, name="development")])
        f.update_layout(title="Document model: best at epoch 3", height=300, xaxis_title="epoch"); c[1].plotly_chart(f)
        hood("- **Document model:** LayoutLMv3-base (Microsoft; a transformer over text, 2-D position and image patches), fine-tuned on a Colab T4 GPU for 10 epochs, keeping epoch 3 (lowest development loss). Long bills are split into overlapping 500-token windows. Licence CC BY-NC-SA, fine for coursework.\n"
             "- **Second opinion:** BiLSTM-CRF written from scratch (word embeddings + character CNN + 13 layout features → two-layer bidirectional LSTM → CRF with Viterbi decoding), 1.09M parameters, keeping epoch 7.\n"
             "- Both were trained on OCR output (what they see in use) plus clean text. A shared decoder turns word labels into fields; given the correct labels on clean text it scores 99.5% (development set).")
    with t[3]:
        ch = csv(EVD / "checks_evidence_dev.csv"); ch["check"] = ch.check.map(CHECKNAME)
        st.markdown("These are the checks an accounts clerk makes by eye. Two of them are strong evidence of an error; the others raise too many false alarms and are used only lightly.")
        st.dataframe(ch.rename(columns={"check": "Check", "applies to": "Bills it applies to", "catches (fails on wrong)": "Wrong bills caught", "false alarms (fails on correct)": "False alarms"}), hide_index=True)
        vm = jload(EVD / "vendor_master.json"); vt = csv(EVD / "vendor_threshold_dev.csv")
        st.markdown(f"**Supplier lookup.** A misread name such as *MR. D.I.Y. (M) SON BHD* is matched to the approved supplier *MR. D.I.Y. (M) SDN BHD*. "
                    f"The list holds {vm['master_size']} past suppliers; {vm['dev_known']} of {vm['dev_n']} development bills came from a known one.")
        m = vt.melt(id_vars="threshold", var_name="Model", value_name="Supplier accuracy"); m["threshold"] = m["threshold"].astype(str)
        fig = px.line(m, x="threshold", y="Supplier accuracy", color="Model", markers=True, title="Supplier accuracy by how strict the match is (0.7 chosen)", height=320)
        fig.update_layout(yaxis_tickformat=".0%"); st.plotly_chart(fig)
        hood("Checks return pass, fail or not applicable, with currency-aware tolerances (₹1, RM 0.05, Rp 100). Supplier lookup: character 2–4-gram TF-IDF vectors and cosine similarity; the threshold was chosen on development data (too loose a match sends new suppliers to the wrong name).")
    with t[4]:
        ag = csv(EVD / "agreement_test.csv"); a_ = ag[ag.agree == True].iloc[0]; d_ = ag[ag.agree == False].iloc[0]
        st.markdown("**The rule:** post only if the required fields are present, the totals add up, both models agree, and the least confident field clears the **dial**. Otherwise send for review, with the reason.")
        k = st.columns(2)
        kpi(k[0], f"{a_.accuracy:.0%}", f"of bills are fully right when the two models agree ({int(a_.receipts)} bills)", "held-back test set (nb 13)")
        kpi(k[1], f"{d_.accuracy:.0%}", f"when they disagree ({int(d_.receipts)} bills)", "held-back test set (nb 13)", "burg")
        df = dial_table()
        dial = st.slider("Confidence dial (higher is stricter)", float(df.dial.min()), 1.0, DIAL5, 0.001, format="%.3f")
        st.caption("Starts at the setting chosen on calibration data for a 5% ceiling. Moving it only explores the test results; nothing is re-tuned.")
        r = nearest(df, dial); n = int(round(r.touchless * N_TEST)); e_ = int(round(r.err_posted * n))
        k = st.columns(4)
        kpi(k[0], f"{r.touchless:.0%}", f"posted without review ({n} of {N_TEST})", "held-back test set")
        kpi(k[1], f"{(e_ / n if n else 0):.1%}", f"errors among posted bills ({e_})", "held-back test set", "grey")
        kpi(k[2], f"at most {cp_upper(e_, n):.1%}" if n else "—", "true error rate, with 95% confidence", "one-sided Clopper-Pearson bound, held-back test set", "grey")
        kpi(k[3], f"{r.acc_reviewed:.0%}", "of bills sent for review are already fully filled in correctly", "held-back test set", "grey")
        s = df.sort_values("touchless")
        f = go.Figure([go.Scatter(x=s.touchless, y=s.err_posted, name="our pipeline", line=dict(color=NAVY, width=3)),
                       go.Scatter(x=[r.touchless], y=[r.err_posted], mode="markers", marker=dict(size=13, color=BURG), name="current dial")])
        for c in (0.02, 0.05, 0.10): f.add_hline(y=c, line_dash="dot", line_color=GREY, annotation_text=f"{c:.0%} ceiling")
        f.update_layout(title="Posting more bills means accepting more risk; the dial sets the balance", xaxis_title="share posted without review",
                        yaxis_title="errors among posted", xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=380); st.plotly_chart(f)
        rr = csv(EVD / "review_reasons_test.csv"); rr["reason"] = rr.reason.map(REASON)
        st.plotly_chart(px.bar(rr, x="share", y="reason", color="dial", barmode="group", orientation="h", title="Why bills are sent for review (a bill can have several reasons)", height=330)
                        .update_layout(xaxis_tickformat=".0%", legend_title="", yaxis_title=""))
        hood("The dial was set on a separate 300-bill calibration set and checked once on the held-back test set. The 95% bound is a one-sided Clopper–Pearson interval. "
             "We also tried a learned calibrator (logistic regression on about 20 signals); with only 36 development errors it over-fitted and was hard to audit, so we kept the transparent rule.")

def c6_results():
    chapter("Chapter 6 · Results on bills the system had never seen", "From one bill in five right to three in four",
            "These 461 bills were set aside at the start and used once, after every design decision had been frozen.")
    e = ext_table(); lab = [ROWNAME[i] for i in e.index]
    col = [BURG, GREY, "#5b6b82", "#5b6b82", NAVY, NAVY, LIGHT]
    fig = go.Figure(go.Bar(x=e["doc accuracy"], y=lab, orientation="h", marker_color=col, text=[f"{v:.0%}" for v in e["doc accuracy"]], textposition="outside",
                           error_x=dict(type="data", symmetric=False, array=e.hi - e["doc accuracy"], arrayminus=e["doc accuracy"] - e.lo, color="#6b7280")))
    fig.update_layout(title="Bills with every key field right (lines show the 95% plausible range)", xaxis_tickformat=".0%", xaxis_range=[0, 1],
                      yaxis={"categoryorder": "array", "categoryarray": lab[::-1]}, height=420); st.plotly_chart(fig)
    st.caption("Fully right = supplier, date and total for the Malaysian bills; subtotal, tax and total for the Indonesian bills (their supplier and date are blurred for privacy). Scored against each dataset's official answers.")
    sig = csv(RESULTS / "final_test_significance.csv"); s1, s2 = sig.iloc[0], sig.iloc[2]
    k = st.columns(3)
    kpi(k[0], f"{int(s1['only A right'])} vs {int(s1['only B right'])}", "bills only our pipeline got right, against bills only the keyword rules got right", "significant, p < 0.0001 (McNemar)")
    kpi(k[1], f"{int(s2['only A right'])} vs {int(s2['only B right'])}", "document model against second-opinion model", "significant, p < 0.0001 (McNemar)", "grey")
    kpi(k[2], f"{e.loc['Ceiling: true tags on docTR words', 'doc accuracy'] - e.loc['5 LayoutLMv3 + vendor master', 'doc accuracy']:.0%}",
        "gap to the upper limit set by OCR: most remaining errors come from reading, not from understanding", "held-back test set (nb 10)", "grey")
    gap(); st.markdown("**Can it be trusted to post on its own?** The dial was set on separate data, then checked on these bills:")
    pr = posting_rows(); pr = pr[pr.System != "Today's keyword rules"]
    st.dataframe(pr.style.format({"Posted without review": "{:.0%}", "Errors among posted": "{:.1%}", "95% upper bound on errors": "{:.1%}"}), hide_index=True)
    quote("On their own, each model went above the agreed ceiling at one or more settings on new bills. Requiring the two to agree kept observed errors within every ceiling.")
    st.caption("Honest note: with 461 test bills, the 95% upper bound is below the ceiling only at 10% (9.1%). At 2% and 5% the observed errors are within the ceiling, but proving it statistically needs more audited bills.")
    tx = csv(EVD / "error_taxonomy_dev.csv")
    st.plotly_chart(px.bar(tx, x="receipts", y="error type", orientation="h", title="What still goes wrong when both models agree (development bills)", height=280).update_layout(yaxis_title="", xaxis_title="bills"))
    hood("Significance: exact McNemar test on paired bill-level outcomes. Plausible ranges: 2,000-sample bootstrap. 'Fully right' means supplier, date and total (Malaysian bills) or subtotal, tax and total (Indonesian bills), with amounts within 0.01 and names at least 90% similar.")

def c7_econ():
    chapter("Chapter 7 · Economics", "What it is worth, in rupees per bill",
            "Change the assumptions with the sliders; every figure recalculates. Automation levels come from the held-back test set.")
    a = cost.load(); c = st.columns(3)
    a["clerk_monthly_salary"] = c[0].slider("AP executive salary (₹ per month)", 15000, 60000, int(a["clerk_monthly_salary"]), 1000)
    a["manual_minutes"] = c[0].slider("Minutes to key one bill", 1.0, 10.0, float(a["manual_minutes"]), 0.5)
    a["review_minutes"] = c[1].slider("Minutes to check a pre-filled bill", 0.25, 5.0, float(a["review_minutes"]), 0.25)
    a["cost_per_error"] = c[1].slider("Cost of fixing one wrong entry (₹)", 50, 2000, int(a["cost_per_error"]), 50)
    a["invoices_per_month"] = c[2].slider("Bills per month", 1000, 100000, int(a["invoices_per_month"]), 1000)
    a["human_error_rate"] = c[2].slider("Manual keying error rate", 0.0, 0.05, float(a["human_error_rate"]), 0.005)
    cc, df = cost.compute_costs(a), dial_table().copy()
    df["Rs"] = [cost.per_invoice(a, r.touchless, r.err_posted, r.acc_reviewed, cc["own"], a["own_fixed_monthly"], a["own_one_time"])["total"] for r in df.itertuples()]
    cal = csv(RESULTS / "cost_vs_dial_calib.csv")
    cal["Rs"] = [cost.per_invoice(a, r.touchless, r.err_posted, r.acc_reviewed, cc["own"], a["own_fixed_monthly"], a["own_one_time"])["total"] for r in cal.itertuples()]
    best = nearest(df, float(cal.loc[cal.Rs.idxmin(), "dial"])); man = man_cost(a)
    base_acc = csv(EV / "baseline_regex_test_perdoc.csv").doc_correct.mean()
    reg = cost.per_invoice(a, 0, 0, base_acc, cc["own"], a["own_fixed_monthly"], a["own_one_time"])["total"]
    buy = lambda k_: cost.per_invoice(a, best.touchless, best.err_posted, best.acc_reviewed, cc[k_], a["buy_fixed_monthly"], a["buy_one_time"])["total"]
    npv = cost.npv_vs_manual(a, best.Rs, man, a["own_one_time"]); be_err = a["review_minutes"] * cost.rs_per_minute(a) / a["cost_per_error"]
    k = st.columns(4)
    kpi(k[0], f"₹{man:.2f}", "manual keying, per bill", "cost model", "grey")
    kpi(k[1], f"₹{best.Rs:.2f}", f"our pipeline at its cheapest setting, chosen on calibration data ({best.Rs / man - 1:.0%})", "held-back test set (nb 11)", "" if best.Rs < man else "burg")
    kpi(k[2], f"₹{npv['NPV 3y (Rs)'] / 1e5:.1f} lakh", f"3-year net present value against manual keying; payback in {npv['payback (months)'] or '—'} months", "cost model, 12% discount rate (nb 11)")
    kpi(k[3], f"{be_err:.1%}", "auto-posting pays only for bills whose error risk is below this (review cost ÷ error cost)", "cost model (nb 11)", "grey")
    opts = {"Manual keying": man, "Keyword rules (everything reviewed)": reg, f"Our pipeline ({best.touchless:.0%} posted, rest pre-filled)": best.Rs,
            "Buy: AWS Textract, same automation": buy("textract"), "Buy: Google Gemini API, same automation": buy("gemini")}
    c1, c2 = st.columns(2)
    f = go.Figure(go.Bar(x=list(opts.values()), y=list(opts.keys()), orientation="h", text=[f"₹{v:.2f}" for v in opts.values()], textposition="outside",
                         marker_color=[GREY, BURG, NAVY, "#c9ced6", "#c9ced6"]))
    f.update_layout(title="Cost per bill, all-in", height=360, xaxis_title="₹ per bill", yaxis={"categoryorder": "array", "categoryarray": list(opts)[::-1]}); c1.plotly_chart(f)
    s = df.sort_values("touchless")
    g = go.Figure([go.Scatter(x=s.touchless, y=s.Rs, name="our pipeline", line=dict(color=NAVY, width=3)),
                   go.Scatter(x=[best.touchless], y=[best.Rs], mode="markers", marker=dict(size=13, color=BURG), name="cheapest setting")])
    g.add_hline(y=man, line_dash="dot", line_color=GREY, annotation_text="manual keying")
    g.update_layout(title="Posting more is not always cheaper, because errors cost money", xaxis_title="share posted without review", yaxis_title="₹ per bill",
                    xaxis_tickformat=".0%", height=360); c2.plotly_chart(g)
    own_fix = a["own_fixed_monthly"] + a["own_one_time"] / a["horizon_months"]; buy_fix = a["buy_fixed_monthly"] + a["buy_one_time"] / a["horizon_months"]
    quote("Most of the saving comes from pre-filling: one minute to check instead of four to type. Posting without review adds value only where the error risk is below the break-even line.")
    c = st.columns(2)
    card(c[0], "Build or buy?", [f"Our machine cost is an estimated ₹{cc['own']:.3f} per bill (3 seconds on a ₹20/hour cloud server); a pay-per-page service is about ₹{cc['textract']:.2f}",
                                  f"Building pays off above roughly {(own_fix - buy_fix) / (cc['textract'] - cc['own']):,.0f} bills a month",
                                  "Building also keeps data within the company and avoids lock-in to one vendor", "The buy bars generously assume the service matches our automation level"])
    card(c[1], "Which assumptions matter most", ["Minutes to key a bill and the AP salary move the answer most (sensitivity analysis, nb 11)",
                                                  "Next: a stopwatch study of manual keying and two or three interviews with AP practitioners",
                                                  "Salaries and API prices are sourced; minutes and error cost are our assumptions"], "grey")
    with st.expander("Sources and assumptions"):
        for s_ in jload(EVD / "external_sources.json"):
            if s_["group"] in ("Prices", "India"): st.markdown(f"- {s_['claim']} — [{s_['source']}]({s_['url']})")

# ---------- live demo (needs the models on the presenter's laptop) ----------
def models_ready(): return (MODELS / "bilstm_crf.pt").exists() and (MODELS / "quality_cnn.pt").exists()

@st.cache_resource(show_spinner="Loading models (about 20 seconds the first time)…")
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
    chapter("Chapter 8 · Live demo", "Scan a bill", "The photo is processed on this laptop only, with no cloud service. Extracted fields go into a local demo ledger that is cleared after the session. Please avoid bills with personal details.")
    if not models_ready():
        st.info("The live demo runs on the presenter's laptop. The models (about 600 MB) are too large for this free hosting, so this online copy shows every other chapter."); return
    url = st.text_input("Public link for phones (paste the tunnel address)", value=st.session_state.get("pub_url", ""))
    if url:
        import qrcode, io
        st.session_state["pub_url"] = url; b = io.BytesIO(); qrcode.make(url).save(b)
        st.columns([1, 3])[0].image(b.getvalue(), caption="Scan to open on your phone", width=190)
    c1, c2 = st.columns(2)
    locale = c1.selectbox("Bill from", ["IN", "MY", "ID"], format_func={"IN": "India (₹)", "MY": "Malaysia (RM)", "ID": "Indonesia (Rp)"}.get)
    dial = c2.slider("Confidence dial", 0.80, 1.0, DIAL5, 0.005, format="%.3f")
    kind = st.radio("Document type (sets which fields must be present before posting)", ["Supplier bill: supplier, date and total required", "Itemised till receipt: subtotal, tax and total required"], horizontal=True)
    profile = "live" if kind.startswith("Supplier") else "cord"
    f = st.file_uploader("Photograph a bill (on a phone this opens the camera)", type=["jpg", "jpeg", "png", "heic", "heif", "webp"])
    if f is None: return
    key = f"{f.name}-{f.size}-{locale}-{profile}"
    if st.session_state.get("last_key") != key:
        from PIL import Image, ImageOps
        pipe = get_pipe(); img = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); img.thumbnail((2000, 2000))
        with st.spinner("Reading the bill…"): res = pipe.run(img, locale=locale, dial=dial, profile=profile)
        st.session_state["last_key"], st.session_state["res"] = key, res; log_scan(res)
    res = st.session_state["res"]
    from p2l.gate import decide
    from p2l.pipeline import highlight
    from p2l.features import same
    decision, reasons = decide(res["signals"], dial) if "signals" in res else (res["decision"], res["reasons"])
    if decision == "POST": st.success("**Posted to the ledger.** No review needed.")
    elif decision == "REVIEW": st.warning("**Sent for review, pre-filled.** Reason: " + "; ".join(reasons))
    else: st.error("**Please retake the photo.** " + "; ".join(reasons))
    c1, c2 = st.columns(2)
    c1.image(highlight(res), caption=f"photo quality: {res['quality']}")
    if "fields" in res:
        p, q = res["fields"], res["second"]
        names = [("vendor_name", "Supplier"), ("invoice_date", "Date"), ("subtotal", "Subtotal"), ("total_tax", "Tax"), ("discount", "Discount"), ("other_charges", "Service charge"), ("total", "Total")]
        c2.dataframe(pd.DataFrame([{"Field": lab, "Value": "" if p.get(k_) is None else str(p.get(k_)), "Model confidence": p["_conf"].get(k_),
                                    "Reading confidence": p["_ocr_conf"].get(k_), "Second opinion agrees": "yes" if same(k_, p.get(k_), q.get(k_)) else "no"} for k_, lab in names]), hide_index=True)
        if p.get("line_items"):
            c2.markdown("**Line items**"); c2.dataframe(pd.DataFrame(p["line_items"]).drop(columns="conf", errors="ignore"), hide_index=True)
    c2.markdown("**Seconds per stage**"); c2.dataframe(pd.Series(res["timings"]).round(2).rename("seconds"))

def c9_ledger():
    chapter("Chapter 9 · Live ledger", "Every scan from every phone", "Updates every three seconds.")
    @st.fragment(run_every=3)
    def live():
        con = db(); df = pd.read_sql("SELECT * FROM ledger ORDER BY ts DESC", con); con.close()
        if df.empty: st.info("No scans yet. Open the live demo on a phone."); return
        k = st.columns(4)
        kpi(k[0], f"{len(df)}", "bills scanned", "this session", note=True); kpi(k[1], f"{(df.decision == 'POST').mean():.0%}", "posted without review", "this session", note=True)
        kpi(k[2], f"{(df.decision == 'REVIEW').mean():.0%}", "sent for review, pre-filled", "this session", "grey", note=True); kpi(k[3], f"{df.seconds.median():.1f} s", "median time per bill", "this session", "grey", note=True)
        df["time"] = pd.to_datetime(df.ts, unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%H:%M:%S")
        st.dataframe(df[["time", "decision", "vendor", "date", "total", "tax", "items", "quality", "seconds", "reasons"]], hide_index=True)
    live()
    if st.button("Clear ledger"):
        con = db(); con.execute("DELETE FROM ledger"); con.commit(); con.close(); st.rerun()

def c10_gov():
    chapter("Chapter 10 · Governance, limitations and next steps", "How a finance team would run this safely", "Deciding what to automate is a control decision as much as a technical one.")
    c = st.columns(3)
    card(c[0], "Controls (proposed)", ["Every decision is logged: model version, dial setting, signals, reason and reviewer", "Bills above a set value are always reviewed",
                            "Duplicate check on supplier, bill number and amount", "Posting and payment approval stay with different people"])
    card(c[1], "Data protection under the DPDP Act, 2023 (proposed)", ["All processing on the company's own machines; no external AI service", "Bill images used only for this purpose, with consent where personal data is involved",
                                                    "Images deleted after posting; fields kept as accounting law requires"])
    card(c[2], "Rollout (proposed)", ["Four weeks in shadow mode: the system predicts, people still post", "Then automatic posting for low-value bills only",
                           "Widen only while audited errors stay under the ceiling", "A weekly sample of posted bills is audited; the dial is reviewed every quarter"])
    gap(); c = st.columns(3)
    card(c[0], "People", ["AP executives move from typing to checking and resolving exceptions", "The team's measure changes from bills keyed to exceptions resolved",
                          "Every correction a reviewer makes becomes new training data"], "grey")
    card(c[1], "Limitations", ["Trained on Malaysian and Indonesian retail bills; Indian GST invoices need an Indian labelled set",
                               "Proving error rates as low as 2% needs larger audited samples", "The photo check learned from simulated damage",
                               "Labour minutes and error cost still need field measurement"], "burg")
    card(c[2], "Next steps", ["Build an Indian bill dataset from reviewer corrections", "Read the QR code on GST e-invoices for an exact, instant path",
                              "Connect to the company's supplier master, keyed on GSTIN", "Post directly into Tally or SAP", "Indian pilot: 25 labelled Indian bills with measured keying time", "Test the photo check on real blurred, dark and glare shots", "Interviews with AP practitioners to replace cost assumptions"], "grey")
    quote("Post automatically only when sure, explain every bill that is not posted, and let the cost of an error set how cautious the system is.")

def c11_evidence():
    chapter("Appendix · Evidence", "Where every number comes from", "All code and outputs are in the project repository, notebooks 00 to 13.")
    st.dataframe(pd.DataFrame([
        ["Data, splits, label coverage, the SROIE comma fix", "00–02, 05", "rebuilt by notebooks 00–02 (raw data not uploaded) · results/projection_coverage.csv"],
        ["Keyword-rule baseline", "03", "results/eval/baseline_regex_*"], ["OCR comparison", "04", "results/ocr_comparison_dev.csv"],
        ["Upper limits and decoder check", "05", "results/eval/ceiling_*"], ["Document model training", "06 (Colab GPU)", "results/layoutlmv3_training_log.json"],
        ["Second-opinion model training", "07", "results/bilstm_training_log.csv"], ["Predictions on development, calibration and test sets", "08", "results/preds/*.json"],
        ["Checks, supplier lookup, decision rule, dial settings", "09", "configs/trust.json · results/gate_*"], ["Held-back test results and significance", "10", "results/final_test_*.csv"],
        ["Cost per bill, NPV, sensitivity, cheapest dial", "11", "results/cost_*.csv · configs/cost.json"], ["Photo check model", "12", "results/quality_*.csv"],
        ["Figures prepared for this dashboard", "13", "results/evidence/*"]], columns=["Claim", "Notebook", "File"]), hide_index=True)
    st.markdown("**External sources**")
    st.dataframe(pd.DataFrame(jload(EVD / "external_sources.json")), hide_index=True, column_config={"url": st.column_config.LinkColumn("link")})

CHAPTERS = {"Overview": c0_overview, "1. Why it matters": c1_why, "2. Why it is hard": c2_hard, "3. Today's method": c3_today,
            "4. Our approach": c4_idea, "5. How it works": c5_how, "6. Results": c6_results, "7. Economics": c7_econ,
            "8. Live demo": c8_demo, "9. Live ledger": c9_ledger, "10. Governance": c10_gov, "Appendix: evidence": c11_evidence}
NAMES = list(CHAPTERS)
st.sidebar.markdown("**Paper to Ledger**"); st.sidebar.caption("AAIML · Group 6 · IIM Visakhapatnam")
st.sidebar.radio("Chapters", NAMES, key="page")
CHAPTERS[st.session_state.page]()
i = NAMES.index(st.session_state.page)
if i < len(NAMES) - 1:
    gap(); st.button(f"Next: {NAMES[i + 1]}", type="primary", on_click=lambda: st.session_state.update(page=NAMES[i + 1]))
