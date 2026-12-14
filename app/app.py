"""Paper to Ledger: presentation dashboard + live phone demo.
Run from the project folder:  streamlit run app/app.py --server.address 0.0.0.0"""
import os, json, sqlite3, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
from p2l.paths import RESULTS, CONFIGS, DATA
from p2l import cost
from p2l.calibrate import cp_upper

st.set_page_config(page_title="Paper to Ledger", page_icon="🧾", layout="wide")
EV, N_TEST = RESULTS / "eval", 461
TRUST = json.load(open(CONFIGS / "trust.json")); DIAL5 = float(TRUST["dials"]["D"]["5%"])
FIELDS = [("vendor_name", "Vendor"), ("invoice_date", "Date"), ("subtotal", "Subtotal"), ("total_tax", "Tax"),
          ("discount", "Discount"), ("other_charges", "Service charge"), ("total", "Total")]
CONSENT = ("Demo notice: your photo is processed **on this laptop only** (no cloud AI service). Extracted fields are kept in a "
           "local demo ledger and deleted after the session. Please avoid bills showing personal details.")
DOT = """digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica", fontsize=11];
 photo [label="Phone photo / scan", fillcolor="#ffffff"];
 l1 [label="L1 · CNN quality gate\\nMobileNetV3: good / blurry / dark / glare"];
 l2a [label="L2a · OCR\\ndocTR: DBNet (CNN) + CRNN (CNN + BiLSTM)"];
 l2b [label="L2b · Extraction\\nLayoutLMv3 (transformer DNN)\\n+ BiLSTM-CRF (RNN)"];
 l3 [label="L3 · Accounting checks\\n+ vendor master (retrieval)"];
 l4 [label="L4 · Posting rule\\nagreement + confidence dial"];
 post [label="POST to ledger", fillcolor="#d9f2d9"]; review [label="Human review\\n(pre-filled, with reasons)", fillcolor="#fde2c8"];
 retake [label="Retake photo", fillcolor="#f8d7da"];
 photo -> l1 -> l2a -> l2b -> l3 -> l4 -> post; l1 -> retake [style=dashed]; l4 -> review [style=dashed]; }"""

def csv(name, **k): return pd.read_csv(RESULTS / name, **k)
def nearest(df, dial): return df.iloc[(df.dial - dial).abs().argmin()]

@st.cache_data
def dial_table(): return csv("cost_vs_dial_test.csv")

@st.cache_data
def docs_cached():
    from p2l.prep import load_docs
    return load_docs()

# ---------------- pages ----------------
def page_problem():
    st.title("🧾 Paper to Ledger: invoice & receipt understanding at scale")
    st.markdown("**Selective automation:** extract vendor, date, tax, total and line items from any receipt; "
                "**auto-post only what we are sure of**; send the rest to a clerk *pre-filled, with the reason*.")
    ext = csv("final_test_extraction.csv", index_col=0); base, ours = ext.iloc[0], ext.loc["5 LayoutLMv3 + vendor master"]
    r = nearest(dial_table(), DIAL5); a = cost.load(); man = cost.per_invoice(a, 0, 0, 0, 0)["total"]; best = dial_table()["Rs/invoice"].min()
    k = st.columns(4)
    k[0].metric("Fully-correct receipts (locked test)", f"{ours['doc accuracy']:.1%}", f"{ours['doc accuracy'] - base['doc accuracy']:+.1%} vs regex baseline")
    k[1].metric("Line-item F1", f"{ours['line-item F1']:.1%}", f"{ours['line-item F1']:+.1%} vs baseline")
    k[2].metric("Touchless at 5% ceiling", f"{r.touchless:.1%}", f"{r.err_posted:.1%} errors among posted", delta_color="off")
    k[3].metric("Cost per invoice (optimal dial)", f"₹{best:.2f}", f"{best / man - 1:.0%} vs manual ₹{man:.2f}", delta_color="inverse")
    st.subheader("Architecture: four layers, each a course technique")
    st.graphviz_chart(DOT)
    st.caption("GenAI was deliberately kept out of the pipeline: the independent second model gives the same 'second opinion' at zero marginal cost, offline, with data staying in India.")

def page_data():
    st.header("Data")
    docs = docs_cached()
    df = pd.DataFrame([{"source": d["source"], "split": d["split"]} for d in docs])
    c1, c2 = st.columns([1, 1])
    c1.dataframe(pd.crosstab(df.source, df.split, margins=True))
    c1.markdown("- **SROIE**: 987 Malaysian scanned receipts (vendor, date, total)\n- **CORD**: 1,000 Indonesian phone photos (incl. line items)\n"
                "- Splits fixed once (seed 2026); **test locked** until the final evaluation\n"
                "- **Data bug found & fixed**: the public SROIE copy cut every text line at its first comma (6.7% of characters lost); rebuilt from original files\n"
                "- SROIE word tags created by fuzzy matching (vendor 985/987, date 979, total 986 located)\n"
                "- Tags copied onto docTR's OCR words so models train on what they will see")
    c2.markdown("**Tag coverage after projecting onto OCR words**")
    c2.dataframe(csv("projection_coverage.csv", index_col=0))
    pick = st.selectbox("Show a labelled receipt", [d["id"] for d in docs if d["split"] == "dev"][:80])
    from p2l.prep import draw_tags
    st.image(draw_tags(next(d for d in docs if d["id"] == pick), width=500),
             caption="blue vendor · green date · red total · orange subtotal · purple tax · teal/olive/magenta item name/qty/amount")

def page_models():
    st.header("Models and results (locked test, 461 receipts)")
    ext = csv("final_test_extraction.csv", index_col=0)
    fig = px.bar(ext.reset_index(names="system"), x="doc accuracy", y="system", orientation="h", text_auto=".1%",
                 title="Share of receipts with every key field correct")
    fig.update_layout(yaxis={"categoryorder": "array", "categoryarray": list(ext.index)[::-1]}, xaxis_tickformat=".0%")
    st.plotly_chart(fig)
    st.dataframe(ext.round(3))
    c1, c2 = st.columns(2)
    c1.markdown("**Significance: paired McNemar tests**"); c1.dataframe(csv("final_test_significance.csv").round(4))
    c2.markdown("**OCR engines (dev)**: better reading alone does not help rigid rules"); c2.dataframe(csv("ocr_comparison_dev.csv"))
    st.subheader("Training curves")
    c = st.columns(3)
    try:
        from huggingface_hub import hf_hub_download
        from p2l.layoutlm import HF_MODEL
        log = pd.DataFrame(json.load(open(hf_hub_download(HF_MODEL, "training_log.json"))))
        tr, ev = log.dropna(subset=["loss"]), log.dropna(subset=["eval_loss"])
        f = go.Figure([go.Scatter(x=tr.epoch, y=tr.loss, name="train"), go.Scatter(x=ev.epoch, y=ev.eval_loss, name="dev")])
        f.update_layout(title="LayoutLMv3 (best = epoch 3)", xaxis_title="epoch"); c[0].plotly_chart(f)
    except Exception as e:
        c[0].info(f"LayoutLMv3 log unavailable offline ({type(e).__name__})")
    b = csv("bilstm_training_log.csv")
    c[1].plotly_chart(px.line(b, x="epoch", y=["train_loss", "dev_loss"], title="BiLSTM-CRF (best = epoch 7)"))
    q = csv("quality_training_log.csv")
    c[2].plotly_chart(px.line(q, x="epoch", y=["train_loss", "val_acc"], title="CNN quality gate"))
    qt = csv("quality_test.csv").iloc[0]
    st.caption(f"CNN gate on test: {qt.test_accuracy:.1%} accuracy on synthetic defects, {qt.false_rejection:.1%} false rejections of good photos.")

def page_trust():
    st.header("Trust: deciding what to auto-post")
    st.markdown("**POST** only if: mandatory fields present ∧ total reconciles ∧ LayoutLMv3 and BiLSTM-CRF **agree** ∧ weakest confidence (model & OCR) ≥ **dial**. "
                "Otherwise **REVIEW**, pre-filled, with the reason. Dial chosen on the calib split, verified on the locked test split.")
    df = dial_table()
    dial = st.slider("Confidence dial (higher = stricter)", float(df.dial.min()), 1.0, DIAL5, 0.001, format="%.3f")
    r = nearest(df, dial); n = int(round(r.touchless * N_TEST)); e = int(round(r.err_posted * n))
    k = st.columns(4)
    k[0].metric("Auto-posted (touchless)", f"{r.touchless:.1%}", f"{n} of {N_TEST} receipts", delta_color="off")
    k[1].metric("Errors among posted", f"{(e / n if n else 0):.1%}", f"{e} receipts", delta_color="off")
    k[2].metric("95% upper bound on error rate", f"{cp_upper(e, n):.1%}" if n else "—")
    k[3].metric("Sent to review, pre-filled", f"{1 - r.touchless:.1%}", f"{r.acc_reviewed:.0%} of pre-fills fully right", delta_color="off")
    s = df.sort_values("touchless")
    f = go.Figure([go.Scatter(x=s.touchless, y=s.err_posted, name="our pipeline (test)"),
                   go.Scatter(x=[r.touchless], y=[r.err_posted], mode="markers", marker=dict(size=14, color="red"), name="current dial")])
    for c in (0.02, 0.05, 0.10): f.add_hline(y=c, line_dash="dot", annotation_text=f"{c:.0%} ceiling")
    f.update_layout(xaxis_title="touchless share", yaxis_title="error rate among posted", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(f)
    st.markdown("**Posting results with calib-chosen dials (test)**: only the full pipeline with agreement holds its ceilings")
    st.dataframe(csv("final_test_posting.csv", index_col=0))

def page_econ():
    st.header("Economics: cost per invoice")
    a = cost.load(); c = st.columns(3)
    a["clerk_monthly_salary"] = c[0].slider("Clerk salary (₹/month)", 15000, 60000, int(a["clerk_monthly_salary"]), 1000)
    a["manual_minutes"] = c[0].slider("Minutes to key one invoice", 1.0, 10.0, float(a["manual_minutes"]), 0.5)
    a["review_minutes"] = c[1].slider("Minutes to verify a pre-filled invoice", 0.25, 5.0, float(a["review_minutes"]), 0.25)
    a["cost_per_error"] = c[1].slider("Cost of one posting error (₹)", 50, 2000, int(a["cost_per_error"]), 50)
    a["invoices_per_month"] = c[2].slider("Invoices per month", 1000, 100000, int(a["invoices_per_month"]), 1000)
    a["human_error_rate"] = c[2].slider("Human keying error rate", 0.0, 0.05, float(a["human_error_rate"]), 0.005)
    cc, df = cost.compute_costs(a), dial_table().copy()
    df["Rs"] = [cost.per_invoice(a, r.touchless, r.err_posted, r.acc_reviewed, cc["own"], a["own_fixed_monthly"], a["own_one_time"])["total"] for r in df.itertuples()]
    best = df.loc[df.Rs.idxmin()]; man = cost.per_invoice(a, 0, 0, 0, 0)["total"]
    base_acc = pd.read_csv(EV / "baseline_regex_test_perdoc.csv").doc_correct.mean()
    reg = cost.per_invoice(a, 0, 0, base_acc, cc["own"], a["own_fixed_monthly"], a["own_one_time"])["total"]
    buy = lambda k: cost.per_invoice(a, best.touchless, best.err_posted, best.acc_reviewed, cc[k], a["buy_fixed_monthly"], a["buy_one_time"])["total"]
    npv = cost.npv_vs_manual(a, best.Rs, man, a["own_one_time"])
    be_err = a["review_minutes"] * cost.rs_per_minute(a) / a["cost_per_error"]
    k = st.columns(4)
    k[0].metric("Manual keying", f"₹{man:.2f}")
    k[1].metric("Our pipeline (optimal dial)", f"₹{best.Rs:.2f}", f"{best.Rs / man - 1:.0%} vs manual", delta_color="inverse")
    k[2].metric("3-year NPV vs manual", f"₹{npv['NPV 3y (Rs)'] / 1e5:.1f} lakh", f"payback {npv['payback (months)']} months" if npv["payback (months)"] else "no payback", delta_color="off")
    k[3].metric("Break-even error risk for auto-posting", f"{be_err:.2%}", "= review cost ÷ error cost", delta_color="off")
    opts = {"Manual keying": man, "Regex baseline (review all)": reg, f"Ours (dial {best.dial:.3f}, {best.touchless:.0%} touchless)": best.Rs,
            "Buy: AWS Textract (same automation)": buy("textract"), "Buy: Gemini API (same automation)": buy("gemini")}
    c1, c2 = st.columns(2)
    f = px.bar(x=list(opts.values()), y=list(opts.keys()), orientation="h", text_auto=".2f", labels={"x": "₹ per invoice", "y": ""}, title="₹ per invoice")
    f.update_layout(yaxis={"categoryorder": "array", "categoryarray": list(opts)[::-1]}); c1.plotly_chart(f)
    s = df.sort_values("touchless")
    g = go.Figure([go.Scatter(x=s.touchless, y=s.Rs, name="our pipeline"), go.Scatter(x=[best.touchless], y=[best.Rs], mode="markers", marker=dict(size=14, color="red"), name="cost-optimal")])
    g.add_hline(y=man, line_dash="dot", annotation_text="manual"); g.update_layout(title="Cost vs automation level", xaxis_title="touchless share", yaxis_title="₹ per invoice", xaxis_tickformat=".0%")
    c2.plotly_chart(g)
    own_fix = a["own_fixed_monthly"] + a["own_one_time"] / a["horizon_months"]; buy_fix = a["buy_fixed_monthly"] + a["buy_one_time"] / a["horizon_months"]
    st.info(f"**Build vs buy:** building beats a per-page API above ~{(own_fix - buy_fix) / (cc['textract'] - cc['own']):,.0f} invoices/month "
            f"(our machine cost ₹{cc['own']:.3f} vs Textract ₹{cc['textract']:.2f} per page), plus data stays in India (DPDP) and no lock-in. "
            f"**Auto-posting pays only when a receipt's error risk is below {be_err:.2%}**; the rest of the saving comes from AI pre-filled review.")
    st.caption("Prices sourced (AWS, Azure, Google, Wise FX, AmbitionBox salaries); minutes and error cost are assumptions to be refined by timing study and practitioner interviews.")

@st.cache_resource(show_spinner="Loading models (first time ~20 s)…")
def get_pipe():
    import pillow_heif; pillow_heif.register_heif_opener()
    from p2l.pipeline import Pipeline
    return Pipeline()

def db():
    con = sqlite3.connect(DATA / "ledger.db", timeout=10, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS ledger (ts REAL, decision TEXT, vendor TEXT, date TEXT, total REAL, tax REAL, "
                "items INTEGER, quality TEXT, seconds REAL, reasons TEXT)")
    return con

def log_scan(res):
    p = res.get("fields") or {}; con = db()
    con.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time.time(), res["decision"], p.get("vendor_name"), p.get("invoice_date"), p.get("total"), p.get("total_tax"),
                 len(p.get("line_items") or []), res["quality"], res["timings"].get("total", sum(res["timings"].values())),
                 "; ".join(res["reasons"])))
    con.commit(); con.close()

def page_scan():
    st.header("📱 Live scan")
    st.caption(CONSENT)
    c1, c2 = st.columns(2)
    locale = c1.selectbox("Bill from", ["IN", "MY", "ID"], format_func={"IN": "India (₹)", "MY": "Malaysia (RM)", "ID": "Indonesia (Rp)"}.get)
    dial = c2.slider("Confidence dial", 0.80, 1.0, DIAL5, 0.005, format="%.3f")
    f = st.file_uploader("Take a photo of a bill (on a phone this opens the camera)", type=["jpg", "jpeg", "png", "heic", "heif", "webp"])
    if f is None: return
    key = f"{f.name}-{f.size}-{locale}"
    if st.session_state.get("last_key") != key:
        from PIL import Image, ImageOps
        pipe = get_pipe()
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); img.thumbnail((2000, 2000))
        with st.spinner("Reading the bill…"):
            res = pipe.run(img, locale=locale, dial=dial)
        st.session_state["last_key"], st.session_state["res"] = key, res; log_scan(res)
    res = st.session_state["res"]
    from p2l.gate import decide
    decision, reasons = decide(res["signals"], dial) if "signals" in res else (res["decision"], res["reasons"])
    if decision == "POST": st.success("✅ **POSTED to ledger**: no human touch needed")
    elif decision == "REVIEW": st.warning("👀 **Sent to human review (pre-filled)**: " + "; ".join(reasons))
    else: st.error("📸 **Retake**: " + "; ".join(reasons))
    from p2l.pipeline import highlight
    from p2l.features import same
    c1, c2 = st.columns([1, 1])
    c1.image(highlight(res), caption=f"photo quality: {res['quality']}")
    if "fields" in res:
        p, q = res["fields"], res["second"]
        c2.dataframe(pd.DataFrame([{"Field": lab, "Value": "" if p.get(k) is None else str(p.get(k)),
                                    "Model conf.": p["_conf"].get(k), "OCR conf.": p["_ocr_conf"].get(k),
                                    "2nd model agrees": "✓" if same(k, p.get(k), q.get(k)) else "✗"} for k, lab in FIELDS]), hide_index=True)
        if p.get("line_items"):
            c2.markdown("**Line items**")
            c2.dataframe(pd.DataFrame(p["line_items"]).drop(columns="conf", errors="ignore"), hide_index=True)
    c2.markdown("**Time per layer (s)**"); c2.dataframe(pd.Series(res["timings"]).round(2).rename("seconds"))

def page_ledger():
    st.header("📒 Live ledger: every scan from every phone")
    @st.fragment(run_every=3)
    def live():
        con = db(); df = pd.read_sql("SELECT * FROM ledger ORDER BY ts DESC", con); con.close()
        if df.empty: st.info("No scans yet: open the Live scan page on a phone."); return
        k = st.columns(4)
        k[0].metric("Bills scanned", len(df)); k[1].metric("Auto-posted", f"{(df.decision == 'POST').mean():.0%}")
        k[2].metric("Sent to review", f"{(df.decision == 'REVIEW').mean():.0%}"); k[3].metric("Median seconds per bill", f"{df.seconds.median():.1f}")
        df["time"] = pd.to_datetime(df.ts, unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%H:%M:%S")
        st.dataframe(df[["time", "decision", "vendor", "date", "total", "tax", "items", "quality", "seconds", "reasons"]], hide_index=True)
    live()
    if st.button("Clear ledger"):
        con = db(); con.execute("DELETE FROM ledger"); con.commit(); con.close(); st.rerun()

PAGES = {"1 · Problem & approach": page_problem, "2 · Data": page_data, "3 · Models & results": page_models,
         "4 · Trust & automation": page_trust, "5 · Economics": page_econ, "6 · Live scan": page_scan, "7 · Ledger": page_ledger}
st.sidebar.title("Paper to Ledger"); st.sidebar.caption("AAIML · Group 6 · IIM Visakhapatnam")
PAGES[st.sidebar.radio("Go to", list(PAGES))]()
