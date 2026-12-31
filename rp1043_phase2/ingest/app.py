"""Optional, local Streamlit front end for scoring new recordings with saved models."""
import csv
import io
from pathlib import Path
import sys

import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
for directory in (ROOT.parent, ROOT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

st.set_page_config(page_title="ChillerScope | Local analysis",layout="wide")
st.caption("CHILLERSCOPE    /    LOCAL ANALYSIS")
dataset = st.segmented_control(
    "Dataset", ["RP-1043", "FrostByte"], default="RP-1043", required=True,
    help="RP-1043 scores recordings in 24-sample windows. FrostByte scores one steady-state row at a time.",
)
if dataset == "FrostByte":
    from ingest.frostbyte_ui import render
    render()
    st.stop()

# Keep the original recording view available even in a lightweight installation.
st.session_state.pop("frostbyte_result", None)
st.title("Check a chiller recording")
st.write("Use one recording per CSV. Each decision needs 24 consecutive samples from all 23 sensors. "
         "Choose the template for the required column names and units.")
st.download_button("Download the CSV template",(ROOT/"ingest/template.csv").read_bytes(),
                   file_name="chiller-template.csv",mime="text/csv")
st.info("Research use only. These models were trained on one chiller. A confirmed warning can still be wrong.")
if not (ROOT / "experiments/rp1043-charge-followup/complete.json").is_file():
    st.caption("RP-1043 scoring needs the trained files from REPRODUCE.md. "
               "Select FrostByte above to analyze temperature snapshots without these files.")
uploaded=st.file_uploader("Sensor readings", type=["csv"], key="rp1043_upload")
method=st.radio("Diagnosis model",["Combined","Extra Trees","Thermal specialist"],horizontal=True)
trend=st.checkbox("Use the thermal trend detector (experimental)",value=False)
filter_trend=True
if trend:
    filter_trend=st.checkbox("Filter inconsistent thermal warnings",value=True)
    st.info("The check looks for conflicting readings across two windows. It can withhold an original warning "
            "or an added trend warning. Uncheck it to compare with the earlier experiment. "
            "All scores remain available in the download.")
if uploaded is None:
    st.stop()
try:
    from ingest.predict import classify, read_csv
except (ImportError, OSError, ValueError) as exc:
    st.error("Check the RP-1043 dependencies and files in REPRODUCE.md. " + str(exc))
    st.stop()
try:
    d, counts=read_csv(io.StringIO(uploaded.getvalue().decode("utf-8-sig")))
except (ValueError,UnicodeError,csv.Error) as exc:
    st.error(str(exc))
    st.stop()
st.caption(f'{counts["rows"]:,} rows · {counts["windows"]:,} windows · {counts["excluded"]:,} excluded rows · '
           f'{counts["unused_tail"]:,} unused rows at segment ends')
if not st.button("Analyze recording",type="primary"):
    st.stop()
try:
    with st.spinner("Checking the warning signals and classifying faults…"):
        if method=="Combined":
            from diagnosis.combined import Combined
            predict=Combined().predict
        elif method=="Thermal specialist":
            from diagnosis.specialist import Specialist
            predict=Specialist().predict
        else:
            predict=None
        rows=classify(d,predict,method,trend=trend,filter_trend=filter_trend)
except (OSError,ValueError,ImportError) as exc:
    st.error("Check the verified model files, packages and input values. "+str(exc))
    st.stop()
for column,(label,value) in zip(st.columns(4),[
    ("Primary warnings",sum(r["warning"] for r in rows)),
    ("Confirmed",sum(r["confirmed"] for r in rows)),
    ("Named faults",sum(bool(r["displayed_fault"]) for r in rows)),
    ("Uncertain",sum(r["diagnosis_status"]=="uncertain" for r in rows))]):
    column.metric(label,value)
if trend:
    raw=sum(r["unfiltered_warning"] for r in rows)
    held=sum(r["filtered"] for r in rows)
    st.info(f"Original  {sum(r['original_warning'] for r in rows)}  ·  Trend before filtering  {raw}  ·  "
            f"Filtered  {held}  ·  Final  {raw-held}")
    if held:
        st.caption("The chart keeps the raw trend score. Filtered crossings are marked in the results below. "
                   "A filtered reading can still represent a fault.")
st.subheader("Anomaly score and threshold")
st.line_chart([{k:r[k] for k in ("window","anomaly_score","threshold")} for r in rows],
              x="window",y=["anomaly_score","threshold"],color=["#245FED","#BC5B26"])
st.subheader("Window results")
fields=["window","segment","start_s","warning","confirmed","diagnosis_status","displayed_fault"]
if trend:
    fields[3:3]=["original_warning","unfiltered_warning","filtered","filter_reason","extra_warning"]
st.dataframe([{k:r[k] for k in fields} for r in rows], hide_index=True)
buf=io.StringIO()
writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
writer.writeheader()
writer.writerows(rows)
st.download_button("Download all scores",buf.getvalue(),file_name="chiller-predictions.csv",
                   mime="text/csv",on_click="ignore")
st.caption("Raw scores are rankings. Only confirmed warnings can display a diagnosis. No labels are required.")
