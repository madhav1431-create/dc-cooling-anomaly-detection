"""Optional, local Streamlit front end for scoring new recordings with saved models."""
import csv
import io
from pathlib import Path
import sys

import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from ingest.predict import classify, read_csv

st.set_page_config(page_title="ChillerScope | Local analysis",layout="wide")
st.caption("CHILLERSCOPE    /    LOCAL ANALYSIS")
st.title("Check a chiller recording")
st.write("Use one recording per CSV. Each decision needs 24 consecutive samples from all 23 sensors. "
         "Choose the template for the required column names and units.")
st.download_button("Download the CSV template",(ROOT/"ingest/template.csv").read_bytes(),
                   file_name="chiller-template.csv",mime="text/csv")
st.info("Research use only. These models were trained on one chiller. A confirmed warning can still be wrong.")
uploaded=st.file_uploader("Sensor readings", type=["csv"])
method=st.radio("Diagnosis model",["Combined","Extra Trees","Thermal specialist"],horizontal=True)
trend=st.checkbox("Add thermal trend warnings (experimental)",value=False)
if trend:
    st.warning("This mode flags more windows during persistent faults. Across 12 healthy runs in the charge study, "
               "false warnings increased from 254 to 264 out of 2,537. Compare both modes before interpreting the results.")
if uploaded is None:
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
        rows=classify(d,predict,method,trend=trend)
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
    extra=sum(r["extra_warning"] for r in rows)
    total=sum(r["warning"] for r in rows)
    st.info(f"Original primary warnings  {total-extra}  ·  Added by thermal trend  {extra}  ·  Total  {total}")
st.subheader("Anomaly score and threshold")
st.line_chart([{k:r[k] for k in ("window","anomaly_score","threshold")} for r in rows],
              x="window",y=["anomaly_score","threshold"],color=["#245FED","#BC5B26"])
st.subheader("Window results")
fields=["window","segment","start_s","warning","confirmed","diagnosis_status","displayed_fault"]
if trend:
    fields.insert(4,"extra_warning")
st.dataframe([{k:r[k] for k in fields} for r in rows], hide_index=True)
buf=io.StringIO()
writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
writer.writeheader()
writer.writerows(rows)
st.download_button("Download all scores",buf.getvalue(),file_name="chiller-predictions.csv",
                   mime="text/csv",on_click="ignore")
st.caption("Raw scores are rankings. Only confirmed warnings can display a diagnosis. No labels are required.")
