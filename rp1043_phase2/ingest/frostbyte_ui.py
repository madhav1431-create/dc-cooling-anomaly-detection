"""Streamlit views for the optional FrostByte steady-state study."""
import csv
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st


RESULTS = Path(__file__).resolve().parents[2] / "frostbyte" / "results"
RULES = {"Guarded v4": "guarded", "Sensitive v4": "sensitive", "Improved v5": "improved"}
NAMES = {
    "normal": "Normal",
    "fwc": "Reduced condenser flow",
    "fwe": "Reduced evaporator flow",
    "rl": "Refrigerant leak",
    "nc": "Non-condensable gases",
}
STUDIES = {"Repeat test": "fresh_comparison.csv", "Original comparison": "followup_comparison.csv"}
DESIGNS = {
    "Main test": "primary",
    "Rotate inlet pairs": "pair",
    "Rotate evaporator bands": "evap",
    "Rotate condenser bands": "cond",
}


def _show_results(scores, rule):
    active = scores[RULES[rule]]
    review = ~active & scores["diagnosis"].ne("normal")
    changed = scores["guarded"] != scores["improved"]
    result = scores.copy()
    result["selected_rule"] = RULES[rule]
    result["status"] = "normal"
    result.loc[active, "status"] = "warning"
    result.loc[review, "status"] = "review"

    st.subheader(f"Snapshot results · {rule}")
    counts = {
        "Readings": len(result),
        "Warnings": int(active.sum()),
        "For review": int(review.sum()),
        "Normal": int((~active & ~review).sum()),
    }
    for col, (name, count) in zip(st.columns(4), counts.items()):
        col.metric(name, f"{count:,}", border=True)
    st.caption(
        "Review means the model suggested a fault without enough evidence to issue a warning. "
        "With no true labels, these counts cannot tell us how many alarms were false."
    )

    st.markdown("**Warnings by rule**")
    for col, (name, key) in zip(st.columns(3), RULES.items()):
        warning = scores[key]
        col.metric(name, f"{warning.sum():,}", delta=f"{warning.mean():.1%} of readings",
                   delta_color="off", delta_arrow="off")
    added = int((changed & scores["improved"]).sum())
    removed = int((changed & scores["guarded"]).sum())
    st.caption(f"Compared with Guarded v4, Improved v5 added {added:,} warnings and withheld {removed:,}. "
               "The suggested diagnosis stays the same across all three rules.")

    views = {
        "All readings": result.index,
        "Warnings": active,
        "For review": review,
        "Changed vs guarded (v5)": changed,
    }
    view = st.radio("Show rows", list(views), horizontal=True)
    shown = result.loc[views[view], ["csv_row", "status", "diagnosis", *RULES.values(), "reason"]].copy()
    if shown.empty:
        st.info("No readings match this filter.")
    else:
        shown["diagnosis"] = shown["diagnosis"].map(NAMES)
        shown["status"] = shown["status"].str.title()
        st.dataframe(shown, hide_index=True, width="stretch", column_config={
            "csv_row": "CSV row", "status": "Status", "diagnosis": "Suggested diagnosis",
            **{key: st.column_config.CheckboxColumn(name) for name, key in RULES.items()},
            "reason": "Improved v5 decision",
        })
        st.caption("A check mark means a warning. CSV row 2 is the first reading below the header.")
    st.download_button("Download all predictions", result.to_csv(index=False),
                       file_name=f"frostbyte-{RULES[rule]}.csv", mime="text/csv",
                       icon=":material/download:", on_click="ignore")


def _analyze():
    try:
        from frostbyte.inference import COLUMNS, score_csv
    except ImportError:
        st.error("Check that the frostbyte folder and the packages in frostbyte/requirements.txt are installed.")
        return

    left, right = st.columns([3, 2], gap="large")
    with left:
        upload = st.file_uploader("Eight temperatures in °C", type=["csv"], key="frostbyte_upload",
                                  max_upload_size=10, help="UTF-8 CSV with up to 25,000 complete readings.")
        st.download_button("Download CSV template", ",".join(COLUMNS) + "\n",
                           file_name="frostbyte-template.csv", mime="text/csv",
                           on_click="ignore", icon=":material/download:")
        st.download_button("Download synthetic example",
                           (RESULTS.parent / "example_synthetic.csv").read_bytes(),
                           file_name="example_synthetic.csv", mime="text/csv", on_click="ignore",
                           icon=":material/download:")
        st.caption("Try the seven invented readings to see the rules disagree. They are for demonstration only.")
    with right:
        rule = st.radio("Warning rule", list(RULES), horizontal=True)
        st.caption({
            "Guarded v4": "Uses the original cautious thresholds for each proposed fault.",
            "Sensitive v4": "Uses more permissive thresholds. Expect more warnings and potentially more false alarms.",
            "Improved v5": "Rechecks reduced condenser flow using two temperature tests. "
                           "It can add or withhold alerts while retaining strong earlier warnings.",
        }[rule])
        with st.expander("Sensor guide and limits"):
            st.markdown(
                "- **TEI / TEO** — evaporator water inlet and outlet\n"
                "- **TCI / TCO** — condenser water inlet and outlet\n"
                "- **TRE / TRC** — evaporating and condensing refrigerant temperatures\n"
                "- **T_suc / TR_dis** — compressor suction and discharge temperatures"
            )
            st.caption("Use up to 25,000 steady-state rows. Check TEI > TEO, TCO > TCI and TRC > TRE. "
                       "Do not fill missing readings or mix units. Passing these checks cannot verify calibration.")
    data = upload.getvalue() if upload is not None else None
    digest = sha256(data).digest() if data is not None else None
    key = "frostbyte_result"
    if key in st.session_state and st.session_state[key][0] != digest:
        del st.session_state[key]
    if st.button("Analyze snapshots", type="primary", disabled=data is None):
        st.session_state.pop(key, None)
        try:
            with st.spinner("Comparing the three warning rules…"):
                st.session_state[key] = (digest, score_csv(data))
        except (ValueError, csv.Error) as exc:
            st.error(str(exc))
        except (OSError, ImportError):
            st.error("The FrostByte model could not load. Check the saved files and frostbyte/requirements.txt.")
    if key in st.session_state:
        _show_results(st.session_state[key][1], rule)


def _comparison():
    st.subheader("Which rule caught more mild faults?")
    st.caption("These are averages from repeated training and calibration on one FrostByte chiller. "
               "The trials reuse data. They are separate from your upload and the single saved model.")
    left, right = st.columns(2)
    study = left.selectbox("Experiment", list(STUDIES))
    design = right.selectbox("Operating conditions", list(DESIGNS))
    try:
        source = pd.read_csv(RESULTS / STUDIES[study])
        rows = source[source["design"] == DESIGNS[design]].set_index("method")
        rows = rows.loc[["guarded", "sensitive", "robust"]]
        metrics = {
            "mild_correct": "Correct mild warnings", "recall": "All faults detected",
            "fpr": "False alarms", "fpr_max": "Worst pooled rate", "pair_max": "Worst inlet pair",
        }
        table = rows[list(metrics)].mul(100).rename(columns=metrics)
        table.insert(0, "Rule", list(RULES))
        reference = rows.loc["robust"]
        gain = (reference.mild_correct - rows.loc["guarded", "mild_correct"]) * 100
        denominator = (f"{int(reference.draws)} evaluations · {int(reference.mild):,} mild flow cases · "
                       f"{int(reference.faults):,} total faulty readings · {int(reference.healthy):,} healthy "
                       "readings per evaluation")
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        st.error("The comparison files in frostbyte/results could not be read.")
        return

    st.markdown(f"**{gain:+.2f} percentage points** in correctly warned mild condenser flow faults with "
                f"Improved v5 compared with Guarded v4. The average false alarm rate was **{reference.fpr:.2%}** for v5.")
    st.caption(denominator)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="%.2f%%") for name in metrics.values()
    })
    st.caption(
        "Correct mild warnings require the right diagnosis and an alert for a lowest-severity reduced condenser "
        "flow fault. Overall detection counts any warning on a faulty row. False alarm rates use healthy rows only. "
        "The last two columns show the highest false alarm rates across pooled trials and individual inlet pairs."
    )
    st.download_button("Download comparison", table.to_csv(index=False, float_format="%.4f"),
                       file_name=f"frostbyte-{DESIGNS[design]}-{STUDIES[study]}", mime="text/csv",
                       icon=":material/download:", on_click="ignore")
    st.warning("Improved v5 stayed below 1% false alarms in all 255 pooled evaluations across both experiments. "
               "Eight individual inlet-pair results exceeded 1%, reaching 1.56%. Most mild cases were missed. "
               "A new chiller needs separate validation.")


def render():
    st.title("FrostByte snapshots")
    st.write("Score each steady-state reading independently. There is no time window or second alarm "
             "confirmation. Reduced condenser flow is a different fault from condenser fouling.")
    st.info("Research only. In a simulation with independent sensor noise of 0.02 °C standard deviation, "
            "the saved Improved v5 model averaged 1.14% false alarms on healthy readings.")
    analysis, comparison = st.tabs(["Analyze CSV", "Research comparison"])
    with analysis:
        _analyze()
    with comparison:
        _comparison()
