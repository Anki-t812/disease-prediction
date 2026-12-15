"""Streamlit web app for the disease prediction model.

Run locally:
    streamlit run app.py
"""
import html

import streamlit as st

from config import MIN_SYMPTOMS_WARN
from predict import get_symptom_list, predict_with_details

QUICK_ADD = [
    "fever", "cough", "nausea", "vomiting", "pain chest",
    "shortness of breath", "headache", "dizziness", "diarrhea",
]


@st.cache_data
def symptom_options():
    return get_symptom_list()


def pretty(name):
    return name


def add_symptom(name):
    current = list(st.session_state.get("symptoms", []))
    if name not in current:
        current.append(name)
    st.session_state["symptoms"] = current


st.set_page_config(page_title="Disease Predictor", page_icon="🌿", layout="wide")

st.markdown(
    """
    <style>
        .stApp {background: linear-gradient(160deg, #0d1712 0%, #112019 60%, #151a2e 100%);}
        .block-container {max-width: 1100px; padding-top: 2rem;}
        h1, h2, h3, h4 {color: #e6efe9;}
        [data-testid="stVerticalBlockBorderWrapper"] > div > div {
            background: rgba(22, 35, 28, 0.85);
            border-radius: 14px;
        }
        .chip {
            display: inline-block; padding: 4px 10px; margin: 3px 4px 3px 0;
            border-radius: 999px; background: #1d3327; color: #cfe6d8;
            font-size: 0.85rem; border: 1px solid #2d4a39;
        }
        .badge {
            display: inline-block; padding: 3px 10px; border-radius: 8px;
            background: #1d3327; color: #cfe6d8; font-family: monospace; font-size: 0.85rem;
        }
        .muted {color: #9db3a5; font-size: 0.92rem;}
        .label {color: #9db3a5; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em;}
        .bar-row {display: flex; justify-content: space-between; font-size: 0.9rem; margin-top: 10px; color: #e6efe9;}
        .bar-track {height: 6px; background: #2a3b31; border-radius: 4px; overflow: hidden;}
        .bar-fill {height: 100%; background: #3fae7a; border-radius: 4px;}
        .notice {
            padding: 0.8rem 1rem; border-radius: 10px; background: #1a2a21;
            border: 1px solid #2d4a39; color: #b9cbbf; font-size: 0.88rem; margin-top: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("symptoms", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("error", None)

# ---------- Header ----------
head_l, head_r = st.columns([4, 1])
with head_l:
    st.title("Disease Prediction from Symptoms")
    st.markdown(
        '<p class="muted">Select symptoms to explore how the classification model maps '
        "symptom patterns to educational condition estimates.</p>",
        unsafe_allow_html=True,
    )
with head_r:
    st.markdown('<div style="text-align:right;margin-top:1.5rem">'
                '<span class="badge">Streamlit · Botanical</span></div>',
                unsafe_allow_html=True)

st.warning(
    "This is a student project for education only. It is **not** a medical "
    "diagnosis. See a doctor for any health concern."
)

left, right = st.columns([1.1, 1], gap="large")

# ---------- Left: input ----------
with left:
    with st.container(border=True):
        st.markdown("#### Select your symptoms")
        st.caption("Pick at least 3 symptoms for a useful estimate. Use the list below or the quick-add buttons.")

        st.multiselect(
            "Symptoms",
            options=symptom_options(),
            format_func=pretty,
            key="symptoms",
            placeholder="Add a symptom…",
        )

        st.markdown(
            f'<div class="label" style="margin-top:0.8rem">Quick-add common symptoms'
            f'<span style="float:right">{len(symptom_options())} options</span></div>',
            unsafe_allow_html=True,
        )
        grid = st.columns(3)
        for i, name in enumerate(QUICK_ADD):
            grid[i % 3].button(
                f"+ {pretty(name)}",
                key=f"quick_{name}",
                on_click=add_symptom,
                args=(name,),
                use_container_width=True,
            )

        extra_text = st.text_input(
            "Other symptoms (optional, separated by commas)",
            placeholder="e.g. chest pain, dizzy",
        )

        act_l, act_r = st.columns([2, 1])
        with act_l:
            st.markdown(
                '<p class="muted" style="padding-top:0.6rem">Click Predict to refresh '
                "the educational estimate.</p>",
                unsafe_allow_html=True,
            )
        with act_r:
            predict_clicked = st.button("Predict condition", type="primary",
                                        use_container_width=True)

# ---------- Run prediction ----------
if predict_clicked:
    typed = [s.strip() for s in extra_text.split(",") if s.strip()]
    all_inputs = list(st.session_state["symptoms"]) + typed
    st.session_state["error"] = None
    if not all_inputs:
        st.session_state["result"] = None
        st.session_state["error"] = "Please select or type at least one symptom."
    else:
        try:
            st.session_state["result"] = predict_with_details(all_inputs)
        except ValueError as err:
            st.session_state["result"] = None
            st.session_state["error"] = str(err)

# ---------- Right: results ----------
with right:
    with st.container(border=True):
        result = st.session_state["result"]
        error = st.session_state["error"]

        if error:
            st.error(error)
        elif result is None:
            st.markdown("#### Results")
            st.markdown(
                '<p class="muted">Choose some symptoms and click <b>Predict condition</b> '
                "to see the estimate.</p>",
                unsafe_allow_html=True,
            )
        else:
            name = html.escape(result["disease"])
            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:flex-start">
                    <div>
                        <div class="label">Top match</div>
                        <h2 style="margin:0.2rem 0 0.6rem 0">{name}</h2>
                    </div>
                    <span class="badge">{result["confidence"]:.0f}% relative match</span>
                </div>
                <p class="muted">Of the {len(symptom_options())} symptoms known to the model, your selection
                fits {name} best. Percentages compare diseases with each other; they are not
                the chance that you have it.</p>
                """,
                unsafe_allow_html=True,
            )

            if result["few_symptoms"]:
                st.warning(
                    f"Only {len(result['used'])} symptom(s) used. With fewer than "
                    f"{MIN_SYMPTOMS_WARN}, many diseases look alike, so treat the list below "
                    "as a rough guide and add more symptoms."
                )

            if result["used"]:
                st.write("**Symptoms used:** " + ", ".join(result["used"]))

            if result["ignored"]:
                msg = ("**Ignored symptoms** (not in our dataset): "
                       + ", ".join(html.escape(s) for s in result["ignored"]))
                for typed, close in result["suggestions"].items():
                    msg += f"  \n*Did you mean for '{html.escape(typed)}':* " + ", ".join(close)
                st.warning(msg)

            if result["related"]:
                st.markdown('<div class="label" style="margin-top:0.8rem">'
                            "Symptoms linked to this disease (not selected)</div>",
                            unsafe_allow_html=True)
                chips = "".join(f'<span class="chip">+ {html.escape(s)}</span>'
                                for s in result["related"])
                st.markdown(chips, unsafe_allow_html=True)

            others = result["results"][1:]
            if others:
                st.markdown('<div class="label" style="margin-top:1rem">'
                            "Other possibilities</div>", unsafe_allow_html=True)
                bars = ""
                for alt_name, pct in others:
                    bars += f"""
                    <div class="bar-row"><span>{html.escape(alt_name)}</span>
                        <span>{pct:.0f}%</span></div>
                    <div class="bar-track"><div class="bar-fill" style="width:{min(pct, 100):.0f}%"></div></div>
                    """
                st.markdown(bars, unsafe_allow_html=True)

            st.markdown(
                '<div class="notice">Model outputs reflect dataset correlations only. '
                "Always consult a qualified doctor for evaluation or treatment.</div>",
                unsafe_allow_html=True,
            )

with st.expander("How does this work?"):
    st.write(
        "The data is a knowledge base listing the symptoms most associated with 134 "
        "diseases. We simulate patients from it and train a Multinomial Naive Bayes "
        "classifier, which scores each disease by how well it explains the symptoms "
        "you picked. Symptoms you do not pick are treated as unknown, not as absent. "
        "Accuracy was measured on simulated patients, not on real clinical cases."
    )
