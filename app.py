"""Local demo for Retail Demand Forecasting."""
import streamlit as st
from common import json_ready
from demand_forecasting import run

st.set_page_config(page_title="Retail Demand Forecasting",layout="wide")
st.title("Retail Demand Forecasting")
st.caption("Synthetic data | Educational business case | Human review")
st.info("Forecast next-day retail demand and compare against a seasonal baseline.")
use_llm=st.sidebar.checkbox("Use configured local Ollama model",disabled=not False)
if st.button("Run evaluation",type="primary"):
    try:
        with st.spinner("Running the demo"):
            result=json_ready(run(use_llm=use_llm))
        st.subheader("Evaluation")
        st.json(result["evaluation"])
        st.subheader("Decision support")
        st.write(result["decision"])
        with st.expander("Full example outputs"):
            st.json(result)
    except Exception as exc:
        st.error(str(exc))
