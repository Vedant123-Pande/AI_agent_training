"""Demo page. Run with: streamlit run app.py"""

import streamlit as st

from correct import verify_and_correct

st.title("Hallucination Detection Agent")
answer = st.text_area("Paste an AI-generated answer", height=180)

if st.button("Verify") and answer.strip():
    if len(answer) > 5000:
        st.error("Please keep the text under 5,000 characters.")
        st.stop()
    with st.spinner("Checking claims..."):
        record = verify_and_correct(answer)

    st.subheader("Claims")
    for c in record["claims"]:
        show = st.success if c["label"] == "supported" else st.warning
        show(f"{c['claim']}\n\n{c['label']} · confidence {c['confidence']:.2f}")
        st.caption(c["explanation"])
        if c["needs_human_review"]:
            st.caption("Needs human review")

    st.subheader("Corrected answer")
    st.text(record["corrected"])

    st.subheader("Sources")
    for i, url in enumerate(record["sources"], 1):
        st.markdown(f"[{i}] {url}")
