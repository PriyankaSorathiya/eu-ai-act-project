"""Step 8: a small chat page for the assistant, built with Streamlit.

Start the API first (uvicorn src.api:app --port 8000), then:
    streamlit run ui/app.py
Opens in your browser at http://localhost:8501
"""
import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="EU AI Act & GDPR Assistant", page_icon="⚖️")
st.title("⚖️ EU AI Act & GDPR Assistant")
st.caption("Ask in English or German. Every answer shows the articles it comes from. Not legal advice.")

with st.sidebar:
    st.header("Settings")
    law = st.selectbox("Search in", ["Both laws", "AI Act", "GDPR"])
    any_lang = st.checkbox("Also use texts in the other language", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        st.success(f"API: {health['status']} · search: {health['search_mode']} · LLM: {health['llm']}")
    except requests.RequestException:
        st.error(f"API not reachable at {API_URL}")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(final: dict):
    if final.get("sources"):
        with st.expander("Sources"):
            for s in final["sources"]:
                mark = "✅" if s.get("cited") else "▫️"
                text = s.get("text", "")[:400]
                link = f"  \n[EUR-Lex]({s['url']})" if s.get("url") else ""
                st.markdown(f"{mark} **[{s['number']}] {s['citation']}** {s.get('title', '')}  \n"
                            f"<small>{text}…</small>{link}", unsafe_allow_html=True)
    info = [final.get("note", "")]
    if final.get("pii_found"):
        info.append(f"🔒 Personal data was hidden before processing: {', '.join(final['pii_found'])}")
    if final.get("cached"):
        info.append("⚡ Answer from cache")
    st.caption("  \n".join(i for i in info if i))


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("final"):
            show_sources(message["final"])

if question := st.chat_input("Your question, e.g. Which AI practices are prohibited?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        final = {}
        body = {"question": question, "law": None if law == "Both laws" else law, "any_lang": any_lang}

        def stream_tokens():
            # read the Server-Sent Events from the API, one line at a time
            with requests.post(f"{API_URL}/ask/stream", json=body, stream=True, timeout=300) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if line and line.startswith("data: "):
                        event = json.loads(line[6:])
                        if event["type"] == "token":
                            yield event["text"]
                        else:
                            final.update(event)

        try:
            answer = st.write_stream(stream_tokens())
            if final.get("status") in ("blocked", "off_topic"):
                answer = final["answer"]
                st.markdown(answer)
            show_sources(final)
        except requests.RequestException as error:
            answer = f"Sorry, the API had a problem: {error}"
            st.error(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer, "final": final})
