import time
from pathlib import Path

import httpx
import inngest
import streamlit as st

UPLOAD_DIR = Path(__file__).parent / "uploads"
# Inngest dev server
RUNS_URL = "http://127.0.0.1:8288/v1/events/{}/runs"


@st.cache_resource
def inngest_client():
    return inngest.Inngest(app_id="rag_app", is_production=False)


def run_event(name: str, data: dict, timeout: float = 120) -> dict:
    """Send an event and wait for the output of the function it triggers."""
    event_id = inngest_client().send_sync(inngest.Event(name=name, data=data))[0]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        runs = httpx.get(RUNS_URL.format(event_id)).raise_for_status().json()["data"]
        if runs and runs[0]["status"] == "Completed":
            return runs[0]["output"]
        if runs and runs[0]["status"] in ("Failed", "Cancelled"):
            raise RuntimeError(f"The run {runs[0]['status'].lower()}. Check the Inngest dashboard.")
        time.sleep(0.5)
    raise TimeoutError("No result yet. Check that the API and Inngest dev server are running.")


def source_marks(sources: list[str]) -> str:
    return " ".join(f":yellow-background[{s.replace('[', '(').replace(']', ')')}]" for s in sources)


st.set_page_config(page_title="Ask your PDFs", page_icon=":material/menu_book:")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("docs", [])

with st.sidebar:
    st.header("Your PDFs")
    files = st.file_uploader("Choose PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add to library", type="primary", disabled=not files, width="stretch"):
        UPLOAD_DIR.mkdir(exist_ok=True)
        for file in files:
            name = Path(file.name).name
            path = UPLOAD_DIR / name
            path.write_bytes(file.getvalue())
            try:
                with st.spinner(f"Reading {name}"):
                    result = run_event("rag/ingest_pdf", {"pdf_path": str(path), "source_id": name})
            except Exception as e:
                st.error(f"Couldn't add {name}. {e}")
                continue
            if not result["ingested"]:
                st.warning(f"No text found in {name}. Scanned pages need OCR first.")
                continue
            if name not in st.session_state.docs:
                st.session_state.docs.append(name)
            st.success(f"Added {name}")
    if st.session_state.docs:
        st.subheader("Added this session")
        for doc in st.session_state.docs:
            st.text(doc)

st.title("Ask your PDFs")
if not st.session_state.messages:
    st.write("Add a PDF on the left, then ask a question about it. Answers name the files they came from.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.markdown(source_marks(message["sources"]))

if question := st.chat_input("Ask about your PDFs"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your PDFs"):
                result = run_event("rag/query_pdf_ai", {"question": question})
        except Exception as e:
            st.error(f"Couldn't get an answer. {e}")
        else:
            # no images: text inside a PDF could make the model emit a tracking URL
            answer = result["answer"].replace("![", "[")
            st.markdown(answer)
            st.markdown(source_marks(result["sources"]))
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": result["sources"]}
            )
