"""
JazzWorld Multimodal Support Assistant (Streamlit)

A multimodal RAG assistant:
  - answers from text documents (tariffs, partner networks, troubleshooting, FAQs, refund policy)
  - answers from an image-based tariff table (text extracted with OCR, stored in data/ocr_tariff_rows.json)
  - retrieves the original troubleshooting diagram when a question needs it (metadata catalogue)
  - reads a customer billing screenshot together with the question (Gemini vision)
"""
import base64
import json
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_TITLE = "JazzWorld Support Assistant (Multimodal RAG)"   # change this line to rename the app
DATA_DIR = Path(__file__).parent / "data"
EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"

# Metadata assigned to each text document at load time
DOC_METADATA = {
    "roaming_tariffs.txt":          {"category": "tariff",          "status": "current"},
    "roaming_tariffs_extended.txt": {"category": "tariff",          "status": "current"},
    "local_tariffs.txt":            {"category": "local_tariff",    "status": "current"},
    "roaming_partner_networks.txt": {"category": "partner_network", "status": "current"},
    "troubleshooting.txt":          {"category": "troubleshooting", "status": "current"},
    "roaming_faqs.txt":             {"category": "faq",             "status": "current"},
    "refund_policy.txt":            {"category": "refund_policy",   "status": "current"},
    "refund_policy_archived.txt":   {"category": "refund_policy",   "status": "archived"},
    "general_services.txt":         {"category": "general_services","status": "current"},
}

INSTRUCTIONS = """You are a JazzWorld customer support assistant for roaming and mobile services.
Answer the customer's question using ONLY the text context and the attached images.
- If they do not contain the answer, or only part of it, say clearly which part you cannot answer from the knowledge base.
- Quote bundle codes, prices, dates and escalation codes exactly.
- A customer screenshot only shows what the customer supplied. It does not establish live account or refund status.
- Never claim that a refund has been approved or issued, and never state a network outage as fact. These need authorised verification.
- Keep the answer clear and short.
"""

EXAMPLES = {
    "Tariff from the image table": "Which bundle works in Saudi Arabia only, and what does it cost?",
    "Troubleshooting (diagram)": "A customer in Dubai has no registered network and manual partner selection did not help. What should support record and do next?",
    "Refund question (add the billing screenshot)": "I bought this bundle for my trip to Dubai but I still have no internet. Can I get a refund, and what should I do?",
    "Partner networks": "Which partner networks can a customer in Dubai select if automatic registration fails?",
    "Outside the knowledge base": "What is the weather like in Dubai?",
}


# ----------------------------------------------------------------------------------------------
# Knowledge base
# ----------------------------------------------------------------------------------------------
def build_documents():
    """Text chunks + OCR table rows + image catalogue entries, all with metadata."""
    docs = [
        Document(
            page_content=(DATA_DIR / filename).read_text(encoding="utf-8"),
            metadata={"source": filename, "content_type": "text", **meta},
        )
        for filename, meta in DOC_METADATA.items()
    ]
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(docs)

    counter = {}
    for c in chunks:
        n = counter.get(c.metadata["source"], 0) + 1
        counter[c.metadata["source"]] = n
        c.metadata["chunk_id"] = f"{c.metadata['source']}#{n}"

    # Text extracted from the image-based tariff table by OCR (see build_ocr.py)
    ocr = json.loads((DATA_DIR / "ocr_tariff_rows.json").read_text(encoding="utf-8"))
    ocr_docs = []
    for n, row in enumerate(ocr["rows"], 1):
        fields = "; ".join(f"{col}: {val}" for col, val in zip(ocr["header"], row))
        ocr_docs.append(Document(
            page_content=f"Roaming tariff supplement (extracted from {ocr['image']} by OCR). {fields}. {ocr['footnote']}",
            metadata={"source": ocr["image"], "content_type": "ocr_table_row", "category": "tariff",
                      "status": "current", "chunk_id": f"{ocr['image']}#row{n}", "image_path": ocr["image"]},
        ))

    # Metadata catalogue for the troubleshooting diagram
    catalogue = json.loads((DATA_DIR / "image_catalogue.json").read_text(encoding="utf-8"))
    catalogue_docs = []
    for entry in catalogue:
        text = (f"{entry['title']} ({entry['type']}). {entry['description']} "
                f"Topics: {', '.join(entry['topics'])}. Keywords: {', '.join(entry['keywords'])}.")
        catalogue_docs.append(Document(
            page_content=text,
            metadata={"source": entry["file_path"], "content_type": "image_catalogue", "category": "troubleshooting",
                      "status": "current", "chunk_id": f"image:{entry['image_id']}", "image_path": entry["file_path"]},
        ))

    return chunks + ocr_docs + catalogue_docs


@st.cache_resource(show_spinner="Loading the knowledge base (first start only)...")
def load_assistant(api_key, model_name):
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    os.environ["GOOGLE_API_KEY"] = api_key
    documents = build_documents()
    store = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL))
    store.add_documents(documents, ids=[d.metadata["chunk_id"] for d in documents])
    llm = ChatGoogleGenerativeAI(model=model_name)
    return {"store": store, "llm": llm, "n_chunks": len(documents)}


# ----------------------------------------------------------------------------------------------
# Retrieval and answer generation
# ----------------------------------------------------------------------------------------------
def retrieve(store, question, k=6, image_top_n=4):
    """Search everything; return text evidence and the original image files of matching catalogue entries."""
    results = store.similarity_search_with_score(
        question, k=k, filter=lambda d: d.metadata.get("status") == "current"
    )
    text_hits = [(d, s) for d, s in results if d.metadata["content_type"] != "image_catalogue"]
    image_paths = []
    for d, _ in results[:image_top_n]:   # a catalogue entry must rank near the top to trigger the image
        if d.metadata["content_type"] == "image_catalogue" and d.metadata["image_path"] not in image_paths:
            image_paths.append(d.metadata["image_path"])
    return text_hits, image_paths


def image_block(data, mime):
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}


def llm_text(response):
    if isinstance(response.content, list):
        return "".join(b.get("text", "") for b in response.content if isinstance(b, dict))
    return response.content


def answer_question(assistant, question, customer_image=None):
    """customer_image: optional (bytes, mime_type) tuple."""
    from langchain_core.messages import HumanMessage

    text_hits, image_paths = retrieve(assistant["store"], question)
    context = "\n\n".join(f"[{d.metadata['chunk_id']}] {d.page_content}" for d, _ in text_hits)

    content = [{"type": "text", "text": f"{INSTRUCTIONS}\nText context:\n{context}\n\nCustomer question: {question}"}]
    for path in image_paths:
        content.append({"type": "text", "text": f"Reference diagram retrieved from the knowledge base ({path}):"})
        content.append(image_block((DATA_DIR / path).read_bytes(), "image/png"))
    if customer_image:
        content.append({"type": "text", "text": "Screenshot supplied by the customer:"})
        content.append(image_block(*customer_image))

    for attempt in range(3):
        try:
            answer = llm_text(assistant["llm"].invoke([HumanMessage(content=content)]))
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10)   # the API may be briefly rate-limited; wait and retry

    return {"answer": answer, "text_hits": text_hits, "image_paths": image_paths}


# ----------------------------------------------------------------------------------------------
# User interface
# ----------------------------------------------------------------------------------------------
def get_secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name, default)


def main():
    load_dotenv()
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption("Training demo with fictional JazzWorld data. Answers come only from the knowledge base.")

    api_key = get_secret("GOOGLE_API_KEY")
    if not api_key:
        st.error("GOOGLE_API_KEY is missing. Add it in the app's Secrets (deployed) or in a .env file (local).")
        st.stop()
    model_name = get_secret("GEMINI_MODEL", DEFAULT_LLM_MODEL)

    try:
        assistant = load_assistant(api_key, model_name)
    except Exception as e:
        st.error(f"Could not start the assistant: {e}")
        st.stop()

    with st.sidebar:
        st.header("About")
        st.write(
            "This assistant combines:\n"
            "- text documents (tariffs, networks, troubleshooting, FAQs, refund policy)\n"
            "- a tariff table that exists only as an image (read with OCR)\n"
            "- a troubleshooting diagram, retrieved on demand\n"
            "- an optional billing screenshot you attach to your question"
        )
        st.caption(f"Knowledge base: {assistant['n_chunks']} searchable items. Model: {model_name}")
        example_name = st.selectbox("Try an example question", ["(type your own)"] + list(EXAMPLES))

    default_question = EXAMPLES.get(example_name, "")
    with st.form("ask"):
        question = st.text_area("Customer question", value=default_question, height=100)
        uploaded = st.file_uploader("Attach a customer screenshot (optional)", type=["png", "jpg", "jpeg"])
        use_sample = st.checkbox("Use the sample billing screenshot instead")
        submitted = st.form_submit_button("Ask the assistant")

    if not submitted:
        return
    if not question.strip():
        st.warning("Please type a question first.")
        return

    customer_image = None
    if uploaded is not None:
        customer_image = (uploaded.getvalue(), uploaded.type or "image/png")
    elif use_sample:
        customer_image = ((DATA_DIR / "billing_screenshot.png").read_bytes(), "image/png")

    with st.spinner("Searching the knowledge base and generating the answer..."):
        try:
            result = answer_question(assistant, question.strip(), customer_image)
        except Exception as e:
            st.error(f"Something went wrong while answering: {e}")
            return

    st.subheader("Answer")
    st.write(result["answer"])

    if result["image_paths"] or customer_image:
        st.subheader("Images used")
        cols = st.columns(2)
        with cols[0]:
            for path in result["image_paths"]:
                st.image(str(DATA_DIR / path), caption=f"Retrieved diagram: {path}")
        with cols[1]:
            if customer_image:
                st.image(customer_image[0], caption="Customer screenshot")

    with st.expander("Traceability: evidence the answer was based on"):
        if not result["text_hits"]:
            st.write("No text evidence was retrieved.")
        for d, score in result["text_hits"]:
            st.markdown(
                f"**{d.metadata['chunk_id']}** &nbsp; type: `{d.metadata['content_type']}` &nbsp; "
                f"category: `{d.metadata['category']}` &nbsp; similarity: {score:.3f}"
            )
            st.caption(d.page_content[:300] + ("..." if len(d.page_content) > 300 else ""))
        if result["image_paths"]:
            st.markdown("**Original image retrieved via the metadata catalogue:** " + ", ".join(result["image_paths"]))


main()
