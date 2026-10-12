"""Streamlit app for uploading, searching, and visualizing plant-operation data.

Run from the project folder with:
    streamlit run app.py

Streamlit reruns this file after most UI actions. Long-lived AI resources and
per-browser index state are cached or restored below so those reruns stay safe.
"""

import os
import re
import uuid
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    layout="wide",
    page_title="Industrial Knowledge Brain",
    page_icon="🏭",
)

load_dotenv()

st.title("🏭 Plant Operations & Asset Intelligence Brain")
st.caption(
    "Graph-Augmented RAG System for Industrial Maintenance, P&ID QA & Compliance"
)

# ---------------------------------------------------------
# APPLICATION SETTINGS
# Tune ingestion and graph limits here without changing the UI flow below.
# ---------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_FILE_TYPES = {"txt", "csv", "md"}
CSV_ROWS_PER_DOCUMENT = 100
CSV_CHUNK_SIZE = 3500
CSV_CHUNK_OVERLAP = 350
DEFAULT_EVAL_QUESTIONS = [
    "What equipment or assets are mentioned in the dataset?",
    "Which standards or regulations are referenced?",
    "What maintenance issues or failure modes are described?",
]
GRAPH_MAX_DOCUMENTS = 60
GRAPH_MAX_NODES = 120
GRAPH_MAX_EDGES = 180
GRAPH_ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4}|[A-Z]{2,}-?\d+[A-Za-z0-9-]*)\b"
)
GRAPH_RELATIONSHIP_PATTERNS = [
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})"
            r"\s+(?:is|was|were|are)\s+(?:connected to|linked to|related to)\s+"
            r"([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})\b",
            re.IGNORECASE,
        ),
        "CONNECTED_TO",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})"
            r"\s+requires\s+"
            r"([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})\b",
            re.IGNORECASE,
        ),
        "REQUIRES_PART",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})"
            r"\s+(?:causes|triggers|results in)\s+"
            r"([A-Z][A-Za-z0-9-]*(?:\s+[A-Za-z0-9-]*){0,4})\b",
            re.IGNORECASE,
        ),
        "CAUSES",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})"
            r"\s+is governed by\s+"
            r"([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})\b",
            re.IGNORECASE,
        ),
        "GOVERNED_BY",
    ),
]

# Chroma data is stored outside the project and survives app restarts.
# Each browser gets a stable session ID in its URL, keeping its index separate.
SESSIONS_ROOT = Path.home() / ".plant_ai_rag" / "sessions"
SESSION_QUERY_PARAM = "knowledge_session"

# ---------------------------------------------------------
# BROWSER-SCOPED PERSISTENT STORAGE
# A session ID in the URL reconnects this browser to its own saved index
# after a Streamlit restart; different browser sessions remain isolated.
# ---------------------------------------------------------
session_id = st.query_params.get(SESSION_QUERY_PARAM, "")
if not re.fullmatch(r"[0-9a-f]{32}", session_id):
    session_id = uuid.uuid4().hex
    st.query_params[SESSION_QUERY_PARAM] = session_id
st.session_state.session_id = session_id

SESSION_DIR = SESSIONS_ROOT / st.session_state.session_id
SESSION_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# SHARED DATA HELPERS
# Filename, Chroma lifecycle, and text normalization helpers used by the
# ingestion, restore, and delete flows.
# ---------------------------------------------------------
def sanitize_filename(name: str) -> str:
    """Turn an uploaded filename into a safe, unique folder/collection name."""
    base = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    return base[:80]


def delete_vectorstore(vectorstore):
    """Delete a Chroma collection and release its file handles for Windows."""
    try:
        vectorstore.delete_collection()
    finally:
        vectorstore._client.close()


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def _is_technical_entity(candidate: str) -> bool:
    """Filter out common words so graph nodes favor useful equipment terms."""
    text = candidate.strip()
    if not text or len(text) < 2:
        return False
    # ignore generic filler words and very short common words
    if text.lower() in {"the", "this", "that", "these", "those", "with", "from", "into"}:
        return False
    if re.fullmatch(r"[A-Z]{2,}", text):
        return True
    if re.search(r"[0-9]", text):
        return True
    if re.search(r"\s", text):
        return True
    return text[0].isupper()


# ---------------------------------------------------------
# KNOWLEDGE GRAPH HELPERS
# Extract simple equipment/relationship patterns without making an LLM call.
# ---------------------------------------------------------
def extract_entities_and_edges(documents: Iterable) -> "nx.DiGraph":
    """Build a bounded graph from the supplied document chunks."""
    import networkx as nx

    graph = nx.DiGraph()
    technical_terms = (
        "Pump", "Valve", "Tank", "Vessel", "Compressor", "Motor", "Instrument",
        "Line", "Bearing", "Filter", "Pressure", "Temperature", "Flow",
        "P&ID", "Control", "Safety", "Alarm", "Relief", "Flare", "Separator",
    )

    def add_node(name: str, node_type: str = "Entity"):
        clean = normalize_text(name)
        if not clean:
            return
        clean = re.sub(r"\s+", " ", clean)
        if len(clean) > 120:
            return
        if clean not in graph and graph.number_of_nodes() >= GRAPH_MAX_NODES:
            return
        graph.add_node(clean, type=node_type, label=clean)

    def add_edge(source: str, target: str, relation: str):
        if graph.number_of_edges() >= GRAPH_MAX_EDGES:
            return
        if not source or not target:
            return
        source = re.sub(r"\s+", " ", source).strip()
        target = re.sub(r"\s+", " ", target).strip()
        if source == target:
            return
        add_node(source)
        add_node(target)
        if source not in graph or target not in graph:
            return
        graph.add_edge(source, target, title=relation)

    for document in documents:
        text = normalize_text(getattr(document, "page_content", ""))
        if not text:
            continue

        for term in technical_terms:
            if re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE):
                add_node(term, "DomainTerm")

        for match in GRAPH_ENTITY_PATTERN.finditer(text):
            candidate = match.group(0).strip()
            if _is_technical_entity(candidate):
                add_node(candidate, "Asset")

        for pattern, relation_name in GRAPH_RELATIONSHIP_PATTERNS:
            for match in pattern.finditer(text):
                if graph.number_of_edges() >= GRAPH_MAX_EDGES:
                    break
                source, target = match.groups()
                add_edge(source, target, relation_name)

    if graph.number_of_nodes() == 0:
        graph.add_node("Knowledge Base", type="Source", label="Knowledge Base")

    return graph


def build_graph_html(graph) -> str:
    """Render the graph with a lightweight browser-side force-directed layout."""
    from pyvis.network import Network

    net = Network(
        height="450px",
        width="100%",
        notebook=False,
        bgcolor="#111827",
        font_color="white",
        directed=True,
    )
    net.set_options(
        '{"physics":{"solver":"barnesHut",'
        '"stabilization":{"enabled":true,"iterations":60,"updateInterval":25}},'
        '"edges":{"smooth":false}}'
    )
    net.from_nx(graph)
    graph_path = str(SESSION_DIR / "graph.html")
    net.save_graph(graph_path)
    with open(graph_path, "r", encoding="utf-8") as graph_file:
        return graph_file.read()


# ---------------------------------------------------------
# RETRIEVAL AND QUALITY-EVALUATION HELPERS
# These functions retrieve evidence chunks and optionally score sample answers.
# ---------------------------------------------------------
def get_merged_documents_for_scope(vectorstores, query_scope: str, k: int = 5):
    """Return the most relevant chunks from one file or all indexed files."""
    if query_scope != "All indexed files":
        return vectorstores[query_scope].as_retriever(search_kwargs={"k": k}).invoke(st.session_state.get("user_query", ""))

    scored = []
    for fname, vs in vectorstores.items():
        try:
            hits = vs.similarity_search_with_score(st.session_state.get("user_query", ""), k=k)
            scored.extend(hits)
        except Exception:
            continue
    scored.sort(key=lambda pair: pair[1])
    return [doc for doc, _score in scored[:k]]


def evaluate_answer_quality(current_llm, vectorstores, sample_questions=None):
    """Check sample answers for retrieved context and source citations."""
    if not vectorstores:
        return []

    sample_questions = sample_questions or DEFAULT_EVAL_QUESTIONS
    rows = []

    for question in sample_questions:
        try:
            hits = []
            for vs in vectorstores.values():
                try:
                    hits.extend(vs.similarity_search_with_score(question, k=3))
                except Exception:
                    continue
            hits.sort(key=lambda pair: pair[1])
            docs = [doc for doc, _score in hits[:3]]

            if not docs:
                rows.append({"question": question, "grounded": 0, "citation": 0, "answerable": 0, "notes": "No retrievable context"})
                continue

            context = "\n\n".join(
                f"Source ({doc.metadata.get('source', 'Unknown')}):\n{doc.page_content}"
                for doc in docs
            )

            prompt = f"""
You are a precise industrial knowledge assistant.
Use only the context below; do not invent facts.
If the question cannot be answered from the context, say so explicitly.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
            answer = current_llm.invoke(prompt).content.strip()
            grounded = 1 if any(doc.metadata.get("source") for doc in docs) else 0
            citation = 1 if any(doc.metadata.get("source", "").lower() in answer.lower() for doc in docs) else 0
            answerable = 1 if "not enough information" not in answer.lower() and "cannot determine" not in answer.lower() else 0

            rows.append({
                "question": question,
                "grounded": grounded,
                "citation": citation,
                "answerable": answerable,
                "notes": answer[:120],
            })
        except Exception as exc:
            rows.append({
                "question": question,
                "grounded": 0,
                "citation": 0,
                "answerable": 0,
                "notes": f"Evaluation error: {exc}",
            })

    return rows


# ---------------------------------------------------------
# TEXT CHUNKING
# Keep this splitter dependency-light; the LangChain splitter package can
# pull in PyTorch, which is not needed for this app's character-based chunks.
# ---------------------------------------------------------
def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50):
    """Simple character-based splitter with no ML/PyTorch dependency."""
    if not text:
        return []

    text = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start += step

    return chunks


# ---------------------------------------------------------
# AI PIPELINE
# Cache the embedding model and chat client so Streamlit reruns do not reload
# them. FastEmbed uses ONNX; each uploaded file gets its own Chroma collection.
# ---------------------------------------------------------
@st.cache_resource
def load_rag_pipeline():
    """Load the local embedding model and optional Groq answer model once."""
    try:
        from langchain_community.embeddings import FastEmbedEmbeddings
        from langchain_groq import ChatGroq

        embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)

        groq_key = os.getenv("GROQ_API_KEY")

        if not groq_key:
            return embeddings, None, (
                "GROQ_API_KEY is not set. Embeddings are ready, "
                "but the answer-generation model is unavailable."
            )

        llm = ChatGroq(
            temperature=0,
            model_name="openai/gpt-oss-20b",
            groq_api_key=groq_key,
        )

        return embeddings, llm, None

    except Exception as e:
        return None, None, str(e)


# ---------------------------------------------------------
# RESTORE THIS BROWSER'S INDEXES
# Streamlit reruns the app after UI actions. Restore Chroma only once per
# browser session, then keep live vectorstores and document chunks in session state.
# ---------------------------------------------------------
with st.spinner("Loading AI Embeddings..."):
    embeddings, llm, init_error = load_rag_pipeline()

if init_error:
    st.error(f"AI initialization error: {init_error}")

st.session_state.llm = llm

# Maps filename -> its own persistent Chroma vectorstore instance.
if "file_vectorstores" not in st.session_state:
    st.session_state.file_vectorstores = {}
if "source_documents" not in st.session_state:
    st.session_state.source_documents = {}
if "index_restore_errors" not in st.session_state:
    st.session_state.index_restore_errors = []
if "knowledge_graph_html" not in st.session_state:
    st.session_state.knowledge_graph_html = None
if "knowledge_graph_summary" not in st.session_state:
    st.session_state.knowledge_graph_summary = None

if embeddings is not None and not st.session_state.get("indices_restored", False):
    from langchain_core.documents import Document
    from langchain_community.vectorstores import Chroma

    for file_dir in SESSION_DIR.iterdir():
        source_name_path = file_dir / ".source_filename"
        if not file_dir.is_dir() or not source_name_path.is_file():
            continue

        file_vectorstore = None
        try:
            filename = source_name_path.read_text(encoding="utf-8")
            file_vectorstore = Chroma(
                embedding_function=embeddings,
                persist_directory=str(file_dir),
                collection_name=sanitize_filename(filename),
            )
            records = file_vectorstore.get()
            ids = records.get("ids", [])
            if not ids:
                delete_vectorstore(file_vectorstore)
                file_vectorstore = None
                continue

            stored_documents = [
                Document(page_content=content, metadata=metadata or {})
                for content, metadata in zip(
                    records.get("documents") or [],
                    records.get("metadatas") or [],
                )
                if content is not None
            ]
            st.session_state.file_vectorstores[filename] = file_vectorstore
            st.session_state.source_documents[filename] = stored_documents
        except Exception as restore_error:
            if file_vectorstore is not None:
                file_vectorstore._client.close()
            st.session_state.index_restore_errors.append(
                f"{file_dir.name}: {restore_error}"
            )

    st.session_state.indices_restored = True

# ---------------------------------------------------------
# SIDEBAR: DATA INGESTION
# Uploads are transformed into Documents, split into chunks, embedded, and
# stored in a persistent per-file Chroma directory.
# ---------------------------------------------------------
st.sidebar.header("📥 Custom Industry Data Ingestion")

for restore_error in st.session_state.index_restore_errors:
    st.sidebar.error(f"Could not restore saved index ({restore_error}).")

uploaded_files = st.sidebar.file_uploader(
    "Upload Plant Manuals, Incident Logs, or PIDQA Datasets (.txt, .csv, .md)",
    type=["txt", "csv", "md"],
    accept_multiple_files=True,
)

if st.sidebar.button("Index Uploaded Files", type="primary"):
    if not uploaded_files:
        st.sidebar.warning("Please upload a supported dataset file first.")
    elif embeddings is None:
        st.sidebar.error("Embedding model is not available.")
    else:
        from langchain_core.documents import Document
        from langchain_community.vectorstores import Chroma

        indexed_count = 0

        for file in uploaded_files:
            filename = file.name
            file_ext = Path(filename).suffix.lower().lstrip(".")

            if file_ext not in SUPPORTED_FILE_TYPES:
                st.sidebar.warning(f"Unsupported file type for {filename}. Supported: {', '.join(sorted(SUPPORTED_FILE_TYPES))}.")
                continue

            try:
                # Convert CSV rows into readable text groups, or read a text file
                # as one source document before splitting it into smaller chunks.
                documents = []

                if file_ext == "csv":
                    try:
                        df = pd.read_csv(file)
                    except Exception as csv_error:
                        st.sidebar.error(f"Could not read {filename}: {csv_error}")
                        continue

                    for start in range(0, len(df), CSV_ROWS_PER_DOCUMENT):
                        row_group = df.iloc[start : start + CSV_ROWS_PER_DOCUMENT]
                        row_texts = []
                        for offset, row in enumerate(row_group.itertuples(index=False, name=None)):
                            values = [
                                f"{column}: {value}"
                                for column, value in zip(df.columns, row)
                                if pd.notna(value)
                            ]
                            if values:
                                row_texts.append(
                                    f"Row {start + offset}: " + " | ".join(values)
                                )

                        if row_texts:
                            documents.append(
                                Document(
                                    page_content="\n".join(row_texts),
                                    metadata={
                                        "source": filename,
                                        "row_start": int(start),
                                        "row_end": int(start + len(row_group) - 1),
                                    },
                                )
                            )
                else:
                    try:
                        content = file.read().decode("utf-8", errors="replace")
                    except Exception as txt_error:
                        st.sidebar.error(f"Could not read {filename}: {txt_error}")
                        continue

                    if content.strip():
                        documents.append(
                            Document(page_content=content, metadata={"source": filename})
                        )

                if not documents:
                    st.sidebar.warning(f"No readable content found in {filename}.")
                    continue

                chunks = []
                for document in documents:
                    chunk_size = CSV_CHUNK_SIZE if file_ext == "csv" else 500
                    chunk_overlap = CSV_CHUNK_OVERLAP if file_ext == "csv" else 50
                    pieces = split_text(
                        document.page_content,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    for piece_index, piece in enumerate(pieces):
                        metadata = dict(document.metadata)
                        metadata["chunk"] = piece_index
                        chunks.append(Document(page_content=piece, metadata=metadata))

                if not chunks:
                    st.sidebar.warning(f"No indexable content found in {filename}.")
                    continue

                file_dir = SESSION_DIR / sanitize_filename(filename)
                # Replace the old collection before indexing the new upload.
                # Deleting the collection (rather than its open SQLite files)
                # also avoids Windows file-lock errors.
                previous_vectorstore = st.session_state.file_vectorstores.pop(
                    filename,
                    None,
                )
                if previous_vectorstore is not None:
                    delete_vectorstore(previous_vectorstore)
                elif file_dir.exists():
                    stale_vectorstore = Chroma(
                        embedding_function=embeddings,
                        persist_directory=str(file_dir),
                        collection_name=sanitize_filename(filename),
                    )
                    delete_vectorstore(stale_vectorstore)

                st.session_state.source_documents.pop(filename, None)
                file_dir.mkdir(parents=True, exist_ok=True)

                file_vectorstore = Chroma(
                    embedding_function=embeddings,
                    persist_directory=str(file_dir),
                    collection_name=sanitize_filename(filename),
                )
                # Small batches keep memory bounded while indexing larger files.
                batch_size = 64
                progress = st.sidebar.progress(
                    0.0,
                    text=f"Indexing {filename}: 0/{len(chunks)} chunks",
                )
                for batch_start in range(0, len(chunks), batch_size):
                    batch = chunks[batch_start : batch_start + batch_size]
                    file_vectorstore.add_documents(batch)
                    indexed_so_far = batch_start + len(batch)
                    progress.progress(
                        indexed_so_far / len(chunks),
                        text=f"Indexing {filename}: {indexed_so_far}/{len(chunks)} chunks",
                    )
                progress.empty()
                (file_dir / ".source_filename").write_text(
                    filename,
                    encoding="utf-8",
                )

                st.session_state.file_vectorstores[filename] = file_vectorstore
                st.session_state.source_documents[filename] = chunks
                st.session_state.index_restore_errors = [
                    error
                    for error in st.session_state.index_restore_errors
                    if not error.startswith(f"{file_dir.name}:")
                ]
                st.session_state.knowledge_graph_html = None
                st.session_state.knowledge_graph_summary = None
                indexed_count += 1
                st.sidebar.success(
                    f"Indexed {filename}: {len(df) if file_ext == 'csv' else len(documents)} "
                    f"records into {len(chunks)} searchable chunks."
                )

            except Exception as ingest_error:
                st.sidebar.error(f"Indexing failed for {filename}: {ingest_error}")

        if indexed_count:
            st.sidebar.success(
                f"✅ Indexed {indexed_count} file(s) into separate collections."
            )

# ---------------------------------------------------------
# SIDEBAR: KNOWLEDGE-BASE MANAGEMENT
# Users can remove one indexed file or clear all of this browser's saved data.
# ---------------------------------------------------------
if st.sidebar.button("🗑️ Clear Entire Knowledge Base"):
    try:
        for file_vectorstore in st.session_state.file_vectorstores.values():
            delete_vectorstore(file_vectorstore)
        shutil.rmtree(SESSION_DIR)
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as clear_error:
        st.sidebar.error(f"Could not clear the knowledge base: {clear_error}")
    else:
        st.session_state.file_vectorstores = {}
        st.session_state.source_documents = {}
        st.session_state.index_restore_errors = []
        st.session_state.knowledge_graph_html = None
        st.session_state.knowledge_graph_summary = None
        st.sidebar.success("Knowledge base cleared.")
        st.rerun()

indexed_filenames = sorted(st.session_state.file_vectorstores.keys())

if indexed_filenames:
    st.sidebar.markdown("**📚 Indexed files (each its own DB):**")
    for fname in indexed_filenames:
        col1, col2 = st.sidebar.columns([4, 1])
        col1.caption(f"`{fname}`")
        if col2.button("🗑", key=f"remove_{fname}"):
            file_dir = SESSION_DIR / sanitize_filename(fname)
            try:
                delete_vectorstore(st.session_state.file_vectorstores[fname])
                shutil.rmtree(file_dir)
            except Exception as delete_error:
                st.sidebar.error(f"Could not delete {fname}: {delete_error}")
            else:
                del st.session_state.file_vectorstores[fname]
                st.session_state.source_documents.pop(fname, None)
                st.session_state.knowledge_graph_html = None
                st.session_state.knowledge_graph_summary = None
                st.rerun()
else:
    st.sidebar.caption("📚 Knowledge base is empty.")

# ---------------------------------------------------------
# MAIN INTERFACE
# The two tabs separate question answering from optional graph visualization.
# ---------------------------------------------------------
tab1, tab2 = st.tabs(["💬 Operational Copilot", "🕸️ Dynamic Knowledge Graph"])

# ---------------------------------------------------------
# TAB 1: QUESTION ANSWERING AND EVALUATION
# Retrieve a few relevant chunks first, then send only those chunks to Groq.
# ---------------------------------------------------------
with tab1:
    st.subheader("Query Asset Maintenance & Compliance Corpus")

    user_query = st.text_input(
        "Ask a technical question regarding the uploaded dataset:",
        "How many valves or instruments are connected in the dataset?",
    )

    scope_options = ["All indexed files"] + indexed_filenames
    query_scope = st.selectbox(
        "Search scope:",
        scope_options,
        help=(
            "Each uploaded file has its own separate database, so picking "
            "one file here searches ONLY that file. 'All indexed files' "
            "searches every file's database and merges the best matches."
        ),
    )

    col_query, col_eval = st.columns([1, 1])
    with col_query:
        run_query = st.button("Run Intelligence Query", type="primary")
    with col_eval:
        run_eval = st.button("Run QA Evaluation")

    if run_query:
        st.session_state.user_query = user_query
        current_llm = st.session_state.get("llm")
        vectorstores = st.session_state.file_vectorstores

        if not vectorstores:
            st.warning(
                "No Knowledge Base found. Upload a .txt, .csv, or .md file "
                "using the sidebar and click 'Index Uploaded Files'."
            )

        elif current_llm is None:
            st.error(
                "The answer-generation LLM is unavailable. "
                "Set GROQ_API_KEY in your .env file."
            )

        elif not user_query.strip():
            st.warning("Please enter a question.")

        else:
            try:
                k = 5
                with st.spinner("Searching indexed data..."):
                    if query_scope != "All indexed files":
                        target_vs = vectorstores[query_scope]
                        docs = target_vs.as_retriever(search_kwargs={"k": k}).invoke(user_query)
                    else:
                        scored = []
                        for vs in vectorstores.values():
                            hits = vs.similarity_search_with_score(user_query, k=k)
                            scored.extend(hits)
                        scored.sort(key=lambda pair: pair[1])
                        docs = [doc for doc, _score in scored[:k]]

                if not docs:
                    st.warning("No relevant documents were found for this question.")
                else:
                    context_parts = [
                        f"Source ({doc.metadata.get('source', 'Unknown')}):\n{doc.page_content}"
                        for doc in docs
                    ]
                    context = "\n\n".join(context_parts)

                    prompt = f"""
You are an expert industrial operations, P&ID analysis,
maintenance, and safety AI assistant.

Answer the user's question using ONLY the provided context.

Rules:
1. Do not invent facts.
2. If the context does not contain enough information, say so.
3. Keep the answer technically precise.
4. When possible, mention the source file.
5. For numerical questions, calculate only from the provided context.

CONTEXT:
{context}

QUESTION:
{user_query}

ANSWER:
"""

                    with st.spinner("Generating an answer with Groq..."):
                        response = current_llm.invoke(prompt)

                    st.markdown("### 🤖 AI Answer")
                    st.write(response.content)

                    st.markdown("---")
                    st.markdown("### 🔍 Source Citations")

                    for doc in docs:
                        source = doc.metadata.get("source", "Unknown")
                        preview = doc.page_content[:300]
                        st.info(f"📄 **File:** `{source}`\n\n_{preview}..._")

            except Exception as query_error:
                st.error(f"Query failed: {query_error}")

    if run_eval:
        current_llm = st.session_state.get("llm")
        vectorstores = st.session_state.file_vectorstores

        if not vectorstores:
            st.warning("Add indexed files before running evaluation.")
        elif current_llm is None:
            st.error("The answer-generation LLM is unavailable. Set GROQ_API_KEY in your .env file.")
        else:
            with st.spinner("Running QA quality checks..."):
                evaluation_rows = evaluate_answer_quality(current_llm, vectorstores)
            if evaluation_rows:
                st.markdown("### 📊 Simple QA Evaluation")
                st.dataframe(
                    pd.DataFrame(evaluation_rows),
                    use_container_width=True,
                    column_config={
                        "grounded": st.column_config.NumberColumn("Grounded", min_value=0, max_value=1),
                        "citation": st.column_config.NumberColumn("Citation", min_value=0, max_value=1),
                        "answerable": st.column_config.NumberColumn("Answerable", min_value=0, max_value=1),
                    },
                )

# ---------------------------------------------------------
# TAB 2: ON-DEMAND KNOWLEDGE GRAPH
# Graph work runs only on button click and its HTML is cached until the index
# changes, so ordinary queries and Streamlit reruns do not rebuild it.
# ---------------------------------------------------------
with tab2:
    st.subheader("Interactive Knowledge Graph")

    try:
        import streamlit.components.v1 as components

        if not st.session_state.file_vectorstores:
            st.info("Upload and index at least one document to generate a dynamic knowledge graph.")
        else:
            if st.button("Generate / Refresh Knowledge Graph"):
                all_docs = [
                    document
                    for documents in st.session_state.source_documents.values()
                    for document in documents
                ]
                if not all_docs:
                    st.warning("No indexed document content is available to generate the graph.")
                else:
                    sample_size = min(len(all_docs), GRAPH_MAX_DOCUMENTS)
                    if sample_size == len(all_docs):
                        graph_docs = all_docs
                    else:
                        graph_docs = [
                            all_docs[int(index * len(all_docs) / sample_size)]
                            for index in range(sample_size)
                        ]

                    with st.spinner(
                        f"Building graph from {sample_size} representative chunks "
                        f"(of {len(all_docs)})..."
                    ):
                        graph = extract_entities_and_edges(graph_docs)
                        for _node, attributes in graph.nodes(data=True):
                            if attributes.get("type") == "DomainTerm":
                                attributes["color"] = "#10B981"
                                attributes["shape"] = "box"
                            elif attributes.get("type") == "Asset":
                                attributes["color"] = "#3B82F6"
                                attributes["shape"] = "ellipse"
                            else:
                                attributes["color"] = "#F59E0B"
                                attributes["shape"] = "diamond"

                        st.session_state.knowledge_graph_html = build_graph_html(graph)
                        st.session_state.knowledge_graph_summary = (
                            graph.number_of_nodes(),
                            graph.number_of_edges(),
                            sample_size,
                            len(all_docs),
                        )

            if st.session_state.knowledge_graph_html:
                components.html(
                    st.session_state.knowledge_graph_html,
                    height=470,
                    scrolling=False,
                )
                node_count, edge_count, sampled_chunks, total_chunks = (
                    st.session_state.knowledge_graph_summary
                )
                with st.expander("Graph summary"):
                    st.write(f"Detected nodes: {node_count}")
                    st.write(f"Detected relationships: {edge_count}")
                    st.caption(
                        f"Graph built from {sampled_chunks} representative chunks "
                        f"out of {total_chunks}; visualization is capped at "
                        f"{GRAPH_MAX_NODES} nodes and {GRAPH_MAX_EDGES} relationships "
                        "for responsiveness."
                    )
            else:
                st.info("Generate the graph when needed. It will stay cached until the indexed data changes.")

    except Exception as graph_error:
        st.warning(f"Knowledge Graph rendering error: {graph_error}")

# ---------------------------------------------------------
# DIAGNOSTICS
# Show the active browser session, saved index location, and model status.
# ---------------------------------------------------------
with st.sidebar.expander("🔧 System Diagnostics"):
    st.write(f"**Embedding model:** `{EMBEDDING_MODEL}`")
    st.write(f"**Session ID:** `{st.session_state.session_id[:8]}...`")
    st.write(f"**Session storage:** `{SESSION_DIR}`")
    st.write(f"**Embeddings loaded:** {'✅' if embeddings is not None else '❌'}")
    st.write(f"**LLM loaded:** {'✅' if llm is not None else '❌'}")
    st.write(f"**Separate DBs indexed:** {len(indexed_filenames)}")
    st.caption(
        "Indexes persist across app restarts and are removed only when "
        "deleted here or when the knowledge base is cleared."
    )