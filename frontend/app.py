import streamlit as st
import requests

BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="IntelliDoc QA",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        max-width: 860px;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] td {
        font-size: 0.88rem !important;
        line-height: 1.65 !important;
    }

    [data-testid="stChatMessage"] h3 {
        font-size: 0.95rem !important;
        font-weight: 700 !important;
        margin-top: 1.1rem !important;
        margin-bottom: 0.3rem !important;
        color: #e2e8f0;
    }

    [data-testid="stChatMessage"] hr {
        margin: 0.5rem 0 !important;
        border-color: #334155 !important;
    }

    [data-testid="stChatMessage"] code {
        font-size: 0.78rem !important;
        background: #1e293b !important;
        color: #7dd3fc !important;
        padding: 1px 6px !important;
        border-radius: 4px !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] label {
        font-size: 0.82rem !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #1e293b !important;
        border-radius: 10px;
        padding: 0.6rem 1rem;
    }

    .footer-tip {
        font-size: 0.75rem;
        color: #64748b;
        text-align: center;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

st.title("📚 IntelliDoc QA")

with st.sidebar:
    st.header("📖 About")
    st.write(
        "Ask questions about your documents using a Retrieval-Augmented "
        "Generation (RAG) system powered by Endee."
    )

    st.header("💡 Example Questions")
    st.write("- What is the main topic?")
    st.write("- Summarize the document")
    st.write("- What are the key findings?")

    st.divider()

    st.header("📁 Document Upload")
    st.caption("Upload a document to add to the knowledge base")

    uploaded_file = st.file_uploader(
        "Drag and drop file here",
        type=["txt", "pdf", "docx", "md"],
        help="Limit 200MB per file • TXT, PDF, DOCX, MD",
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        st.info(f"📄 **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

        if st.button("📤 Upload Document", type="primary"):
            try:
                with st.spinner(f"Uploading {uploaded_file.name}..."):
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    }
                    upload_response = requests.post(
                        f"{BACKEND_URL}/ingest", files=files, timeout=30
                    )

                if upload_response.status_code == 200:
                    result = upload_response.json()
                    st.success(f"✅ Uploaded successfully!")
                    if "chunks" in result:
                        st.caption(f"📊 Processed into {result['chunks']} chunks")
                    st.session_state.uploaded_files = st.session_state.get(
                        "uploaded_files", []
                    )
                    st.session_state.uploaded_files.append(uploaded_file.name)
                    st.rerun()
                else:
                    st.error(f"❌ Upload failed: {upload_response.text}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to backend.")
            except Exception as e:
                st.error(f"❌ Upload error: {str(e)}")

    if st.session_state.get("uploaded_files"):
        st.divider()
        st.subheader("📚 Uploaded Documents")
        for file_name in st.session_state.uploaded_files:
            st.text(f"📄 {file_name}")

    st.divider()

    if st.button("🧹 Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    if st.button("🗑️ Clear All Documents"):
        try:
            response = requests.delete(f"{BACKEND_URL}/documents", timeout=10)
            if response.status_code == 200:
                st.session_state.uploaded_files = []
                st.success("✅ All documents cleared")
                st.rerun()
            else:
                st.error("❌ Failed to clear documents")
        except Exception:
            st.error("❌ Cannot connect to backend")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown(message["content"], unsafe_allow_html=False)
        else:
            st.markdown(message["content"])

if prompt := st.chat_input("Ask something about your documents..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        full_response = ""

        try:
            with st.spinner("🔍 Searching documents..."):
                res = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"q": prompt},
                    timeout=30,
                )

            if res.status_code == 200:
                data = res.json()
                answer   = data.get("answer", "No answer found.")
                sources  = data.get("sources", [])

                st.markdown(answer)
                full_response = answer

                if sources:
                    with st.expander("📚 Sources", expanded=False):
                        for i, source in enumerate(sources, 1):
                            if isinstance(source, dict):
                                name = source.get(
                                    "metadata", {}
                                ).get("source", f"Source {i}")
                                text = source.get(
                                    "content", source.get("text", str(source))
                                )
                            else:
                                name = f"Source {i}"
                                text = str(source)

                            st.markdown(f"**{name}**")
                            st.caption(
                                text[:400] + "…" if len(text) > 400 else text
                            )
                            if i < len(sources):
                                st.divider()

            else:
                full_response = f"❌ Server error {res.status_code}: {res.text}"
                st.error(full_response)

        except requests.exceptions.ConnectionError:
            full_response = "❌ Cannot connect to backend. Make sure it's running."
            st.error(full_response)

        except requests.exceptions.Timeout:
            full_response = "⏰ Request timed out. Try again or simplify your query."
            st.error(full_response)

        except Exception as e:
            full_response = f"❌ Error: {str(e)}"
            st.error(full_response)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )

st.markdown(
    '<p class="footer-tip">💡 Tip: Upload documents in the sidebar first, '
    "then ask questions about their content!</p>",
    unsafe_allow_html=True,
)