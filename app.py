import os
import streamlit as st
from langchain_chroma import Chroma
from langchain_postgres import PGVector
from langchain_core.messages import AIMessage, HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings

from rag import build_chain, extract_text, load_documents, split_documents

st.set_page_config(page_title="Personal RAG Assistant", page_icon="📚")
st.title("📚 Personal RAG Assistant with Memory")


@st.cache_resource
def get_chain():
    """Load or build the vector store (Azure pgvector if configured, else ChromaDB)."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    pg_conn = os.getenv("PGVECTOR_CONNECTION_STRING")

    if pg_conn:
        vectorstore = PGVector(
            embeddings=embeddings,
            collection_name="personal_rag_docs",
            connection=pg_conn,
            use_jsonb=True,
        )
        # Index documents if the collection is empty
        if not vectorstore.similarity_search("test", k=1):
            documents = load_documents()
            if not documents:
                return None, None, None
            chunks = split_documents(documents)
            vectorstore.add_documents(chunks)
    else:
        db_path = "./chroma_db"
        if os.path.exists(db_path) and os.listdir(db_path):
            vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)
        else:
            documents = load_documents()
            if not documents:
                return None, None, None
            chunks = split_documents(documents)
            vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=db_path)

    return build_chain(vectorstore)


llm, retriever, prompt = get_chain()

if llm is None:
    st.warning("No documents found in `./docs`. Add PDF, `.txt`, or `.md` files and refresh.")
    st.stop()

# Sidebar: Daily Digest feature
with st.sidebar:
    st.header("📋 Daily Digest")
    st.caption("Get a quick summary of key topics across your documents.")
    if st.button("Generate Daily Digest"):
        with st.spinner("Summarizing your documents..."):
            docs = load_documents()
            combined_text = "\n\n".join(doc.page_content for doc in docs)[:12000]
            digest_prompt = (
                "Create a concise Daily Digest of the following documents. "
                "Include: 1) Main Topics, 2) Key Highlights, and 3) Notable Details.\n\n"
                f"{combined_text}"
            )
            digest_res = llm.invoke(digest_prompt)
            st.markdown(extract_text(digest_res.content))

# Initialize chat history in Streamlit session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                st.write(", ".join(msg["sources"]))

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            docs = retriever.invoke(question)
            context = "\n\n".join(doc.page_content for doc in docs)

            messages = prompt.format_messages(
                context=context,
                chat_history=st.session_state.chat_history[-20:],
                question=question,
            )
            response = llm.invoke(messages)
            answer = extract_text(response.content) or "I couldn't generate an answer. Try rephrasing."

            sources = []
            for doc in docs:
                src = os.path.basename(doc.metadata.get("source", "Unknown"))
                page = doc.metadata.get("page")
                label = f"{src} (p. {page + 1})" if page is not None else src
                if label not in sources:
                    sources.append(label)

            st.markdown(answer)
            with st.expander("Sources"):
                st.write(", ".join(sources))

    st.session_state.chat_history.append(HumanMessage(content=question))
    st.session_state.chat_history.append(AIMessage(content=answer))
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
