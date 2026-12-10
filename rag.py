import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load GOOGLE_API_KEY from .env
load_dotenv()


# 1. Load documents from the docs/ folder
def load_documents():
    loaders = []
    docs_path = "./docs"

    if not os.path.exists(docs_path):
        os.makedirs(docs_path)
        print("Created docs/ folder. Add your PDFs and text files there.")
        return []

    for file in os.listdir(docs_path):
        file_path = os.path.join(docs_path, file)
        if file.endswith(".pdf"):
            loaders.append(PyPDFLoader(file_path))
        elif file.endswith(".txt") or file.endswith(".md"):
            loaders.append(TextLoader(file_path, encoding="utf-8"))

    documents = []
    for loader in loaders:
        documents.extend(loader.load())

    return documents


# 2. Split documents into smaller chunks
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


# 3. Convert chunks to embeddings and store in ChromaDB
def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="./chroma_db",
    )
    return vectorstore


# 4. Build the chat chain with Gemini + Memory
def build_chain(vectorstore):
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.3,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful personal assistant. Answer the user's question using "
            "the retrieved context below. If the answer isn't in the context, say so.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    return llm, retriever, prompt


# Helper to extract plain text from Gemini's response content
def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def main():
    print("Loading documents...")
    documents = load_documents()

    if not documents:
        print("No documents found. Add files to the docs/ folder and try again.")
        return

    print(f"Loaded {len(documents)} documents")

    chunks = split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    vectorstore = create_vectorstore(chunks)
    print("Vector store created")

    llm, retriever, prompt = build_chain(vectorstore)
    chat_history = []  # stores the last 10 exchanges (20 messages)
    print("\nRAG Assistant ready. Type your questions (type 'quit' to exit):\n")

    while True:
        question = input("You: ")
        if question.lower() in ["quit", "exit", "q"]:
            break

        # Retrieve top 4 relevant chunks from ChromaDB
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)

        # Format prompt with context + chat history + question, then call Gemini
        messages = prompt.format_messages(
            context=context,
            chat_history=chat_history[-20:],
            question=question,
        )
        response = llm.invoke(messages)
        answer = extract_text(response.content)

        # Save exchange to memory
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))

        print(f"\nAssistant: {answer}")

        # Show unique source citations
        sources = []
        for doc in docs:
            src = os.path.basename(doc.metadata.get("source", "Unknown"))
            page = doc.metadata.get("page")
            label = f"{src} (p. {page + 1})" if page is not None else src
            if label not in sources:
                sources.append(label)
        print(f"Sources: {', '.join(sources)}\n")


if __name__ == "__main__":
    main()
