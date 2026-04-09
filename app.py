import streamlit as st
import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains.retrieval_qa.base import RetrievalQA
 
from langchain_community.llms import Ollama

st.title("📄 Chat with Your PDF (Llama + Ollama)")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")   

if uploaded_file is not None:

    # Save PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    # Split text
    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)

    # Embeddings (still fine to use HuggingFace locally)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector DB
    vectorstore = FAISS.from_documents(texts, embeddings)
    retriever = vectorstore.as_retriever()

    llm = Ollama(
        model="llama3",   
        temperature=0.5
    )

    # QA Chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )

    # Query input
    query = st.text_input("Ask a question about the PDF")

    if query:
        result = qa.invoke({"query": query})
        st.write("### Answer")
        st.write(result["result"])