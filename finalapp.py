## RAG Document QA with NVIDIA

# importing libraries
import streamlit as st
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings,ChatNVIDIA
from langchain.llms import Ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["NVIDIA_API_KEY"] = os.getenv("NVIDIA_API_KEY")

# loading llm
llm = ChatNVIDIA(model="google/gemma-4-31b-it")

## prompt
prompt = ChatPromptTemplate.from_template(
    """
    Answer the following questions based on the context only.
    Please answer most accurate response.
    <context>
        {context}
    </context>
    Question : {input}
    """
)

def create_embeddings():
    if "vectors" not in st.session_state:

        st.session_state.embeddings=NVIDIAEmbeddings()
        st.session_state.loader=PyPDFDirectoryLoader("./us_census") ## Data Ingestion
        st.session_state.docs=st.session_state.loader.load() ## Document Loading
        st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=700,chunk_overlap=50) ## Chunk Creation
        st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs[:30]) #splitting
        st.session_state.vectors=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings) #vector OpenAI embeddings

## streamlit web interface
st.title("RAG Document Q&A with Nvidia NIM")
user_input = st.text_input("Enter the query from the research papers")

if st.button("Create Embeddings"):
    create_embeddings()
    st.write("vector database is created")

if user_input:
    doc_chain = create_stuff_documents_chain(llm,prompt)
    retriver = st.session_state.vectors.as_retriever()
    rag_chain = create_retrieval_chain(retriver,doc_chain)

    response = rag_chain.invoke({"input":user_input})

    st.write(response['answer'])