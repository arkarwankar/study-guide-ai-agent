import streamlit as st
import pandas as pd
#from sentence_transformers import SentenceTransformer
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter

from langchain.document_loaders import TextLoader
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain.agents import initialize_agent, Tool
from langchain.agents.agent_types import AgentType
from langchain.docstore.document import Document
import tempfile
import os

# Initialize embedding model and LLM
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = Ollama(model="llama2")

# Streamlit UI
st.title("📚 Generative AI Agent for Study Guide Creation")
st.write("Upload educational content and generate summaries, Q&A, or flashcards using LangChain and Ollama.")

# File upload
uploaded_file = st.file_uploader("Upload a CSV or TXT file", type=["csv", "txt"])

# Output type selection
output_type = st.selectbox("Select output type", ["Summary", "Q&A", "Flashcards"])

# Process file and generate output
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_file_path = tmp_file.name

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(tmp_file_path)
        text = "\n".join(df.astype(str).apply(" ".join, axis=1))
    else:
        with open(tmp_file_path, "r", encoding="utf-8") as f:
            text = f.read()

    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_text(text)
    documents = [Document(page_content=t) for t in texts]

    vectorstore = Chroma.from_documents(documents, embedding_model)

    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())
    tools = [
        Tool(name="StudyGuideQA", func=qa_chain.run, description="Answer questions based on the study material")
    ]

    agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True)

    st.subheader("Generated Output")
    if output_type == "Summary":
        prompt = "Please summarize the uploaded educational content."
        result = agent.run(prompt)
        st.write(result)
    elif output_type == "Q&A":
        prompt = "Generate a list of questions and answers based on the uploaded educational content."
        result = agent.run(prompt)
        st.write(result)
    elif output_type == "Flashcards":
        prompt = "Create flashcards from the uploaded educational content. Format: Question - Answer."
        result = agent.run(prompt)
        st.write(result)

    os.remove(tmp_file_path)
