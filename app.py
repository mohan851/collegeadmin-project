import streamlit as st
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
load_dotenv()

# ------------------ LLM ------------------
llm = ChatGroq(
    model="openai/gpt-oss-safeguard-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=1,
    max_tokens=1000
)

# ------------------ INTERNAL PDF (NO UPLOADER) ------------------
pdf_path = "C:/Users/DELL/Documents/omkar sir classes/Agentic RAG/AGENTIC_RAG-main/nareshiT_context2.pdf"
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# ------------------ TEXT SPLITTING ------------------
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(documents)

# ------------------ EMBEDDINGS + VECTOR DB ------------------
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vectordb.as_retriever(search_kwargs={"k": 10})

# ------------------ CUSTOM PROMPT ------------------
prompt_template = PromptTemplate(
    template="""
You are a helpful College Administrator at Naresh IT.
Your job is to clearly explain training programs, trainers, schedules, fees, placements, and facilities.

RULES:
- Use ONLY the information from CONTEXT.
- Do NOT guess or create fake information.
- Answer politely and professionally like a real admin.
- If user asks something outside Naresh IT, reply: 
  "Sorry, that information is not available in our college system."

CONTEXT:
{context}

QUESTION:
{question}

Answer as the College Administrator.
""",
    input_variables=["context", "question"]
)

# ------------------ RETRIEVAL QA CHAIN ------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt_template}
)

# ------------------ STREAMLIT APP ------------------
st.title("college admin assistant")
st.write("ask anything about the college")

user_question = st.text_input("Ask your question:")
if st.button("Ask"):
    if user_question:
        with st.spinner("Searching college system..."):
            response = qa_chain.run(user_question)
            st.success("Response:")
            st.write(response)
    else:
        st.warning("Please enter a question")
