# collegeadmin-project
# Agentic RAG-Based Question Answering System

This project is an agentic Retrieval-Augmented Generation (RAG) based question-answering
system designed to handle college-related queries using information extracted from PDF documents.

## Project Overview
The system processes college-related PDF documents, converts them into vector embeddings,
and retrieves relevant context to generate accurate, context-aware answers. The agentic
workflow ensures reliable responses while minimizing hallucinations.

## Key Features
- Agentic RAG-based architecture for intelligent question answering
- PDF document loading and processing
- Text chunking for efficient retrieval
- Embedding generation and storage in a vector database
- Context-based retrieval for accurate responses
- Reduced hallucinations by grounding answers in source documents

## Technologies Used
- Python
- LangChain
- Large Language Models (LLMs)
- Vector Database (FAISS / Chroma / similar)
- PDF Processing Libraries

## System Workflow
1. Load college-related PDF documents
2. Split text into manageable chunks
3. Generate embeddings for each chunk
4. Store embeddings in a vector database
5. Retrieve relevant context based on user queries
6. Generate grounded answers using LLMs

## How to Run the Project
1. Clone the repository
2. Install required dependencies
```bash
pip install -r requirements.txt
