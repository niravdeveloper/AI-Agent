from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate

import os
from dotenv import load_dotenv
from app.utils.document_loader import load_documents
from app.utils.text_splitter import split_documents

VECTOR_PATH = "vector_store/faiss_index"

load_dotenv()

class RAGPipeline:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(temperature=0)
        self.vectorstore = None
        self.qa_chain = None

    def ingest_documents(self):
        print("Loading documents...")
        docs = load_documents()

        print("Splitting documents...")
        chunks = split_documents(docs)

        print("Creating vector store...")
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.vectorstore.save_local(VECTOR_PATH)

        print("Ingestion complete!")
    def load_vectorstore(self):
        if os.path.exists(VECTOR_PATH):
            self.vectorstore = FAISS.load_local(
                VECTOR_PATH,
                self.embeddings,
                allow_dangerous_deserialization=True
            )

            retriever = self.vectorstore.as_retriever()

            prompt = PromptTemplate.from_template("""
            You are a healthcare policy assistant.
            Answer the question based only on the context.

            Context:
            {context}

            Question:
            {question}
            """)

            self.qa_chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | self.llm
                | StrOutputParser()
            )

    def ask(self, query: str):
        if not self.qa_chain:
            return {"answer": "System not initialized", "sources": []}

        result = self.qa_chain(query)

        sources = []
        for doc in result["source_documents"]:
            sources.append({
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page")
            })

        return {
            "answer": result["result"],
            "sources": sources
        }

rag_pipeline = RAGPipeline()