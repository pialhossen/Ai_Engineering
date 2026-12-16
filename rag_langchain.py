import os
import dotenv
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

PDF_PATH = "./Artificial Intelligence_ A Comprehensive Overview.pdf"
CHROMA_DIR = Path("./chroma_ai_overview")
COLLECTION_NAME = "ai_overview"

dotenv.load_dotenv()


def load_and_split_pdf(file_path: str):
    loader = PyMuPDF4LLMLoader(file_path=file_path, mode="single")
    docs = loader.load()

    # header_splitter = MarkdownHeaderTextSplitter(
    #     headers_to_split_on=[
    #         ("#", "title"),
    #         ("##", "section"),
    #         ("###", "subsection"),
    #     ],
    #     strip_headers=False,
    # )
    # md_sections = header_splitter.split_text(docs[0].page_content)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", "! ", "? "],
    )
    # return text_splitter.split_documents(md_sections)
    return text_splitter.split_documents(docs)


def get_vectorstore(embedding_model) -> Chroma:
    # Only parse, chunk, and embed when the persisted directory does not exist yet
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        print(f"Loading existing Chroma store from {CHROMA_DIR}...")
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_model,
            persist_directory=str(CHROMA_DIR),
        )

    print("Chroma store not found. Loading, chunking, and embedding PDF once...")
    chunks = load_and_split_pdf(PDF_PATH)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )


def format_docs(docs) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def main():
    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
    )

    vectorstore = get_vectorstore(embedding_model)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
    )

    prompt = ChatPromptTemplate.from_template(
        """Answer the question using only the provided context. If the context does not contain the answer, say you don't know.
        Context:
        {context}

        Question:
        {question}
        """
    )

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    question = "What is computer vision?"
    answer = rag_chain.invoke(question)
    print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()