from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()

llm_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

print("\nStep 1: Preparing our document")
print("-" * 50)

document = """
Artificial Intelligence (AI) is transforming the way we live and work. Machine learning, a subset of AI, enables computers to learn from data without explicit programming. Deep learning, a type of machine learning, uses neural networks inspired by the human brain.
Natural Language Processing (NLP) is a branch of AI that helps computers understand and process human language. It's used in applications like translation, chatbots, and text analysis.
Computer Vision is another important field in AI. It enables machines to understand and process visual information from the world, like images and videos. Applications include facial recognition, autonomous vehicles, and medical image analysis.
Reinforcement Learning is a type of machine learning where agents learn by interacting with an environment. They receive rewards for good actions and penalties for bad ones. This is used in game playing, robotics, and autonomous systems.
"""

print("Document loaded. Length:", len(document), "characters")
print("\nPreview of the document:")
print(document[:100], "...\n")

print("\nStep 2: Chunking the document")
print("-" * 50)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", ". ", " "],
)

chunks = text_splitter.split_text(document)

print(f"Document has been split into {len(chunks)} chunks")
print("\nPreview of the first chunk:")
print(chunks[0], "\n")

print("\nStep 3: Embedding the chunks")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
)

print("Vector store created with following details:")
print(f"- Number of texts: {len(chunks)}")
print(f"- Embedding dimension: {len (embeddings.embed_query('test'))}")
print(f"- Database location: ./chroma_db")

print("\nStep 5: Testing similarity search")
print(document[:100], "...\n")

query = "What is reinforcement learning?"
results = vectorstore.similarity_search(query, k=1)

print(f"Query: {query}")
print("\nTop 1 most relevant chunks:")
for i, doc in enumerate (results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)
    print("-" * 30)

# Step 6: Set up RAG with Groq
print("\nStep 6: Setting up RAG pipeline")
print("-" * 50)

questions = [
    "What is reinforcement learning and how does it work?",
    "What are the main applications of computer vision?",
    "How is NLP used in real-world applications?"
]

print("\nAsking questions to our RAG system:")
for question in questions:
    print("\nQuestion:", question)
    try:
        retrieved_docs = vectorstore.similarity_search(question, k=2)
        context = "\n\n".join(doc.page_content for doc in retrieved_docs)

        prompt = (
            "Answer the question using only the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

        response = llm_client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
        )
        answer = response.choices[0].message.content
        print("Answer:", answer)
    except Exception as e:
        print("Error getting answer:", str(e))