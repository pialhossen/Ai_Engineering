import os
import dotenv
from langchain_groq import ChatGroq
dotenv.load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
)

response = llm.invoke("Explain fast inference in two sentences.")
print(response.content)
