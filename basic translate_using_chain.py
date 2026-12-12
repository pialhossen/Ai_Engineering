import dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

dotenv.load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
template = PromptTemplate.from_template("Translate this sentence '{sentence}' to {language}. just give the translation, nothing else")
parser = StrOutputParser()

language_name = input("Enter Language Name: ").strip()

translation_chain = template | llm | parser

while True:
    sentence = input("Sentence: ").strip()

    result = translation_chain.invoke(
        {"sentence": sentence, "language": language_name}
    )
    print(f"AI: {result}\n")