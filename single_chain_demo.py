import dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langchain_classic.prompts.chat import HumanMessagePromptTemplate
from langchain_classic.prompts.chat import ChatPromptTemplate

dotenv.load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# Create a simple prompt by using HumanMessagePromptTemplate
human_message_prompt = HumanMessagePromptTemplate.from_template(
    "Make up a funny company name for a company that produces {product}"
)

clat_prompt_template = ChatPromptTemplate.from_messages([human_message_prompt])

chain = clat_prompt_template | llm

topic = "travel"
funnyCOmpanyName = chain.invoke(input=topic).content

print(funnyCOmpanyName)
