import dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage

dotenv.load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
agent = create_agent(model=llm, tools=[])
config = {"configurable": {"thread_id": "cli-session-1"}}


template = PromptTemplate.from_template("Translate this sentence '{sentence}' to {language}. just give the translation, nothing else")

language_name = input("Enter Language Name: ").strip()

while True:

    sentence = input("Sentence: ").strip()

    prompt = template.format_prompt(sentence=sentence, language=language_name)

    result = agent.invoke(
        {"messages": [HumanMessage(content=prompt.to_string())]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}\n")
