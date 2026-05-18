import os
from langchainhub import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain_groq import ChatGroq
from ml_tools import ALL_TOOLS
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="llama3-70b-8192",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

react_prompt = hub.pull("hwchase17/react")

agent = create_react_agent(
    llm=llm,
    tools=ALL_TOOLS,
    prompt=react_prompt,
)

executor = AgentExecutor(
    agent=agent,
    tools=ALL_TOOLS,
    verbose=True,
    max_iterations=6,
    handle_parsing_errors=True,
)