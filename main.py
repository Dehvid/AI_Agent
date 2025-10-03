import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool, AgentType
from langchain_community.tools import DuckDuckGoSearchRun


# Load API keys from .env
load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")


# --- Setup Gemini LLM ---
llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0,
    google_api_key=gemini_key
)

# --- Memory (remembers chat history) ---
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# --- Example tool: Search (replace with your API key if using SerpAPI) ---
# You can remove this part if you don’t need web search
search = DuckDuckGoSearchRun()
tools = [
    Tool(
        name="Search",
        func=search.run,
        description="Useful for answering questions about current events or factual knowledge."
    )
]

# --- Build agent with Gemini + tools ---
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)


def chat():
    print("🤖 Gemini Chat Agent (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye 👋")
            break
        response = agent.run(user_input)
        print("Bot:", response)


if __name__ == "__main__":
    chat()
