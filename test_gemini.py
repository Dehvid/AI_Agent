from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os

# Load your GEMINI_API_KEY from .env
load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")

# Initialize Gemini via LangChain
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",   # or "gemini-1.5-pro"
    google_api_key=gemini_key
)

# Send a simple message
response = llm.invoke([HumanMessage(content="Hello Gemini! What is 2 + 2?")])

print("Response:", response.content)
