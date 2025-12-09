from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.tools import google_search
from google.genai import types
import asyncio

load_dotenv()

print(" ADK components imported successfully. ")

retry_config=types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429,500,503,504]
)
# Building an Agent that can perform the action of Google search

#Define Agent
root_agent = Agent(
    name="search_Assistant",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    description="A Simple Agenet that can answer General Questions.",
    instruction="You are a helpful assistant. Use Google Search for current info or if unsure.",
    tools=[google_search],
)

print("Root Agent defined")

# Run Agent
runner = InMemoryRunner(agent=root_agent)
print("Runner Created.")

response = asyncio.run(
    runner.run_debug(
        "What is the weather in Arlington VA?"
    )
)
print(response)