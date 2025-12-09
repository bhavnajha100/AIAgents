from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.tools import google_search, AgentTool
from google.genai import types
import asyncio

print("ADK Components imported Successfully. ")

load_dotenv()

retry_config=types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504]
)

#Research Agent: uses google search tool and fetches the findings
research_agent = Agent(
    name="ResearchAgent",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    instruction="""You are a specialised research agent. Your only job is to use the google_search
    tool to find 2-3 pieces of relevant information on the given topic and present the findings with
    citations.""",
    tools=[google_search],
    output_key="research_findings", #The result of this agent will be stored in the session state with this key
)
print("research_agent created")

#Sumamrizer Agent: Its job is to summarize the text it receives.
summarizer_Agent= Agent(
    name="SummarizerAgent",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    # The instruction is modified to request a bulleted list for clear output format.
    instruction="""Read the provided research findings: {research_findings}
    Create a concise summary as bulleted list with 3-5 key points.""",
    output_key="final_summary",
)
print("summarizer_Agent created.")

# Root Coordinator: Orchestrates the workflow by calling the sub-agents as tools.
root_agent=Agent(
    name="ResearchCoordinator",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    # This instruction tells the root agent how to use its tools(which are the other agents).
    instruction="""You are a research coordinator. Your goal is to answer the user's query by 
    orchestrating a workflow.
    1. First, you MUST call the `ResearchAgent` tool to find relevant information on the topic provided
    by the user.
    2. Next, after receiving the research findings, you MUST call the `SummarizerAgent` tool to create
    a concise memory.
    3. Finally, present the final summary clearly to the user as your response.""",
    tools=[AgentTool(research_agent), AgentTool(summarizer_Agent)],
)
print("root_agent created")

runner = InMemoryRunner(agent=root_agent)
response = asyncio.run(
    runner.run_debug(
        "Write a blog post about the benefits of Vitamin D in human body"
    )
)
print(response)
