from dotenv import load_dotenv
from google.adk.agents import Agent, SequentialAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.genai import types
import  asyncio

load_dotenv()

retry_config=types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504]
)

#Outline Agent: Creates the initial blog post outline
outline_agent = Agent(
    name="OutlineAgent",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    instruction="""Create a blog outline for a given topic with:
    1. A catchy headline
    2. An introduction hook
    3. 3-5 main sections which 2-3 bullet points for each
    4. A concluding thought""",
    output_key="blog_outline",
    # the result of the agent will be stored in the session state with this key.
)
print("outline_agent created.")

#Writer Agent": Writes the full blog post based on the outline from previous agent

writer_agent= Agent(
    name="WriterAgent",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    instruction="""Following the outline strictly: {blog_outline}
    Write a brief, 200 to 300 word blog post with an engaging and informative tone""",
    output_key="blog_draft",
)
print("writer_agent created")

#Editor Agent: Edits ans polishes the draft from writer agent
editor_agent= Agent(
    name="EditorAgent",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    instruction="""Edit this draft: {blog_draft}
    Your task is to polish the text by fixing grammatical errors, improving the flow and sentence
    structure, and enhancing overall quality.""",
    output_key="final_blog"
)
print("editor_agent created")

root_agent=SequentialAgent(
    name="BlogPipeline",
    sub_agents=[outline_agent, writer_agent, editor_agent],
)
print("root_agent created")

runner = InMemoryRunner(agent=root_agent)
response = asyncio.run(
    runner.run_debug(
        "Write a blog post about the benefits of multi-agent systems for software developers"
    )
)