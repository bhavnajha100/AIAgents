from dotenv import load_dotenv
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.agents import Agent, LoopAgent, SequentialAgent
from google.adk.tools import FunctionTool
from google.genai import types
import asyncio

load_dotenv()

retry_config= types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504]
)

#This agent runce once at the beginning to create the first draft.
initial_writer_agent= Agent(
    name="InitialWriterAgent",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    instruction="""Based on the user's prompt, write the first draft of a short story (around 100-150 words).
    Output only the short text, with no introduction or explanation.""",
    output_key="current_story",
)
print("initial_writer_agent created.")

#This agent's only job is to provide feedback or the approval signal. It has no tools.
critic_agent = Agent(
    name="CriticAgent",
    model=Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    instruction="""You are a constructive story critic. Review the storey provided below.
    Story: {current_story}
    Evaluate the story's plot, characters, and pacing.
    - If the story is well-written and complete, you MUST respond with the exact phrase: "APPROVED"
    - Otherwise, provide 2-3 specific, actionable suggestions for improvement.""",
    output_key="critique",
)
print("critic_agent is created ")

#This is the function that the RefinerAgent will call to exit the loop.
def exit_loop():
    """Call this function ONLY when the critique is 'APPROVED' indicating the story is finished and no more changes are needed."""
    return {"status": "approved", "message": "Story approved. Exiting refinement loop."}

print("exit_loop function is created")

# This agent refines the story based on critique OR calls the exit_loop function.
refiner_agent = Agent(
    name="RefinerAgent",
    model= Gemini(
        model="gemini-2.5-flash-lite",
        retry_options=retry_config
    ),
    instruction="""You are a story refiner. You have a story draft and critique.
    Story Draft: {current_story}
    Critique: {critique}
    Your task is to analyze the critique.
    - IF the critique is EXACTLY "APPROVED", you MUST call the 'exit_loop' function and nothing else.
    - OTHERWISE, rewrite the story draft to fully incorporate the feedback from the critique.""",
    output_key="current_story",
    tools=[FunctionTool(exit_loop)
           ],
)
print("refiner_agent is created.")

# The LoopAgent contains the agents that will run repeatedly: Critic -> Refiner.
story_refinement_loop = LoopAgent(
    name="StoryRefinementLoop",
    sub_agents=[critic_agent, refiner_agent],
    max_iterations=2,
)

# The root agent is  a SequentialAgent that defines overall workflow: Initial Write -> Refinement Loop.
root_agent = SequentialAgent(
    name="StoryPipeline",
    sub_agents=[initial_writer_agent, story_refinement_loop],
)
print("Loop and Sequential Agents created.")

runner = InMemoryRunner(agent=root_agent)
response = asyncio.run(
    runner.run_debug( "Write a short story about a man that got lost mysteriously.")

)
