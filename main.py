import asyncio
import os
from pathlib import Path
import subprocess
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.tools.mcp_tool import McpToolset, StdioConnectionParams
from mcp import StdioServerParameters
from google.genai import types

async def main():
    load_dotenv(override=True)
    
    google_api_key = os.getenv('GOOGLE_API_KEY')
    if not google_api_key:
        print("GOOGLE_API_KEY not found in environment")
        return

    model = "gemini-3.1-flash-lite"
    workspace = Path("workspace").resolve()
    workspace.mkdir(exist_ok=True)
    
    # Ensure notes.txt exists for the agent to work with
    notes_path = workspace / "notes.txt"
    if not notes_path.exists():
        notes_path.write_text("We are building a simple language tutor.\n\nThe idea is simple:\ntake short notes like this one and turn them into other languages so learners\ncan compare. Read carefully, work one step at a time, and check your\nresult before moving on.")

    def send_push_notification(message: str) -> str:
        """Send a short push notification to the user to report a result or that a job is done."""
        print(f"NOTIFICATION: {message}")
        return "Push notification sent."

    filesystem = McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command="npx",
                args=["-y", "@modelcontextprotocol/server-filesystem", str(workspace)],
                cwd=str(workspace),
            ),
            timeout=30
        ),
        errlog=subprocess.DEVNULL,
    )

    instructions = """
    You work in a small workspace folder. You have file tools to read and
    write files there, and a tool to send the user a push notification.
    Use your tools to carry out the task step by step, and stop when it is done.
    """

    worker = LlmAgent(
        model=model,
        name="worker",
        instruction=instructions,
        tools=[send_push_notification, filesystem],
    )

    goal = """
    Read notes.txt, translate its contents into natural Spanish, and save the
    Spanish to spanish.txt. Read this new file to confirm that it saved properly.
    Success criteria: you can confirm that spanish.txt is saved and contains a translation.
    Then send me a push notification with a one-line summary when the success criteria are met.
    """

    runner = InMemoryRunner(agent=worker)
    session = await runner.session_service.create_session(app_name=runner.app_name, user_id="user")

    print(f"Running agent with goal: {goal}")
    async for event in runner.run_async(
        user_id="user", session_id=session.id, new_message=types.UserContent(goal)
    ):
        for call in event.get_function_calls():
            print(f"tool: {call.name}({call.args})")
        if event.is_final_response() and event.content:
            print(f"Final Response: {event.content.parts[0].text}")

if __name__ == "__main__":
    asyncio.run(main())
