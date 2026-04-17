"""Capital city agent — registered as "default"."""

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from .registry import AgentRegistry


@tool
def get_capital_city(country: str) -> str:
    """Retrieves the capital city of a given country."""
    capital_cities = {
        "united states": "Washington, D.C.",
        "canada": "Ottawa",
        "france": "Paris",
        "japan": "Tokyo",
    }
    return capital_cities.get(
        country.lower(),
        f"Sorry, I couldn't find the capital for {country}.",
    )


@AgentRegistry.register("default")
def build():
    MODEL_NAME = "gemini-2.5-flash"

    system_prompt = (
        "You are a helpful agent that provides the capital city of a country using a tool.\n"
        "1. Extract the country name from the user's message.\n"
        "2. Use the `get_capital_city` tool to find the capital.\n"
        "3. Respond clearly to the user, stating the capital city found by the tool.\n"
    )

    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0)

    return create_react_agent(
        model=llm,
        tools=[get_capital_city],
        prompt=system_prompt,
    )
