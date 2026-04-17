"""Capital city agent — registered as "default"."""

from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field

from .registry import AgentRegistry

class CountryInput(BaseModel):
    country: str = Field(description="The country to get information about.")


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
def build() -> LlmAgent:

    MODEL_NAME = "gemini-2.5-flash"

    instruction = (
        "You are a helpful agent that provides the capital city of a country using a tool.\n"
        "The user will provide the country name in a JSON format like {\"country\": \"country_name\"}.\n"
        "1. Extract the country name.\n"
        "2. Use the `get_capital_city` tool to find the capital.\n"
        "3. Respond clearly to the user, stating the capital city found by the tool.\n"
    )
    
    return LlmAgent(
        model=MODEL_NAME,
        name="capital_agent_tool",
        description="Retrieves the capital city using a specific tool.",
        instruction=instruction,
        tools=[get_capital_city],
        input_schema=CountryInput,
        output_key="capital_tool_result", # Store final text response
    )
