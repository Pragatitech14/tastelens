from collections import deque

import pytest

from tastelens.data.store import Catalogue
from tastelens.domain import FrozenModel, Game, Review
from tastelens.llm.base import LLMError, Prompt


class FakeLLM:
    """Returns queued answers and records the prompts it was given."""

    def __init__(self, *answers: FrozenModel | LLMError) -> None:
        self.answers = deque(answers)
        self.prompts: list[Prompt] = []

    async def generate(self, prompt, schema):
        self.prompts.append(prompt)
        answer = self.answers.popleft()
        if isinstance(answer, LLMError):
            raise answer
        assert isinstance(answer, schema)
        return answer


@pytest.fixture
def catalogue() -> Catalogue:
    return Catalogue(
        [
            Game(id="1", title="Dark Cave", tags=("Horror", "Survival")),
            Game(id="2", title="Deep Cave", tags=("Horror", "Survival", "Co-op")),
            Game(id="3", title="Happy Farm", tags=("Farming", "Casual")),
            Game(id="4", title="Sunny Farm", tags=("Farming", "Casual", "Co-op")),
            Game(id="5", title="Gun Arena", tags=("FPS", "Multiplayer")),
        ]
    )


@pytest.fixture
def train_likes() -> list[list[str]]:
    return [["1", "2"], ["1", "2"], ["3", "4"], ["5"], ["5"], ["5"], ["5", "1"]]


@pytest.fixture
def reviews() -> tuple[Review, ...]:
    return (
        Review(game_id="1", text="The   dark made me “jump”. Loved surviving.", recommended=True),
        Review(game_id="3", text="Watering crops is boring.", recommended=False),
    )
