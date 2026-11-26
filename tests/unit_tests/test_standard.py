"""LangChain standard unit tests (langchain-tests ToolsUnitTests) for every SupaBird tool."""

from typing import Any, Dict, Tuple, Type

import pytest
from langchain_core.tools import BaseTool

pytest.importorskip("langchain_tests", reason="langchain-tests needs Python 3.11+")

from langchain_tests.unit_tests import ToolsUnitTests  # noqa: E402

from langchain_supabird import (
    SupaBirdAddPostingSlotTool,
    SupaBirdCreatePostTool,
    SupaBirdGeneratePostIdeasTool,
    SupaBirdGetAccountTool,
    SupaBirdGetJobTool,
    SupaBirdGetPostTool,
    SupaBirdListConnectedSocialsTool,
    SupaBirdListDraftsTool,
    SupaBirdListPublishedPostsTool,
    SupaBirdListSavedIdeasTool,
    SupaBirdListScheduledPostsTool,
    SupaBirdListSocialSetsTool,
    SupaBirdUnschedulePostTool,
)

FAKE_KEY = "sb_unit_test_key"


class _Base(ToolsUnitTests):
    tool_class: Type[BaseTool]
    example: Dict[str, Any] = {}

    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return self.tool_class

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": FAKE_KEY}

    @property
    def tool_invoke_params_example(self) -> dict:
        return self.example

    @property
    def init_from_env_params(self) -> Tuple[dict, dict, dict]:
        return {"SUPABIRD_API_KEY": FAKE_KEY}, {}, {}


class TestGetAccountStandard(_Base):
    tool_class = SupaBirdGetAccountTool


class TestListSocialSetsStandard(_Base):
    tool_class = SupaBirdListSocialSetsTool


class TestListConnectedSocialsStandard(_Base):
    tool_class = SupaBirdListConnectedSocialsTool
    example = {"social_set": "mybrand"}


class TestCreatePostStandard(_Base):
    tool_class = SupaBirdCreatePostTool
    example = {"text": "Hello", "when": "scheduled_at", "scheduled_at": "2030-01-01T10:00:00Z"}


class TestUnschedulePostStandard(_Base):
    tool_class = SupaBirdUnschedulePostTool
    example = {"post_id": "abc123"}


class TestGetPostStandard(_Base):
    tool_class = SupaBirdGetPostTool
    example = {"post_id": "abc123"}


class TestListScheduledStandard(_Base):
    tool_class = SupaBirdListScheduledPostsTool
    example = {"limit": 5}


class TestListPublishedStandard(_Base):
    tool_class = SupaBirdListPublishedPostsTool
    example = {"limit": 25}


class TestListDraftsStandard(_Base):
    tool_class = SupaBirdListDraftsTool
    example = {"limit": 10}


class TestListSavedIdeasStandard(_Base):
    tool_class = SupaBirdListSavedIdeasTool
    example = {"source": "ideas_lab", "limit": 10}


class TestGeneratePostIdeasStandard(_Base):
    tool_class = SupaBirdGeneratePostIdeasTool
    example = {"writing_style": "creators", "creators": ["levelsio"], "number_of_posts": 5}


class TestGetJobStandard(_Base):
    tool_class = SupaBirdGetJobTool
    example = {"job_id": "job_1"}


class TestAddPostingSlotStandard(_Base):
    tool_class = SupaBirdAddPostingSlotTool
    example = {"weekday": "monday", "local_time": "09:30"}
