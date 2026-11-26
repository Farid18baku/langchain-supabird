"""SupaBird toolkit."""

from __future__ import annotations

from typing import Any, List

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import ConfigDict, Field, model_validator

from langchain_supabird._client import SupaBirdAPIWrapper
from langchain_supabird.tools import (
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

_READ_TOOLS = (
    SupaBirdGetAccountTool,
    SupaBirdListSocialSetsTool,
    SupaBirdListConnectedSocialsTool,
    SupaBirdGetPostTool,
    SupaBirdListScheduledPostsTool,
    SupaBirdListPublishedPostsTool,
    SupaBirdListDraftsTool,
    SupaBirdListSavedIdeasTool,
    SupaBirdGetJobTool,
)


class SupaBirdToolkit(BaseToolkit):
    """All SupaBird tools sharing one API client.

    Example:
        .. code-block:: python

            from langchain_supabird import SupaBirdToolkit

            toolkit = SupaBirdToolkit()  # reads SUPABIRD_API_KEY
            tools = toolkit.get_tools()

    Args:
        api_key: SupaBird API key. Defaults to the ``SUPABIRD_API_KEY`` env var.
        read_only: Only return tools that read data (no posting, unscheduling,
            idea generation or slot changes).
        allow_post_now: Let ``supabird_create_post`` publish immediately
            (``when='now'``). Off by default, so the agent can only schedule.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_wrapper: SupaBirdAPIWrapper = Field(default_factory=SupaBirdAPIWrapper, exclude=True)
    read_only: bool = False
    allow_post_now: bool = False

    @model_validator(mode="before")
    @classmethod
    def _wrapper_from_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "api_wrapper" not in data:
            client_args = {k: data[k] for k in ("api_key", "base_url") if k in data}
            if client_args:
                data = {k: v for k, v in data.items() if k not in client_args}
                data["api_wrapper"] = SupaBirdAPIWrapper(**client_args)
        return data

    def get_tools(self) -> List[BaseTool]:
        """Return the SupaBird tools."""
        tools: List[BaseTool] = [cls(api_wrapper=self.api_wrapper) for cls in _READ_TOOLS]
        if not self.read_only:
            tools += [
                SupaBirdCreatePostTool(
                    api_wrapper=self.api_wrapper, allow_post_now=self.allow_post_now
                ),
                SupaBirdUnschedulePostTool(api_wrapper=self.api_wrapper),
                SupaBirdGeneratePostIdeasTool(api_wrapper=self.api_wrapper),
                SupaBirdAddPostingSlotTool(api_wrapper=self.api_wrapper),
            ]
        return tools
