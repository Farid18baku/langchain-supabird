"""LangChain tools for SupaBird (social media growth agent)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Type, Union

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, model_validator

from langchain_supabird._client import SupaBirdAPIWrapper, SupaBirdJobTimeoutError

Network = Literal["x", "linkedin", "threads", "bluesky", "instagram", "tiktok", "all"]
Weekday = Literal[
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "tomorrow"
]

_SOCIAL_SET_DESC = (
    "Optional social set (brand) to use: its name, id or one of its handles. "
    "Leave empty if the account has only one set. If the account has several sets and "
    "the user did not say which, ask the user (see supabird_list_social_sets)."
)
_SOCIAL_SET_READ_DESC = (
    "Optional social set (name, id or handle) to filter by. Leave empty for every set."
)
_CURSOR_DESC = "Pagination cursor: the next_cursor value from a previous page. Leave empty for the first page."


class _Request(NamedTuple):
    method: str
    path: str
    params: Optional[Dict[str, Any]] = None
    body: Optional[Dict[str, Any]] = None


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    return value


class SupaBirdBaseTool(BaseTool):
    """Base class for SupaBird tools.

    Pass ``api_key`` (or set ``SUPABIRD_API_KEY``) or a ready ``api_wrapper``.
    API errors (401, 402, 429, 4xx) are returned to the agent as the tool result
    because ``handle_tool_error`` is on; set it to ``False`` to raise instead.
    The raw API response is available as the ``ToolMessage.artifact``.
    """

    api_wrapper: SupaBirdAPIWrapper = Field(default_factory=SupaBirdAPIWrapper, exclude=True)
    handle_tool_error: Union[bool, str, Any] = True
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    waits_for_jobs: bool = False
    """Whether a 202 ``{job_id}`` answer is polled until the job finishes."""
    max_wait_seconds: float = 60.0
    """How long to poll a background job before returning its ``job_id``."""

    @model_validator(mode="before")
    @classmethod
    def _wrapper_from_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "api_wrapper" not in data:
            client_args = {k: data[k] for k in ("api_key", "base_url") if k in data}
            if client_args:
                data = {k: v for k, v in data.items() if k not in client_args}
                data["api_wrapper"] = SupaBirdAPIWrapper(**client_args)
        return data

    # Subclasses implement these two.
    def _prepare(self, **kwargs: Any) -> _Request:
        raise NotImplementedError

    def _finish(self, data: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        return data

    def _from_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        result = job.get("result")
        return result if isinstance(result, dict) else job

    def _still_running(self, job_id: str) -> Dict[str, Any]:
        return {
            "job_id": job_id,
            "status": "running",
            "message": (
                f"SupaBird is still working on this after {self.max_wait_seconds:g} seconds. "
                "Check the result later with supabird_get_job (jobs are kept for 1 hour). "
                "Do not send the same request again."
            ),
        }

    @staticmethod
    def _is_job(data: Dict[str, Any]) -> bool:
        return bool(data.get("job_id")) and data.get("status", "running") == "running"

    @staticmethod
    def _output(data: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        return json.dumps(data, ensure_ascii=False, default=str), data

    def _run(
        self, run_manager: Optional[CallbackManagerForToolRun] = None, **kwargs: Any
    ) -> tuple[str, Dict[str, Any]]:
        req = self._prepare(**kwargs)
        data = self.api_wrapper.request(req.method, req.path, params=req.params, json=req.body)
        if self.waits_for_jobs and self._is_job(data):
            try:
                job = self.api_wrapper.wait_for_job(data["job_id"], self.max_wait_seconds)
            except SupaBirdJobTimeoutError as exc:
                return self._output(self._still_running(exc.job_id))
            data = self._from_job(job)
        return self._output(self._finish(data, **kwargs))

    async def _arun(
        self, run_manager: Optional[AsyncCallbackManagerForToolRun] = None, **kwargs: Any
    ) -> tuple[str, Dict[str, Any]]:
        req = self._prepare(**kwargs)
        data = await self.api_wrapper.arequest(
            req.method, req.path, params=req.params, json=req.body
        )
        if self.waits_for_jobs and self._is_job(data):
            try:
                job = await self.api_wrapper.await_job(data["job_id"], self.max_wait_seconds)
            except SupaBirdJobTimeoutError as exc:
                return self._output(self._still_running(exc.job_id))
            data = self._from_job(job)
        return self._output(self._finish(data, **kwargs))


# --------------------------------------------------------------------------- account


class _NoInput(BaseModel):
    """This tool takes no arguments."""


class SupaBirdGetAccountTool(SupaBirdBaseTool):
    """Get the SupaBird account behind the API key (``GET /v1/me``)."""

    name: str = "supabird_get_account"
    description: str = (
        "Get the SupaBird account this API key belongs to: name, X username, plan, connected "
        "handles and number of social sets. Use it to check the connection works."
    )
    args_schema: Type[BaseModel] = _NoInput

    def _prepare(self, **kwargs: Any) -> _Request:
        return _Request("GET", "/me")


class SupaBirdListSocialSetsTool(SupaBirdBaseTool):
    """List social sets (``GET /v1/social-sets``)."""

    name: str = "supabird_list_social_sets"
    description: str = (
        "List the account's social sets. A social set is one brand with its own X account and "
        "other connected socials. Returns id, name, is_default, can_post, status and socials. "
        "If there is only one set, never ask the user about sets. A paused set cannot post."
    )
    args_schema: Type[BaseModel] = _NoInput

    def _prepare(self, **kwargs: Any) -> _Request:
        return _Request("GET", "/social-sets")


class _SocialSetFilterInput(BaseModel):
    social_set: Optional[str] = Field(default=None, description=_SOCIAL_SET_READ_DESC)


class SupaBirdListConnectedSocialsTool(SupaBirdBaseTool):
    """List connected social accounts (``GET /v1/socials``)."""

    name: str = "supabird_list_connected_socials"
    description: str = (
        "List the social accounts connected to SupaBird (X, LinkedIn, Threads, Bluesky, "
        "Instagram, TikTok), grouped by social set, with whether each can post and needs "
        "reconnecting. Use it before posting to other networks than X."
    )
    args_schema: Type[BaseModel] = _SocialSetFilterInput

    def _prepare(self, **kwargs: Any) -> _Request:
        return _Request("GET", "/socials", params={"social_set": kwargs.get("social_set")})


# --------------------------------------------------------------------------- posts


class PlatformTexts(BaseModel):
    """Different text per network, when it should differ from the main text."""

    x: Optional[str] = Field(default=None, description="Text for X.")
    linkedin: Optional[str] = Field(default=None, description="Text for LinkedIn (max 3000 characters).")
    threads: Optional[str] = Field(default=None, description="Text for Threads (max 500 characters).")
    bluesky: Optional[str] = Field(default=None, description="Text for Bluesky.")
    instagram: Optional[str] = Field(default=None, description="Caption for Instagram (max 2200 characters).")
    tiktok: Optional[str] = Field(default=None, description="Caption for TikTok (max 2200 characters).")


class CreatePostInput(BaseModel):
    text: Optional[str] = Field(
        default=None, description="The post text. Send either text or thread, not both."
    )
    thread: Optional[List[str]] = Field(
        default=None,
        min_length=2,
        max_length=25,
        description="A thread of 2 to 25 posts, first item first. Use instead of text.",
    )
    when: Optional[Literal["next_slot", "scheduled_at", "now"]] = Field(
        default=None,
        description=(
            "When to publish. 'next_slot' (default): the next free posting slot in the next 8 "
            "days. 'scheduled_at': at the time in scheduled_at. 'now': publishes publicly within "
            "about a minute; only use it when the user explicitly asks to post now."
        ),
    )
    scheduled_at: Optional[str] = Field(
        default=None,
        description=(
            "Publish time for when='scheduled_at': ISO 8601 with a time zone offset, in the "
            "future, e.g. 2026-12-05T15:00:00Z."
        ),
    )
    networks: Optional[List[Network]] = Field(
        default=None,
        description=(
            "Where to post: x, linkedin, threads, bluesky, instagram, tiktok or all (every "
            "connected network). Leave empty for X only (or, with a social set, its socials "
            "that are on for new posts). Instagram and TikTok need media."
        ),
    )
    social_set: Optional[Union[str, List[str]]] = Field(
        default=None,
        description=_SOCIAL_SET_DESC + " Pass a list (max 10) to post one copy per set.",
    )
    media_urls: Optional[List[str]] = Field(
        default=None, max_length=4, description="Up to 4 public image URLs to attach."
    )
    platform_texts: Optional[PlatformTexts] = Field(
        default=None, description="Optional different text per network."
    )


def _check_future_iso(value: str) -> str:
    raw = value.strip()
    try:
        moment = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw)
    except ValueError as exc:
        raise ToolException(
            f"scheduled_at '{value}' is not an ISO 8601 date-time, e.g. 2026-12-05T15:00:00Z."
        ) from exc
    if moment.tzinfo is None:
        raise ToolException(
            "scheduled_at needs a time zone offset, e.g. 2026-12-05T15:00:00Z or "
            "2026-12-05T16:00:00+01:00."
        )
    if moment <= datetime.now(timezone.utc):
        raise ToolException("scheduled_at must be in the future.")
    return raw


class SupaBirdCreatePostTool(SupaBirdBaseTool):
    """Schedule a post, or publish it now (``POST /v1/posts``)."""

    name: str = "supabird_create_post"
    description: str = (
        "Schedule a social media post (or thread) through SupaBird on X, LinkedIn, Threads, "
        "Bluesky, Instagram or TikTok. By default it goes into the next free posting slot. "
        "Posts are published publicly on the user's accounts, so confirm the text with the "
        "user first. when='now' publishes within about a minute: only use it when the user "
        "explicitly asks to post now. TikTok needs extra TikTok settings this tool does not "
        "send yet, and Instagram/TikTok need media. Retrying can create a duplicate post. "
        "Returns the post id, status, scheduled_at and social set."
    )
    args_schema: Type[BaseModel] = CreatePostInput
    waits_for_jobs: bool = True
    max_wait_seconds: float = 60.0
    allow_post_now: bool = False
    """Allow ``when='now'`` (immediate public posting). Off by default."""

    def _prepare(self, **kwargs: Any) -> _Request:
        text = kwargs.get("text")
        thread = kwargs.get("thread")
        if bool(text) == bool(thread):
            raise ToolException("Send either text or thread (2 to 25 posts), not both and not neither.")
        when = kwargs.get("when")
        scheduled_at = kwargs.get("scheduled_at")
        if when is None:
            when = "scheduled_at" if scheduled_at else "next_slot"
        body: Dict[str, Any] = {"text": text, "thread": thread}
        if when == "scheduled_at":
            if not scheduled_at:
                raise ToolException("when='scheduled_at' needs scheduled_at (ISO 8601 with offset).")
            body["scheduled_at"] = _check_future_iso(scheduled_at)
        elif scheduled_at:
            raise ToolException(f"scheduled_at only works with when='scheduled_at', not '{when}'.")
        elif when == "next_slot":
            body["next_slot"] = True
        elif when == "now":
            if not self.allow_post_now:
                raise ToolException(
                    "Posting immediately is turned off for this tool (allow_post_now=False). "
                    "Schedule the post with when='next_slot' or a scheduled_at time instead."
                )
            body["post_now"] = True
        body["networks"] = kwargs.get("networks") or None
        body["social_set"] = kwargs.get("social_set") or None
        body["media_urls"] = kwargs.get("media_urls") or None
        platform_texts = _dump(kwargs.get("platform_texts"))
        if isinstance(platform_texts, dict):
            platform_texts = {k: v for k, v in platform_texts.items() if v}
        body["platform_texts"] = platform_texts or None
        return _Request("POST", "/posts", body=body)


class _PostIdInput(BaseModel):
    post_id: str = Field(description="The SupaBird post id, e.g. from supabird_list_scheduled_posts.")


class SupaBirdUnschedulePostTool(SupaBirdBaseTool):
    """Cancel a scheduled post (``DELETE /v1/posts/{id}``)."""

    name: str = "supabird_unschedule_post"
    description: str = (
        "Cancel a scheduled post on X and every other network. A post that has not gone out "
        "moves to Drafts and will not publish; a scheduled repost is cancelled. Only use it "
        "when the user asks to cancel or unschedule that post."
    )
    args_schema: Type[BaseModel] = _PostIdInput

    def _prepare(self, **kwargs: Any) -> _Request:
        return _Request("DELETE", f"/posts/{kwargs['post_id']}")


class SupaBirdGetPostTool(SupaBirdBaseTool):
    """Get one post with its public URLs (``GET /v1/posts/{id}``)."""

    name: str = "supabird_get_post"
    description: str = (
        "Get one SupaBird post by id: text, status, scheduled_at, posted_at and its public URL "
        "on every network (published_urls; waiting_for_url lists networks not out yet)."
    )
    args_schema: Type[BaseModel] = _PostIdInput

    def _prepare(self, **kwargs: Any) -> _Request:
        return _Request("GET", f"/posts/{kwargs['post_id']}")


class _ListScheduledInput(BaseModel):
    social_set: Optional[str] = Field(default=None, description=_SOCIAL_SET_READ_DESC)
    limit: int = Field(default=20, ge=1, le=100, description="Items per page, 1 to 100.")
    cursor: Optional[str] = Field(default=None, description=_CURSOR_DESC)


class _ListPublishedInput(BaseModel):
    social_set: Optional[str] = Field(default=None, description=_SOCIAL_SET_READ_DESC)
    limit: int = Field(default=20, ge=1, le=25, description="Items per page, 1 to 25.")
    cursor: Optional[str] = Field(default=None, description=_CURSOR_DESC)


class _ListLibraryInput(BaseModel):
    social_set: Optional[str] = Field(default=None, description=_SOCIAL_SET_READ_DESC)
    limit: int = Field(default=20, ge=1, le=50, description="Items per page, 1 to 50.")
    cursor: Optional[str] = Field(default=None, description=_CURSOR_DESC)


class _ListSavedInput(_ListLibraryInput):
    source: Literal["ideas_lab", "all", "video_to_posts", "rewrite", "content_machine"] = Field(
        default="ideas_lab",
        description=(
            "Which saved items: ideas_lab (saved ideas, default), all, video_to_posts, "
            "rewrite, or content_machine (other people's posts saved for inspiration)."
        ),
    )


class _ListTool(SupaBirdBaseTool):
    path: str = ""

    def _prepare(self, **kwargs: Any) -> _Request:
        params = {k: kwargs.get(k) for k in ("social_set", "limit", "cursor", "source")}
        return _Request("GET", self.path, params=params)


class SupaBirdListScheduledPostsTool(_ListTool):
    """List scheduled posts (``GET /v1/posts/scheduled``)."""

    name: str = "supabird_list_scheduled_posts"
    description: str = (
        "List posts scheduled in SupaBird, newest first: id, text, status, scheduled_at, "
        "networks, social set. Returns data, has_more and next_cursor for the next page."
    )
    args_schema: Type[BaseModel] = _ListScheduledInput
    path: str = "/posts/scheduled"


class SupaBirdListPublishedPostsTool(_ListTool):
    """List published posts with their URLs (``GET /v1/posts/published``)."""

    name: str = "supabird_list_published_posts"
    description: str = (
        "List posts SupaBird has published, newest first, with posted_at and published_urls "
        "per network. Returns data, has_more and next_cursor for the next page."
    )
    args_schema: Type[BaseModel] = _ListPublishedInput
    path: str = "/posts/published"


class SupaBirdListDraftsTool(_ListTool):
    """List drafts (``GET /v1/drafts``)."""

    name: str = "supabird_list_drafts"
    description: str = (
        "List the user's SupaBird drafts, newest first (unscheduled posts land here too). "
        "Returns data, has_more and next_cursor for the next page."
    )
    args_schema: Type[BaseModel] = _ListLibraryInput
    path: str = "/drafts"


class SupaBirdListSavedIdeasTool(_ListTool):
    """List saved ideas and posts (``GET /v1/saved-posts``)."""

    name: str = "supabird_list_saved_ideas"
    description: str = (
        "List post ideas the user saved in SupaBird, newest first (default source ideas_lab; "
        "use source='all' for every saved post). Each item has id, content, source, "
        "schedulable and created_at. Returns data, "
        "has_more and next_cursor for the next page."
    )
    args_schema: Type[BaseModel] = _ListSavedInput
    path: str = "/saved-posts"


# --------------------------------------------------------------------------- ideas & jobs


class GeneratePostIdeasInput(BaseModel):
    writing_style: Literal["myStyle", "creators"] = Field(
        description=(
            "myStyle = write in the user's own voice; creators = write in the style of the X "
            "creators listed in creators."
        )
    )
    creators: Optional[List[str]] = Field(
        default=None,
        max_length=10,
        description="X usernames without @ (max 10). Needed when writing_style is creators.",
    )
    idea_source: Optional[Literal["user", "creator"]] = Field(
        default=None,
        description=(
            "Where ideas come from: user (the user's own posts) or creator (the listed "
            "creators). Default: creator when creators are given, otherwise user."
        ),
    )
    inspiration_posts: Optional[List[str]] = Field(
        default=None,
        max_length=50,
        description="Optional posts (text) to use as inspiration instead of an idea source.",
    )
    number_of_posts: Optional[int] = Field(
        default=None, ge=5, le=20, description="How many ideas, 5 to 20 (API default 10)."
    )
    instructions: Optional[str] = Field(
        default=None, description="Optional guidance: topics, tone, length."
    )
    social_set: Optional[str] = Field(default=None, description=_SOCIAL_SET_DESC)


class SupaBirdGeneratePostIdeasTool(SupaBirdBaseTool):
    """Generate post ideas (``POST /v1/ideas``, a background job)."""

    name: str = "supabird_generate_post_ideas"
    description: str = (
        "Generate ready-to-post ideas with SupaBird in the user's own style or in the style of "
        "chosen X creators. Spends SupaBird credits and takes about a minute; call it once "
        "per request. Returns posts (id, content). Nothing is posted or scheduled; to post an "
        "idea, confirm it with the user and pass its content to supabird_create_post."
    )
    args_schema: Type[BaseModel] = GeneratePostIdeasInput
    waits_for_jobs: bool = True
    max_wait_seconds: float = 120.0

    def _prepare(self, **kwargs: Any) -> _Request:
        writing_style = kwargs["writing_style"]
        creators = kwargs.get("creators") or None
        if writing_style == "creators" and not creators:
            raise ToolException("writing_style 'creators' needs at least one X username in creators.")
        inspiration = kwargs.get("inspiration_posts") or None
        idea_source = kwargs.get("idea_source")
        if idea_source is None and not inspiration:
            idea_source = "creator" if creators else "user"
        body = {
            "writing_style": writing_style,
            "idea_source": idea_source,
            "creators": creators,
            "inspiration_posts": inspiration,
            "number_of_posts": kwargs.get("number_of_posts"),
            "instructions": kwargs.get("instructions"),
            "social_set": kwargs.get("social_set"),
        }
        return _Request("POST", "/ideas", body=body)

    def _from_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        posts = job.get("posts")
        result = job.get("result")
        if not posts and isinstance(result, dict):
            posts = result.get("posts")
        return {"job_id": job.get("id"), "status": job.get("status"), "posts": posts or []}


class _JobIdInput(BaseModel):
    job_id: str = Field(description="The job_id returned by a SupaBird tool that was still running.")


class SupaBirdGetJobTool(SupaBirdBaseTool):
    """Check a background job (``GET /v1/jobs/{id}``)."""

    name: str = "supabird_get_job"
    description: str = (
        "Check a SupaBird background job by job_id (from idea generation or a long post "
        "request): status running, completed or failed, posts so far and the result."
    )
    args_schema: Type[BaseModel] = _JobIdInput

    def _prepare(self, **kwargs: Any) -> _Request:
        return _Request("GET", f"/jobs/{kwargs['job_id']}")


# --------------------------------------------------------------------------- posting slots


class AddPostingSlotInput(BaseModel):
    weekday: Weekday = Field(
        description="Day of the weekly slot: monday to sunday, or today / tomorrow."
    )
    local_time: str = Field(
        pattern=r"^([01]\d|2[0-3]):[0-5]\d$",
        description="Time in the account's time zone, HH:MM 24-hour, e.g. 09:30.",
    )
    tag_name: Optional[str] = Field(default=None, description="Optional tag name for the slot.")
    social_set: Optional[str] = Field(default=None, description=_SOCIAL_SET_DESC)


class SupaBirdAddPostingSlotTool(SupaBirdBaseTool):
    """Add a weekly posting slot (``POST /v1/posting-slots``)."""

    name: str = "supabird_add_posting_slot"
    description: str = (
        "Add a weekly recurring posting slot to the user's SupaBird calendar (the times "
        "'next free slot' posts go out). Returns created_slot, the calendar time zone and the "
        "whole weekly calendar."
    )
    args_schema: Type[BaseModel] = AddPostingSlotInput

    def _prepare(self, **kwargs: Any) -> _Request:
        body = {k: kwargs.get(k) for k in ("weekday", "local_time", "tag_name", "social_set")}
        return _Request("POST", "/posting-slots", body=body)

    def _finish(self, data: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        weekday = kwargs["weekday"]
        local_time = kwargs["local_time"]
        weekly = data.get("weekly") or []
        slot_id = f"{weekday}-{local_time.replace(':', '')}"
        exact = [s for s in weekly if isinstance(s, dict) and s.get("id") == slot_id]
        same_time = [s for s in weekly if isinstance(s, dict) and s.get("local_time") == local_time]
        created: Any = exact[0] if exact else (same_time[0] if len(same_time) == 1 else same_time or None)
        return {"created_slot": created, **data}
