"""Unit tests for the SupaBird tools and toolkit (mocked HTTP with respx)."""

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import httpx
import pytest
import respx
from langchain_core.messages import ToolMessage

from langchain_supabird import (
    SupaBirdAddPostingSlotTool,
    SupaBirdAPIWrapper,
    SupaBirdCreatePostTool,
    SupaBirdGeneratePostIdeasTool,
    SupaBirdGetAccountTool,
    SupaBirdGetJobTool,
    SupaBirdGetPostTool,
    SupaBirdListPublishedPostsTool,
    SupaBirdListSavedIdeasTool,
    SupaBirdListScheduledPostsTool,
    SupaBirdToolkit,
    SupaBirdUnschedulePostTool,
)

BASE = "https://api.supabird.io/v1"
KEY = "sb_unit_test_key_456"
CREATED = {
    "id": "p1",
    "social_set": {"id": "s1", "name": "brand"},
    "status": "scheduled",
    "scheduled_at": "2030-01-01T10:00:00.000Z",
    "post_to_x": True,
    "published_urls": [],
}


@pytest.fixture
def wrapper() -> SupaBirdAPIWrapper:
    return SupaBirdAPIWrapper(api_key=KEY, job_poll_interval=0.0)


def _body(route: respx.Route) -> Dict[str, Any]:
    return json.loads(route.calls.last.request.content)


def _future(days: int = 12) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- create post


@respx.mock
def test_create_post_defaults_to_next_slot(wrapper: SupaBirdAPIWrapper) -> None:
    route = respx.post(f"{BASE}/posts").mock(return_value=httpx.Response(201, json=CREATED))
    out = SupaBirdCreatePostTool(api_wrapper=wrapper).invoke({"text": "Hello"})
    assert _body(route) == {"text": "Hello", "next_slot": True}
    assert json.loads(out)["id"] == "p1"


@respx.mock
def test_create_post_scheduled_at_inferred(wrapper: SupaBirdAPIWrapper) -> None:
    route = respx.post(f"{BASE}/posts").mock(return_value=httpx.Response(201, json=CREATED))
    when = _future()
    SupaBirdCreatePostTool(api_wrapper=wrapper).invoke(
        {
            "text": "Hi",
            "scheduled_at": when,
            "networks": ["x", "linkedin"],
            "social_set": "brand",
            "media_urls": ["https://example.com/a.png"],
            "platform_texts": {"linkedin": "Longer LinkedIn text", "threads": None},
        }
    )
    assert _body(route) == {
        "text": "Hi",
        "scheduled_at": when,
        "networks": ["x", "linkedin"],
        "social_set": "brand",
        "media_urls": ["https://example.com/a.png"],
        "platform_texts": {"linkedin": "Longer LinkedIn text"},
    }


@respx.mock
def test_create_thread(wrapper: SupaBirdAPIWrapper) -> None:
    route = respx.post(f"{BASE}/posts").mock(return_value=httpx.Response(201, json=CREATED))
    SupaBirdCreatePostTool(api_wrapper=wrapper).invoke(
        {"thread": ["one", "two"], "when": "next_slot"}
    )
    assert _body(route) == {"thread": ["one", "two"], "next_slot": True}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"text": "a", "thread": ["b", "c"]}, "either text or thread"),
        ({"when": "next_slot"}, "either text or thread"),
        ({"text": "a", "when": "scheduled_at"}, "needs scheduled_at"),
        ({"text": "a", "when": "now", "scheduled_at": "2030-01-01T10:00:00Z"}, "only works with"),
        ({"text": "a", "scheduled_at": "2020-01-01T10:00:00Z"}, "must be in the future"),
        ({"text": "a", "scheduled_at": "2030-01-01T10:00:00"}, "time zone offset"),
        ({"text": "a", "scheduled_at": "next tuesday"}, "not an ISO 8601"),
        ({"text": "a", "when": "now"}, "allow_post_now=False"),
    ],
)
@respx.mock
def test_create_post_validation_is_returned_to_agent(
    wrapper: SupaBirdAPIWrapper, args: Dict[str, Any], message: str
) -> None:
    route = respx.post(f"{BASE}/posts").mock(return_value=httpx.Response(201, json=CREATED))
    out = SupaBirdCreatePostTool(api_wrapper=wrapper).invoke(args)
    assert message in out
    assert route.call_count == 0  # nothing was sent


@respx.mock
def test_post_now_only_when_allowed(wrapper: SupaBirdAPIWrapper) -> None:
    route = respx.post(f"{BASE}/posts").mock(return_value=httpx.Response(201, json=CREATED))
    SupaBirdCreatePostTool(api_wrapper=wrapper, allow_post_now=True).invoke(
        {"text": "now", "when": "now"}
    )
    assert _body(route) == {"text": "now", "post_now": True}


@respx.mock
def test_create_post_202_polls_job(wrapper: SupaBirdAPIWrapper) -> None:
    respx.post(f"{BASE}/posts").mock(
        return_value=httpx.Response(202, json={"job_id": "j1", "status": "running"})
    )
    jobs = respx.get(f"{BASE}/jobs/j1").mock(
        side_effect=[
            httpx.Response(200, json={"id": "j1", "status": "running"}),
            httpx.Response(
                200, json={"id": "j1", "status": "completed", "http_status": 201, "result": CREATED}
            ),
        ]
    )
    out = SupaBirdCreatePostTool(api_wrapper=wrapper).invoke({"text": "slow"})
    assert json.loads(out) == CREATED
    assert jobs.call_count == 2


@respx.mock
def test_create_post_job_still_running_returns_job_id() -> None:
    wrapper = SupaBirdAPIWrapper(api_key=KEY, job_poll_interval=5.0)
    respx.post(f"{BASE}/posts").mock(
        return_value=httpx.Response(202, json={"job_id": "j9", "status": "running"})
    )
    respx.get(f"{BASE}/jobs/j9").mock(
        return_value=httpx.Response(200, json={"id": "j9", "status": "running"})
    )
    out = json.loads(
        SupaBirdCreatePostTool(api_wrapper=wrapper, max_wait_seconds=1).invoke({"text": "slow"})
    )
    assert out["job_id"] == "j9" and out["status"] == "running"
    assert "Do not send the same request again" in out["message"]


@respx.mock
def test_api_errors_are_returned_to_agent(wrapper: SupaBirdAPIWrapper) -> None:
    respx.post(f"{BASE}/posts").mock(
        return_value=httpx.Response(402, json={"error": "plan_required", "message": "No plan."})
    )
    out = SupaBirdCreatePostTool(api_wrapper=wrapper).invoke({"text": "x"})
    assert "SupaBird Pro or trial plan needed" in out
    assert KEY not in out


@respx.mock
def test_handle_tool_error_false_raises(wrapper: SupaBirdAPIWrapper) -> None:
    from langchain_supabird import SupaBirdAuthError

    respx.get(f"{BASE}/me").mock(return_value=httpx.Response(401, json={"error": "invalid_api_key"}))
    tool = SupaBirdGetAccountTool(api_wrapper=wrapper, handle_tool_error=False)
    with pytest.raises(SupaBirdAuthError):
        tool.invoke({})


# ---------------------------------------------------------------- other tools


@respx.mock
def test_unschedule_and_get_post(wrapper: SupaBirdAPIWrapper) -> None:
    delete = respx.delete(f"{BASE}/posts/p1").mock(
        return_value=httpx.Response(200, json={"id": "p1", "status": "unscheduled"})
    )
    get = respx.get(f"{BASE}/posts/p1").mock(
        return_value=httpx.Response(200, json={"id": "p1", "waiting_for_url": ["x"]})
    )
    assert json.loads(SupaBirdUnschedulePostTool(api_wrapper=wrapper).invoke({"post_id": "p1"}))[
        "status"
    ] == "unscheduled"
    assert json.loads(SupaBirdGetPostTool(api_wrapper=wrapper).invoke({"post_id": "p1"}))["id"] == "p1"
    assert delete.call_count == 1 and get.call_count == 1


@respx.mock
def test_list_tools_send_params(wrapper: SupaBirdAPIWrapper) -> None:
    page = {"data": [], "has_more": False, "next_cursor": None}
    sched = respx.get(f"{BASE}/posts/scheduled").mock(return_value=httpx.Response(200, json=page))
    saved = respx.get(f"{BASE}/saved-posts").mock(return_value=httpx.Response(200, json=page))
    SupaBirdListScheduledPostsTool(api_wrapper=wrapper).invoke(
        {"limit": 50, "cursor": "c1", "social_set": "brand"}
    )
    assert dict(sched.calls.last.request.url.params) == {
        "limit": "50",
        "cursor": "c1",
        "social_set": "brand",
    }
    SupaBirdListSavedIdeasTool(api_wrapper=wrapper).invoke({})
    assert dict(saved.calls.last.request.url.params) == {"source": "ideas_lab", "limit": "20"}


def test_published_limit_is_capped_at_25(wrapper: SupaBirdAPIWrapper) -> None:
    out = SupaBirdListPublishedPostsTool(api_wrapper=wrapper)
    with pytest.raises(Exception):
        out.invoke({"limit": 50})


@respx.mock
def test_generate_ideas_creators(wrapper: SupaBirdAPIWrapper) -> None:
    start = respx.post(f"{BASE}/ideas").mock(
        return_value=httpx.Response(202, json={"job_id": "j3", "status": "running"})
    )
    respx.get(f"{BASE}/jobs/j3").mock(
        return_value=httpx.Response(
            200,
            json={"id": "j3", "status": "completed", "posts": [{"id": "i1", "content": "Idea"}]},
        )
    )
    out = json.loads(
        SupaBirdGeneratePostIdeasTool(api_wrapper=wrapper).invoke(
            {"writing_style": "creators", "creators": ["levelsio"], "number_of_posts": 5}
        )
    )
    assert _body(start) == {
        "writing_style": "creators",
        "idea_source": "creator",
        "creators": ["levelsio"],
        "number_of_posts": 5,
    }
    assert out == {"job_id": "j3", "status": "completed", "posts": [{"id": "i1", "content": "Idea"}]}


@respx.mock
def test_generate_ideas_my_style_and_validation(wrapper: SupaBirdAPIWrapper) -> None:
    start = respx.post(f"{BASE}/ideas").mock(
        return_value=httpx.Response(202, json={"job_id": "j4", "status": "running"})
    )
    respx.get(f"{BASE}/jobs/j4").mock(
        return_value=httpx.Response(
            200, json={"id": "j4", "status": "completed", "result": {"posts": [{"id": "i2"}]}}
        )
    )
    tool = SupaBirdGeneratePostIdeasTool(api_wrapper=wrapper)
    out = json.loads(tool.invoke({"writing_style": "myStyle", "instructions": "about SaaS"}))
    assert _body(start)["idea_source"] == "user"
    assert out["posts"] == [{"id": "i2"}]
    assert "needs at least one X username" in tool.invoke({"writing_style": "creators"})
    assert start.call_count == 1


@respx.mock
def test_get_job(wrapper: SupaBirdAPIWrapper) -> None:
    respx.get(f"{BASE}/jobs/j5").mock(
        return_value=httpx.Response(200, json={"id": "j5", "status": "running", "posts_so_far": 2})
    )
    assert json.loads(SupaBirdGetJobTool(api_wrapper=wrapper).invoke({"job_id": "j5"}))[
        "posts_so_far"
    ] == 2


@respx.mock
def test_add_posting_slot_finds_created_slot(wrapper: SupaBirdAPIWrapper) -> None:
    calendar = {
        "timezone": "Europe/Berlin",
        "weekly": [
            {"id": "monday-0900", "weekday": "monday", "local_time": "09:00"},
            {"id": "monday-0930", "weekday": "monday", "local_time": "09:30"},
        ],
        "days": [],
    }
    route = respx.post(f"{BASE}/posting-slots").mock(return_value=httpx.Response(201, json=calendar))
    out = json.loads(
        SupaBirdAddPostingSlotTool(api_wrapper=wrapper).invoke(
            {"weekday": "monday", "local_time": "09:30"}
        )
    )
    assert _body(route) == {"weekday": "monday", "local_time": "09:30"}
    assert out["created_slot"]["id"] == "monday-0930"
    assert out["timezone"] == "Europe/Berlin"


def test_add_posting_slot_rejects_bad_time(wrapper: SupaBirdAPIWrapper) -> None:
    with pytest.raises(Exception):
        SupaBirdAddPostingSlotTool(api_wrapper=wrapper).invoke(
            {"weekday": "monday", "local_time": "25:00"}
        )


# ---------------------------------------------------------------- tool calls, async, toolkit


@respx.mock
def test_tool_call_returns_message_with_artifact(wrapper: SupaBirdAPIWrapper) -> None:
    me = {"name": "Mikey", "x_username": "mike", "plan": "pro"}
    respx.get(f"{BASE}/me").mock(return_value=httpx.Response(200, json=me))
    msg = SupaBirdGetAccountTool(api_wrapper=wrapper).invoke(
        {"name": "supabird_get_account", "args": {}, "id": "1", "type": "tool_call"}
    )
    assert isinstance(msg, ToolMessage)
    assert msg.artifact == me
    assert json.loads(msg.content) == me


@respx.mock
async def test_async_create_post_with_job(wrapper: SupaBirdAPIWrapper) -> None:
    respx.post(f"{BASE}/posts").mock(
        return_value=httpx.Response(202, json={"job_id": "j6", "status": "running"})
    )
    respx.get(f"{BASE}/jobs/j6").mock(
        return_value=httpx.Response(200, json={"id": "j6", "status": "completed", "result": CREATED})
    )
    out = await SupaBirdCreatePostTool(api_wrapper=wrapper).ainvoke({"text": "async"})
    assert json.loads(out)["id"] == "p1"


def test_toolkit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABIRD_API_KEY", KEY)
    tools = SupaBirdToolkit().get_tools()
    names = [t.name for t in tools]
    assert len(names) == 13 and len(set(names)) == 13
    assert all(t.api_wrapper is tools[0].api_wrapper for t in tools)  # one shared client
    create = next(t for t in tools if t.name == "supabird_create_post")
    assert create.allow_post_now is False
    assert "publishes" in create.description and "next free posting slot" in create.description

    read_only = [t.name for t in SupaBirdToolkit(read_only=True).get_tools()]
    assert len(read_only) == 9
    assert not {"supabird_create_post", "supabird_unschedule_post",
                "supabird_generate_post_ideas", "supabird_add_posting_slot"} & set(read_only)

    allowed = SupaBirdToolkit(api_key="sb_other", allow_post_now=True).get_tools()
    assert next(t for t in allowed if t.name == "supabird_create_post").allow_post_now is True
    assert allowed[0].api_wrapper.api_key.get_secret_value() == "sb_other"


def test_tool_accepts_api_key_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUPABIRD_API_KEY", raising=False)
    tool = SupaBirdGetAccountTool(api_key="sb_direct")
    assert tool.api_wrapper.api_key.get_secret_value() == "sb_direct"
    assert "sb_direct" not in repr(tool)
