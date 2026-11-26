"""Live tests against the real SupaBird API.

Needs ``SUPABIRD_API_KEY`` for a test account on a Pro or trial plan. Run with:

    SUPABIRD_API_KEY=sb_live_... pytest tests/integration_tests -m live -s

What it does to the account:
- schedules ONE post 12 days out with the text "Integration test post, do not publish."
  and unschedules it in the same run (unscheduled posts move to Drafts; the API has
  no draft delete, so one draft stays behind),
- adds the weekly posting slot sunday 03:41 and deletes it again,
- never posts now,
- calls POST /v1/ideas (spends credits) only when SUPABIRD_LIVE_IDEAS=1.

Calls are paced (about 20 per minute) because the API allows 60 requests and
20 writes per minute per key.
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Type

import pytest
from langchain_core.tools import BaseTool

pytest.importorskip("langchain_tests", reason="langchain-tests needs Python 3.11+")

from langchain_tests.integration_tests import ToolsIntegrationTests  # noqa: E402

from langchain_supabird import (
    SupaBirdAddPostingSlotTool,
    SupaBirdAPIError,
    SupaBirdAPIWrapper,
    SupaBirdAuthError,
    SupaBirdCreatePostTool,
    SupaBirdGeneratePostIdeasTool,
    SupaBirdGetAccountTool,
    SupaBirdGetPostTool,
    SupaBirdListConnectedSocialsTool,
    SupaBirdListDraftsTool,
    SupaBirdListPublishedPostsTool,
    SupaBirdListSavedIdeasTool,
    SupaBirdListScheduledPostsTool,
    SupaBirdListSocialSetsTool,
    SupaBirdUnschedulePostTool,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("SUPABIRD_API_KEY"), reason="SUPABIRD_API_KEY not set"),
]

TEST_TEXT = "Integration test post, do not publish."
PACE_SECONDS = float(os.environ.get("SUPABIRD_LIVE_PACE", "3"))
SLOT_WEEKDAY, SLOT_TIME = "sunday", "03:41"
SLOT_ID = "sunday-0341"


def _wrapper() -> SupaBirdAPIWrapper:
    return SupaBirdAPIWrapper(job_poll_interval=6.0)


def _call(tool: BaseTool, args: Dict[str, Any]) -> Dict[str, Any]:
    """Invoke a tool (errors raise) after a pause, and return the parsed JSON."""
    time.sleep(PACE_SECONDS)
    tool.handle_tool_error = False
    return json.loads(tool.invoke(args))


def _log(step: str, detail: Any = "") -> None:
    print(f"PASS {step} {detail}")


@pytest.fixture(autouse=True)
def _pace() -> Any:
    yield
    time.sleep(PACE_SECONDS)


# ------------------------------------------------- LangChain standard integration tests
# Only read-only tools: each standard test invokes the tool with the example args, and
# running it on create_post would create four real posts.


class _LiveBase(ToolsIntegrationTests):
    tool_class: Type[BaseTool]
    example: Dict[str, Any] = {}

    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return self.tool_class

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_wrapper": _wrapper(), "handle_tool_error": False}

    @property
    def tool_invoke_params_example(self) -> dict:
        return self.example


class TestLiveGetAccountStandard(_LiveBase):
    tool_class = SupaBirdGetAccountTool


class TestLiveListSocialSetsStandard(_LiveBase):
    tool_class = SupaBirdListSocialSetsTool


class TestLiveListScheduledStandard(_LiveBase):
    tool_class = SupaBirdListScheduledPostsTool
    example = {"limit": 5}


# ------------------------------------------------- end-to-end flow


def test_invalid_key_gives_clear_error() -> None:
    tool = SupaBirdGetAccountTool(api_key="sb_invalid_for_test", handle_tool_error=False)
    with pytest.raises(SupaBirdAuthError) as info:
        tool.invoke({})
    assert info.value.status_code == 401
    assert "sb_invalid_for_test" not in str(info.value)
    _log("invalid key -> SupaBirdAuthError 401:", info.value.message)


def test_read_tools() -> None:
    w = _wrapper()
    me = _call(SupaBirdGetAccountTool(api_wrapper=w), {})
    assert me.get("plan")
    _log("get_account:", f"{me.get('name')} (@{me.get('x_username')}), plan {me.get('plan')}, "
         f"sets {me.get('social_sets_count')}, auth {me.get('auth')}")

    sets = _call(SupaBirdListSocialSetsTool(api_wrapper=w), {})
    assert isinstance(sets.get("data"), list) and sets["data"]
    _log("list_social_sets:", [(s.get("name"), s.get("can_post")) for s in sets["data"]])

    socials = _call(SupaBirdListConnectedSocialsTool(api_wrapper=w), {})
    assert "social_sets" in socials
    _log("list_connected_socials:", f"x connected={socials.get('x', {}).get('connected')}")

    published = _call(SupaBirdListPublishedPostsTool(api_wrapper=w), {"limit": 25})
    assert "data" in published and "has_more" in published
    _log("list_published_posts (limit 25):", f"{len(published['data'])} items")

    saved = _call(SupaBirdListSavedIdeasTool(api_wrapper=w), {"limit": 5})
    assert "data" in saved
    _log("list_saved_ideas (ideas_lab):", f"{len(saved['data'])} items")


def test_schedule_get_unschedule_post() -> None:
    w = _wrapper()
    before = _call(SupaBirdListScheduledPostsTool(api_wrapper=w), {"limit": 100})
    _log("scheduled before:", f"{len(before['data'])} items")

    when = (datetime.now(timezone.utc) + timedelta(days=12)).replace(
        hour=15, minute=0, second=0, microsecond=0
    )
    created = _call(
        SupaBirdCreatePostTool(api_wrapper=w),
        {
            "text": TEST_TEXT,
            "when": "scheduled_at",
            "scheduled_at": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "networks": ["x"],
        },
    )
    post_id = created["id"]
    try:
        assert created["status"] == "scheduled"
        _log("create_post (scheduled_at +12 days, X):", f"id {post_id}, at {created['scheduled_at']}")

        got = _call(SupaBirdGetPostTool(api_wrapper=w), {"post_id": post_id})
        assert got["id"] == post_id and got["text"] == TEST_TEXT
        _log("get_post:", f"status {got['status']}, waiting_for_url {got.get('waiting_for_url')}")

        listed = _call(SupaBirdListScheduledPostsTool(api_wrapper=w), {"limit": 100})
        assert post_id in [p["id"] for p in listed["data"]]
        _log("list_scheduled_posts contains the new post")
    finally:
        removed = _call(SupaBirdUnschedulePostTool(api_wrapper=w), {"post_id": post_id})
        _log("unschedule_post:", removed.get("message"))
    assert removed["status"] == "unscheduled"

    drafts = _call(SupaBirdListDraftsTool(api_wrapper=w), {"limit": 10})
    assert post_id in [d["id"] for d in drafts["data"]]
    _log("list_drafts contains the unscheduled post (API has no draft delete)")

    after = _call(SupaBirdListScheduledPostsTool(api_wrapper=w), {"limit": 100})
    after_ids = [p["id"] for p in after["data"]]
    assert post_id not in after_ids
    _log("scheduled after:", f"{len(after_ids)} items, test post gone")


def test_add_posting_slot_and_remove_it() -> None:
    w = _wrapper()
    time.sleep(PACE_SECONDS)
    calendar = w.request("GET", "/posting-slots", params={"days": 1})
    if any(s.get("id") == SLOT_ID for s in calendar.get("weekly", [])):
        pytest.skip(f"{SLOT_ID} already exists on the account; not touching it")
    try:
        out = _call(
            SupaBirdAddPostingSlotTool(api_wrapper=w),
            {"weekday": SLOT_WEEKDAY, "local_time": SLOT_TIME, "tag_name": "langchain-test"},
        )
        assert out["created_slot"]["id"] == SLOT_ID
        _log("add_posting_slot:", f"{out['created_slot']} tz {out.get('timezone')}")
    finally:
        time.sleep(PACE_SECONDS)
        try:
            deleted = w.request("DELETE", f"/posting-slots/{SLOT_ID}")
            _log("cleanup DELETE /v1/posting-slots:", deleted)
        except SupaBirdAPIError as exc:  # e.g. 404 if the slot was never created
            print(f"cleanup DELETE /v1/posting-slots/{SLOT_ID} failed: {exc}")


@pytest.mark.skipif(
    os.environ.get("SUPABIRD_LIVE_IDEAS") != "1",
    reason="POST /v1/ideas spends credits; set SUPABIRD_LIVE_IDEAS=1 to run it once",
)
def test_generate_post_ideas_once() -> None:
    tool = SupaBirdGeneratePostIdeasTool(api_wrapper=_wrapper(), max_wait_seconds=150)
    started = time.monotonic()
    out = _call(
        tool, {"writing_style": "creators", "creators": ["levelsio"], "number_of_posts": 5}
    )
    took = time.monotonic() - started - PACE_SECONDS
    assert out["status"] == "completed", out
    assert len(out["posts"]) >= 1
    _log("generate_post_ideas (one call, job polling):", f"{len(out['posts'])} ideas in {took:.0f}s")
