"""Unit tests for the HTTP client (mocked with respx, no network)."""

import httpx
import pytest
import respx

from langchain_supabird import (
    SupaBirdAPIError,
    SupaBirdAPIWrapper,
    SupaBirdAuthError,
    SupaBirdJobTimeoutError,
    SupaBirdPlanRequiredError,
    SupaBirdRateLimitError,
    __version__,
)

BASE = "https://api.supabird.io/v1"
KEY = "sb_unit_test_key_123"


@pytest.fixture
def client() -> SupaBirdAPIWrapper:
    return SupaBirdAPIWrapper(api_key=KEY, job_poll_interval=0.0)


def test_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABIRD_API_KEY", KEY)
    wrapper = SupaBirdAPIWrapper()
    assert wrapper.api_key.get_secret_value() == KEY
    assert KEY not in repr(wrapper)
    assert KEY not in str(wrapper.model_dump())


def test_missing_key_is_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUPABIRD_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SUPABIRD_API_KEY"):
        SupaBirdAPIWrapper()


@respx.mock
def test_sends_bearer_and_user_agent(client: SupaBirdAPIWrapper) -> None:
    route = respx.get(f"{BASE}/me").mock(return_value=httpx.Response(200, json={"name": "Mikey"}))
    assert client.request("GET", "/me") == {"name": "Mikey"}
    sent = route.calls.last.request
    assert sent.headers["Authorization"] == f"Bearer {KEY}"
    assert sent.headers["User-Agent"] == f"langchain-supabird/{__version__}"


@respx.mock
def test_none_params_are_dropped(client: SupaBirdAPIWrapper) -> None:
    route = respx.get(f"{BASE}/drafts").mock(return_value=httpx.Response(200, json={"data": []}))
    client.request("GET", "/drafts", params={"limit": 5, "social_set": None})
    assert str(route.calls.last.request.url) == f"{BASE}/drafts?limit=5"


@respx.mock
def test_401_maps_to_auth_error_without_key(client: SupaBirdAPIWrapper) -> None:
    respx.get(f"{BASE}/me").mock(
        return_value=httpx.Response(
            401, json={"error": "invalid_api_key", "message": "This API key is not valid."}
        )
    )
    with pytest.raises(SupaBirdAuthError) as info:
        client.request("GET", "/me")
    assert info.value.status_code == 401
    assert info.value.error_code == "invalid_api_key"
    assert "This API key is not valid." in str(info.value)
    assert "Profile -> API & Apps" in str(info.value)
    assert KEY not in str(info.value)


@respx.mock
def test_402_maps_to_plan_required(client: SupaBirdAPIWrapper) -> None:
    respx.get(f"{BASE}/me").mock(
        return_value=httpx.Response(402, json={"error": "plan_required", "message": "Upgrade."})
    )
    with pytest.raises(SupaBirdPlanRequiredError, match="SupaBird Pro or trial plan needed"):
        client.request("GET", "/me")


@respx.mock
def test_429_retries_after_retry_after(client: SupaBirdAPIWrapper) -> None:
    route = respx.get(f"{BASE}/me").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate_limited"}),
            httpx.Response(200, json={"name": "ok"}),
        ]
    )
    assert client.request("GET", "/me") == {"name": "ok"}
    assert route.call_count == 2


@respx.mock
def test_429_raises_after_retries(client: SupaBirdAPIWrapper) -> None:
    route = respx.get(f"{BASE}/me").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate_limited"})
    )
    with pytest.raises(SupaBirdRateLimitError) as info:
        client.request("GET", "/me")
    assert route.call_count == 3  # first try + 2 retries
    assert info.value.retry_after == 0


@respx.mock
def test_429_with_long_wait_raises_immediately(client: SupaBirdAPIWrapper) -> None:
    route = respx.post(f"{BASE}/posts").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "45"}, json={"error": "rate_limited"})
    )
    with pytest.raises(SupaBirdRateLimitError, match="Retry after 45 seconds"):
        client.request("POST", "/posts", json={"text": "x"})
    assert route.call_count == 1


@respx.mock
def test_other_errors_show_api_message(client: SupaBirdAPIWrapper) -> None:
    respx.post(f"{BASE}/posts").mock(
        return_value=httpx.Response(
            409, json={"error": "social_set_required", "message": "Pick a social set."}
        )
    )
    with pytest.raises(SupaBirdAPIError, match=r"409 \(social_set_required\): Pick a social set."):
        client.request("POST", "/posts", json={"text": "x"})


@respx.mock
def test_network_error_on_write_warns_about_duplicates(client: SupaBirdAPIWrapper) -> None:
    respx.post(f"{BASE}/posts").mock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(SupaBirdAPIError, match="duplicates"):
        client.request("POST", "/posts", json={"text": "x"})


@respx.mock
def test_wait_for_job_polls_until_completed(client: SupaBirdAPIWrapper) -> None:
    route = respx.get(f"{BASE}/jobs/j1").mock(
        side_effect=[
            httpx.Response(200, json={"id": "j1", "status": "running"}),
            httpx.Response(200, json={"id": "j1", "status": "completed", "result": {"id": "p1"}}),
        ]
    )
    job = client.wait_for_job("j1", max_wait=5)
    assert job["result"] == {"id": "p1"}
    assert route.call_count == 2


@respx.mock
def test_wait_for_job_failed(client: SupaBirdAPIWrapper) -> None:
    respx.get(f"{BASE}/jobs/j1").mock(
        return_value=httpx.Response(200, json={"id": "j1", "status": "failed", "error": "boom"})
    )
    with pytest.raises(SupaBirdAPIError, match="failed: boom"):
        client.wait_for_job("j1", max_wait=5)


@respx.mock
def test_wait_for_job_timeout() -> None:
    wrapper = SupaBirdAPIWrapper(api_key=KEY, job_poll_interval=10.0)
    respx.get(f"{BASE}/jobs/j1").mock(
        return_value=httpx.Response(200, json={"id": "j1", "status": "running"})
    )
    with pytest.raises(SupaBirdJobTimeoutError) as info:
        wrapper.wait_for_job("j1", max_wait=1)
    assert info.value.job_id == "j1"


@respx.mock
async def test_async_request_and_job(client: SupaBirdAPIWrapper) -> None:
    respx.get(f"{BASE}/me").mock(return_value=httpx.Response(200, json={"name": "async"}))
    respx.get(f"{BASE}/jobs/j2").mock(
        return_value=httpx.Response(200, json={"id": "j2", "status": "completed"})
    )
    assert (await client.arequest("GET", "/me")) == {"name": "async"}
    assert (await client.await_job("j2", max_wait=5))["status"] == "completed"
