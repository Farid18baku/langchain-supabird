"""Small HTTP client for the SupaBird public REST API (https://api.supabird.io/v1)."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, Optional

import httpx
from langchain_core.tools import ToolException
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from langchain_supabird._version import __version__

DEFAULT_BASE_URL = "https://api.supabird.io/v1"
API_KEY_ENV_VAR = "SUPABIRD_API_KEY"
API_KEY_HELP = (
    "Create a key in SupaBird: Profile -> API & Apps "
    "(https://x.supabird.io/dashboard?tab=account&view=api). Needs a Pro or trial plan."
)


class SupaBirdAPIError(ToolException):
    """An error answered by the SupaBird API (or raised while waiting for a job).

    Subclasses ``ToolException`` so SupaBird tools hand the message back to the
    agent instead of crashing the run.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        error_code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class SupaBirdAuthError(SupaBirdAPIError):
    """401: missing or invalid API key."""


class SupaBirdPlanRequiredError(SupaBirdAPIError):
    """402: the account needs a SupaBird Pro or trial plan (or has no credits left)."""


class SupaBirdRateLimitError(SupaBirdAPIError):
    """429: too many requests. ``retry_after`` is the wait in seconds, if sent."""

    def __init__(self, message: str, *, retry_after: Optional[float] = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class SupaBirdJobTimeoutError(SupaBirdAPIError):
    """A background job did not finish within the wait time. ``job_id`` can be polled later."""

    def __init__(self, message: str, *, job_id: str) -> None:
        super().__init__(message)
        self.job_id = job_id


def _retry_after_seconds(response: httpx.Response) -> Optional[float]:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _error_from_response(response: httpx.Response) -> SupaBirdAPIError:
    code: Optional[str] = None
    api_message: Optional[str] = None
    try:
        body = response.json()
        if isinstance(body, dict):
            code = body.get("error")
            api_message = body.get("message")
    except ValueError:
        pass
    status = response.status_code
    detail = api_message or response.reason_phrase or "Request failed"
    if status == 401:
        return SupaBirdAuthError(
            f"SupaBird API key is missing or not valid ({detail}). {API_KEY_HELP}",
            status_code=status,
            error_code=code,
        )
    if status == 402:
        return SupaBirdPlanRequiredError(
            f"SupaBird Pro or trial plan needed ({detail}).",
            status_code=status,
            error_code=code,
        )
    if status == 429:
        retry_after = _retry_after_seconds(response)
        wait = f" Retry after {retry_after:g} seconds." if retry_after is not None else ""
        return SupaBirdRateLimitError(
            f"SupaBird rate limit reached (60 requests and 20 writes per minute).{wait}",
            retry_after=retry_after,
            status_code=status,
            error_code=code,
        )
    prefix = f"SupaBird API error {status}"
    if code:
        prefix += f" ({code})"
    return SupaBirdAPIError(f"{prefix}: {detail}", status_code=status, error_code=code)


def _network_error(method: str, exc: httpx.HTTPError) -> SupaBirdAPIError:
    message = f"Could not reach the SupaBird API ({type(exc).__name__})."
    if method.upper() != "GET":
        message += (
            " The request may or may not have been applied; check (e.g. list scheduled posts) "
            "before sending it again, because retries can create duplicates."
        )
    return SupaBirdAPIError(message)


def _clean(data:Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if data is None:
        return None
    return {k: v for k, v in data.items() if v is not None}


class SupaBirdAPIWrapper(BaseModel):
    """Client for the SupaBird REST API.

    The API key is read from ``api_key`` or the ``SUPABIRD_API_KEY`` environment
    variable and kept as a ``SecretStr``; it is only ever sent in the
    ``Authorization`` header.
    """

    model_config = ConfigDict(extra="forbid")

    api_key: SecretStr = Field(
        default_factory=secret_from_env(
            API_KEY_ENV_VAR,
            error_message=(
                f"Did not find a SupaBird API key. Set the {API_KEY_ENV_VAR} environment "
                f"variable or pass api_key. {API_KEY_HELP}"
            ),
        )
    )
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 30.0
    """Seconds per HTTP request."""
    max_rate_limit_retries: int = 2
    """How often to retry a request answered with 429 before raising."""
    max_retry_wait: float = 30.0
    """Retry a 429 only if Retry-After is at most this many seconds."""
    job_poll_interval: float = 3.0
    """Seconds between GET /v1/jobs/{id} polls."""

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            "Accept": "application/json",
            "User-Agent": f"langchain-supabird/{__version__}",
        }

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + "/" + path.lstrip("/")

    @staticmethod
    def _parse(response: httpx.Response) -> Dict[str, Any]:
        if response.status_code >= 400:
            raise _error_from_response(response)
        if not response.content:
            return {}
        data = response.json()
        return data if isinstance(data, dict) else {"data": data}

    def _should_retry(self, response: httpx.Response, attempt: int) -> Optional[float]:
        if response.status_code != 429 or attempt >= self.max_rate_limit_retries:
            return None
        wait = _retry_after_seconds(response)
        wait = 1.0 if wait is None else wait
        return wait if wait <= self.max_retry_wait else None

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send a request and return the JSON body. Raises ``SupaBirdAPIError`` on errors."""
        attempt = 0
        with httpx.Client(timeout=self.timeout) as client:
            while True:
                try:
                    response = client.request(
                        method,
                        self._url(path),
                        params=_clean(params),
                        json=_clean(json),
                        headers=self._headers(),
                    )
                except httpx.HTTPError as exc:
                    raise _network_error(method, exc) from exc
                wait = self._should_retry(response, attempt)
                if wait is None:
                    return self._parse(response)
                attempt += 1
                time.sleep(wait)

    async def arequest(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Async version of :meth:`request`."""
        attempt = 0
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            while True:
                try:
                    response = await client.request(
                        method,
                        self._url(path),
                        params=_clean(params),
                        json=_clean(json),
                        headers=self._headers(),
                    )
                except httpx.HTTPError as exc:
                    raise _network_error(method, exc) from exc
                wait = self._should_retry(response, attempt)
                if wait is None:
                    return self._parse(response)
                attempt += 1
                await asyncio.sleep(wait)

    # ---- background jobs (202 + job_id) -------------------------------------

    @staticmethod
    def _job_done(job: Dict[str, Any], job_id: str) -> bool:
        status = job.get("status")
        if status == "failed":
            raise SupaBirdAPIError(
                f"SupaBird job {job_id} failed: {job.get('error') or 'no error message'}"
            )
        return status == "completed"

    @staticmethod
    def _timeout_error(job_id: str, waited: float) -> SupaBirdJobTimeoutError:
        return SupaBirdJobTimeoutError(
            f"SupaBird job {job_id} is still running after {waited:g} seconds. "
            "Check it later with the supabird_get_job tool (jobs are kept for 1 hour).",
            job_id=job_id,
        )

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self.request("GET", f"/jobs/{job_id}")

    async def aget_job(self, job_id: str) -> Dict[str, Any]:
        return await self.arequest("GET", f"/jobs/{job_id}")

    def wait_for_job(self, job_id: str, max_wait: float) -> Dict[str, Any]:
        """Poll ``GET /v1/jobs/{id}`` until completed or failed, at most ``max_wait`` seconds."""
        deadline = time.monotonic() + max_wait
        while True:
            job = self.get_job(job_id)
            if self._job_done(job, job_id):
                return job
            if time.monotonic() + self.job_poll_interval > deadline:
                raise self._timeout_error(job_id, max_wait)
            time.sleep(self.job_poll_interval)

    async def await_job(self, job_id: str, max_wait: float) -> Dict[str, Any]:
        """Async version of :meth:`wait_for_job`."""
        deadline = time.monotonic() + max_wait
        while True:
            job = await self.aget_job(job_id)
            if self._job_done(job, job_id):
                return job
            if time.monotonic() + self.job_poll_interval > deadline:
                raise self._timeout_error(job_id, max_wait)
            await asyncio.sleep(self.job_poll_interval)
