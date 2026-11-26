# langchain-supabird

LangChain tools for [SupaBird](https://supabird.io), your social media growth agent. Find viral content, write in your voice and schedule posts across all major social platforms.

With this package a LangChain agent can schedule posts and threads on X, LinkedIn, Threads, Bluesky, Instagram and TikTok, generate post ideas, read scheduled and published posts, drafts and saved ideas, and manage posting slots, through the [SupaBird REST API](https://api.supabird.io/v1/docs).

## Installation

```bash
pip install -U langchain-supabird
```

## Credentials

You need a SupaBird account on a Pro or trial plan and an API key:

1. Sign in at [x.supabird.io](https://x.supabird.io).
2. Open **Profile → API & Apps** ([direct link](https://x.supabird.io/dashboard?tab=account&view=api)) and create a key. It starts with `sb_live_` and is shown once.
3. Set it as an environment variable:

```bash
export SUPABIRD_API_KEY="sb_live_..."
```

Or pass it in code: `SupaBirdToolkit(api_key="sb_live_...")`. The key is stored as a pydantic `SecretStr` and only sent in the `Authorization` header.

## Quickstart

```python
from langchain_supabird import SupaBirdToolkit

toolkit = SupaBirdToolkit()  # reads SUPABIRD_API_KEY
tools = {tool.name: tool for tool in toolkit.get_tools()}

# Check the connection
print(tools["supabird_get_account"].invoke({}))

# See which brands (social sets) and networks are connected
print(tools["supabird_list_social_sets"].invoke({}))

# What is already scheduled?
print(tools["supabird_list_scheduled_posts"].invoke({"limit": 5}))
```

Schedule a post into the next free posting slot (this queues a real post on your account):

```python
result = tools["supabird_create_post"].invoke(
    {"text": "Shipping a new feature today.", "when": "next_slot", "networks": ["x"]}
)
print(result)  # {"id": "...", "status": "scheduled", "scheduled_at": "...", ...}

# Changed your mind? This moves the post back to Drafts.
# tools["supabird_unschedule_post"].invoke({"post_id": "<id from above>"})
```

Tools return a JSON string for the model. When invoked with a tool call, the parsed API response is also available as `ToolMessage.artifact`.

## Use it in an agent

```python
# pip install -U langchain "langchain[anthropic]"
from langchain.agents import create_agent
from langchain_supabird import SupaBirdToolkit

agent = create_agent(
    model="claude-sonnet-4-6",
    tools=SupaBirdToolkit().get_tools(),
    system_prompt="You help the user plan and schedule social media posts with SupaBird. "
    "Always show the final text and get a yes before scheduling.",
)

agent.invoke(
    {"messages": [{"role": "user", "content": "Generate 5 post ideas in the style of levelsio, "
                   "then schedule the best one in my next free slot."}]}
)
```

Read-only agent (no posting, unscheduling, idea generation or slot changes):

```python
tools = SupaBirdToolkit(read_only=True).get_tools()
```

## Tools

| Tool | API call | What it does |
| --- | --- | --- |
| `supabird_get_account` | `GET /v1/me` | Account name, X username, plan, handles, number of social sets |
| `supabird_list_social_sets` | `GET /v1/social-sets` | Social sets (brands) and their connected socials |
| `supabird_list_connected_socials` | `GET /v1/socials` | Connected accounts per network and whether they can post |
| `supabird_create_post` | `POST /v1/posts` | Schedule a post or thread: next free slot (default), a set time, or now (opt-in) |
| `supabird_unschedule_post` | `DELETE /v1/posts/{id}` | Cancel a scheduled post everywhere; it moves to Drafts |
| `supabird_get_post` | `GET /v1/posts/{id}` | One post with its public URL on every network |
| `supabird_list_scheduled_posts` | `GET /v1/posts/scheduled` | Scheduled posts, newest first, paginated |
| `supabird_list_published_posts` | `GET /v1/posts/published` | Published posts with URLs, newest first (max 25 per page) |
| `supabird_list_drafts` | `GET /v1/drafts` | Drafts, newest first |
| `supabird_list_saved_ideas` | `GET /v1/saved-posts` | Saved ideas (default `ideas_lab`) and other saved posts |
| `supabird_generate_post_ideas` | `POST /v1/ideas` | Generate 5 to 20 post ideas in your style or a creator's style (spends credits, about a minute) |
| `supabird_get_job` | `GET /v1/jobs/{id}` | Check a background job that was still running |
| `supabird_add_posting_slot` | `POST /v1/posting-slots` | Add a weekly posting slot |

## Safety defaults

- **Posting now is off by default.** `supabird_create_post` only schedules (`next_slot` or `scheduled_at`) unless you build it with `allow_post_now=True` (or `SupaBirdToolkit(allow_post_now=True)`). `when="now"` publishes publicly within about a minute.
- The default for `when` is the next free posting slot (within the next 8 days).
- Tool descriptions tell the model to confirm text with the user, to unschedule only when asked, and that retries of a post can create duplicates (the API has no idempotency key).
- Instagram and TikTok need media; TikTok also needs TikTok-specific settings this version does not send.

## Errors, limits and background jobs

- API errors are returned to the agent as the tool result (`handle_tool_error=True`); build a tool with `handle_tool_error=False` to get exceptions instead. All errors subclass `SupaBirdAPIError` (a `ToolException`):
  - `SupaBirdAuthError` (401): missing or invalid key.
  - `SupaBirdPlanRequiredError` (402): "SupaBird Pro or trial plan needed".
  - `SupaBirdRateLimitError` (429): the API allows 60 requests and 20 writes per minute. The client waits for `Retry-After` and retries up to 2 times (if the wait is 30 seconds or less) before raising; `retry_after` holds the wait.
- Long calls answer `202 {job_id}`. `supabird_generate_post_ideas` (up to 120 s) and `supabird_create_post` (up to 60 s) poll `GET /v1/jobs/{id}` every 3 s. If the job is still running after that, the tool returns `{"job_id": ..., "status": "running"}` and the agent can check it with `supabird_get_job`.
- Social sets: if the account has several sets, pass `social_set` (name, id or handle) when posting; reads cover every set when it is empty.

## Configuration

```python
from langchain_supabird import SupaBirdAPIWrapper, SupaBirdCreatePostTool

client = SupaBirdAPIWrapper(
    api_key="sb_live_...",          # default: SUPABIRD_API_KEY
    timeout=30.0,                   # seconds per HTTP request
    max_rate_limit_retries=2,       # retries on 429
    job_poll_interval=3.0,          # seconds between job polls
)
tool = SupaBirdCreatePostTool(api_wrapper=client, max_wait_seconds=60)
```

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . --group test          # pip >= 25.1
pytest tests/unit_tests --disable-socket --allow-unix-socket
# On Windows, asyncio needs a localhost socket pair: use --allow-hosts=127.0.0.1,::1 instead
# Live tests against the real API (schedules a post 12 days out and deletes it again):
SUPABIRD_API_KEY=sb_live_... pytest tests/integration_tests -m live
```

## Links

- SupaBird: https://supabird.io · App: https://x.supabird.io
- API reference: https://api.supabird.io/v1/docs
- Privacy: https://supabird.io/privacy · Terms: https://supabird.io/terms
- Support: farid@supabird.io

## License

MIT
