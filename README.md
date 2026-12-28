# Research Desk — Groq edition (December 2026)

A beginner-friendly, single-agent research assistant using CrewAI, Streamlit,
free DuckDuckGo/DDGS web search, and OpenAI GPT-OSS models hosted by Groq.
No OpenAI API key is needed.

## Files
- app.py — interface, searches, research agent, report export, fallback
- requirements.txt — pinned Python packages
- .streamlit/config.toml — visual theme
- secrets.example.toml — configuration template, no real credentials
- .gitignore — protects local secrets
- test_app.py — offline smoke tests

Flow: Research topic → preliminary web searches → one CrewAI agent with the
web_search tool → Groq GPT-OSS → structured report, evidence links and downloads.

The application uses retrieved titles and snippets, not full articles. Open
the sources and independently verify important claims. Search, model and
citation accuracy are not guaranteed.

## 1. Create a free Groq account and API key
1. Go to https://console.groq.com/keys and create or sign into your account.
2. Create an API key and copy it to a secure place.
3. Check your account's exact limits at https://console.groq.com/settings/limits.
4. Paste the key into the app's password-masked sidebar input.

You do not need a ChatGPT subscription or separate OpenAI API key. Groq hosts
OpenAI's open-weight GPT-OSS models, not OpenAI's proprietary ChatGPT models.

Default primary: openai/gpt-oss-120b
Default fallback: openai/gpt-oss-20b

Both models appear in Groq's current catalog and support local tool calling.
The application uses CrewAI's native OpenAI-compatible provider with a small
compatibility adapter (keeps full model IDs and strips unsupported message-name
fields) at the Groq endpoint at https://api.groq.com/openai/v1, with a Groq key. The OpenAI SDK
is a client library, not a separate paid service in this configuration.

Free-tier request/token limits apply. The app retries once on the fallback
model if the primary hits a model-specific rate limit, is unavailable, or
experiences a temporary service failure. If both models or your entire
organization are limited, wait for the reset or upgrade your plan. Switching
models or creating additional keys in the same organization does not
guarantee additional usage. Never rotate keys to evade limits.

DDGS uses DuckDuckGo first and another free DDGS engine if DuckDuckGo fails.
No paid search API key is needed. Public search services may block or throttle.

## 2. Deploy on Streamlit Community Cloud (recommended)
No local Python installation is required for this path.

1. Download and unzip Groq_Research_Agent.zip.
2. Sign in at https://github.com and create a repository called groq-research-agent.
3. Upload the CONTENTS of the extracted folder: app.py, requirements.txt,
   README.md, test_app.py, secrets.example.toml, .gitignore and
   .streamlit/config.toml. Do not upload the ZIP itself or a secret key.
   If the GitHub uploader misses hidden files, create them with Add file >
   Create new file, entering the complete path, then paste the file contents.
   Commit changes to main.
4. Sign in at https://share.streamlit.io using GitHub.
5. Create an app and select:
   - Repository: your-username/groq-research-agent
   - Branch: main
   - Main file path: app.py
6. Select Python 3.12 in Advanced settings. The pinned CrewAI release does
   not support Python 3.14.
7. By default, users enter their own Groq API key. No app secret is required.
8. If you intentionally offer a shared key, paste the following into Advanced
   settings > Secrets (or App settings > Secrets after deployment):

   GROQ_API_KEY = "your-real-groq-api-key"
   ALLOW_SHARED_KEY = true
   PRIMARY_MODEL = "openai/gpt-oss-120b"
   FALLBACK_MODEL = "openai/gpt-oss-20b"

   Never publish these real values to GitHub. A public shared key means every
   visitor can consume your organization's Groq quota or paid usage. Prefer
   bring-your-own-key or private access. Use proper authentication, usage
   controls and monitoring before a large public rollout.
9. Click Deploy and allow dependencies to install.
10. Open your app's sidebar, enter your key, then test a research topic.
    Example: "AI for real-time budget monitoring in public hospitals in Pakistan."

## 3. Run locally (optional)
Install Python 3.12: https://www.python.org/downloads/
Open a terminal in the extracted folder.

Windows PowerShell:
    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m streamlit run app.py

macOS/Linux:
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m streamlit run app.py

Open http://localhost:8501 and enter your Groq key in the sidebar. To enable
an intentionally shared local key, copy secrets.example.toml to
.streamlit/secrets.toml and fill it in privately.

## 4. How it works
- SearchSession: bounded search calls; deduplicates results and keeps links.
- build_llm: creates an OpenAI-compatible CrewAI LLM directed only to Groq.
- run_agent: creates one researcher, one task, one sequential Crew.
- generate_report: pre-searches, creates the report, and switches once to the
  second model on qualifying errors. Existing search evidence is reused.
- main: Streamlit UI, report display, source tabs, Markdown and text downloads.

Report depth controls approximate response length and search budget. Free-tier
quotas are limited, so start with Quick overview. The larger model provides
the default report and the smaller is the fallback; users may reverse them.
Custom IDs must be actual Groq chat-capable tool-calling models.

## 5. Testing
From the project directory with the dependencies installed:
    python -m unittest test_app -v
The tests simulate provider calls, search results, rate-limit and quota errors,
and a full CrewAI tool-call round trip through a mocked Groq HTTP response.
A genuine Groq key is still required for a live end-to-end report.

## 6. Troubleshooting
- ModuleNotFoundError: verify requirements.txt is in the repository root;
  inspect Streamlit deployment logs and choose Python 3.12.
- 401 or invalid key: create/check the key at console.groq.com/keys.
- 429: the app attempts the fallback when enabled; wait for the request or
  token reset if both models are limited. Check the Groq account Limits page.
- Model unavailable: select an active model ID from Groq's model catalog.
- No search results: try a focused query or wait and retry.
- Incomplete report: choose a shorter depth or generate again after reset.
- Many users: the app caps concurrent requests at two per process, applies a
  15-second session cooldown, bounds search calls, limits agent iterations
  and output tokens. These are prototype controls, not global quotas,
  authentication, distributed rate limiting, or a durable job queue.
- Do not enter personal/confidential data. Topic and snippets go to Groq
  and search providers. Reports are retained only in session state until cleared
  or the session ends. No database or permanent report archive is provided.

## Official documentation
- Groq API keys: https://console.groq.com/keys
- Groq model catalog: https://console.groq.com/docs/models
- Groq model limits: https://console.groq.com/docs/rate-limits
- Groq compatibility: https://console.groq.com/docs/openai
- Groq local tool calling: https://console.groq.com/docs/tool-use/local-tool-calling
- CrewAI LLMs: https://docs.crewai.com/v1.15.55/en/concepts/llms
- Streamlit Cloud: https://docs.streamlit.io/deploy/streamlit-community-cloud
- Streamlit secrets: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
- DDGS: https://pypi.org/project/ddgs/9.14.0/
