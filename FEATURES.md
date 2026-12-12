# Features

What Recall does, described from the user's side. "Checked by" names the
automated check that proves it still works.

## Getting in

- **Password gate.** If the deployment has a demo password, I see a password
  screen first. After I enter it once, the browser remembers me. If the
  password changes, I'm asked again.
  Checked by: `backend/tests/test_deploy.py`, the driver (no password set).
- **Health badge.** The top-right badge tells me whether everything is working.
  If the database, the model or another part is down, it says which one, and it
  updates by itself when things recover.
  Checked by: `frontend/src/lib/health.test.ts`, `backend/tests/test_health.py`, the driver.

## Chat

- **Ask anything and watch the answer stream in.** I type a message and the
  reply appears word by word. Under it I see how many tokens it used.
  Checked by: the driver.
- **Stop an answer.** While it's answering, I can press Stop.
- **Conversations are kept.** Each chat appears in the sidebar under its first
  message. I can reopen it later or delete it.
  Checked by: the driver.
- **See what the agent did.** When it uses a tool, a card shows which tool,
  what it asked for and what came back.
- **It doesn't hang.** If the model or a tool is slow or broken, I get a clear
  error within a set time instead of an endless spinner.
  Checked by: `backend/tests/test_failure_modes.py`, `frontend/src/api/sse.test.ts`.

## Tools the agent uses for me

- **Answers from my documents** (`search_documents`), with the file and page it
  used.
- **Answers from the company database** (`query_database`). I ask in plain
  English, and it runs read-only SQL. It can't change or delete data, even if
  I ask it to.
  Checked by: `backend/tests/test_sql_guard.py`, `backend/tests/test_prompt_injection.py`.
- **Web search and reading a page** (`web_search`, `fetch_url`), with links to
  its sources. It never reads private or internal addresses.
  Checked by: `backend/tests/test_web_tools.py`.
- **Calculator** and **current date and time** in any time zone.

## Documents

- **Upload PDF, TXT or Markdown.** I drop files on the Documents page. Each one
  shows "Processing" and then "Ready", with its size, pages and chunk count.
  Scanned PDFs with no text show "Failed" and say why.
  Checked by: `backend/tests/test_documents_api.py`, the driver.
- **Delete a document**, and it's no longer used in answers.

## Memory

- **Recall remembers things about me** across conversations. It saves them
  when I ask, or picks them up after each answer.
- **I can manage what it remembers.** On the Memory page I can add a memory
  with a kind and an importance, edit it or delete it.
  Checked by: `backend/tests/test_memory.py`, the driver.
- **Search my memories** to see how each one would rank for a question.
  Checked by: the driver.

## In progress: Recall Jobs (not visible in the app yet)

Off unless `JOBS_ENABLED` is set. It has no page or routes yet.

- Collects job listings from Greenhouse, Lever, Ashby and Hacker News "Who is
  hiring".
- Reads each listing, drops ones that clearly don't fit, and ranks the rest by
  how well they match my profile, explaining the score.
- Drafts application notes that only claim things my profile backs up.

Checked by: `backend/tests/test_jobs_*.py`. Plan: `docs/jobs-plan.md`.

## Proving it in the running app

`cd frontend && npm run drive` starts the app on a fresh database with a fake
model, which needs no API key and spends nothing. It then chats, adds and
searches a memory, uploads a document and reopens the chat. It saves
`artifacts/drive/screenshot.png` and `artifacts/drive/snapshot.yml`.
