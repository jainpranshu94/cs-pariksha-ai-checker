# CS Pariksha AI checker

This job checks students' handwritten answer sheets with Claude and puts a red-pen checked copy next to each attempt in Supabase. Tests are listed in `tests/tests.json`; only those with `"enabled": true` are checked automatically:

| Test | id | Status |
|---|---|---|
| DPA Unit Test 1 (2 series) | `a72b6f86-…`, `f448b32d-…` | on |
| DPA Full Test 1 (3 series) | `6f90f5ae-…`, `f22055d2-…`, `eec33cb8-…` | off until its scheme is approved (middle-ground calibration) |
| DPA Full Test 2 (3 series) | `d0b33ce5-…`, `4dc7340b-…`, `18e6c141-…` | off until its scheme is approved |
| CMADD Full Test 1 (3 series) | `7c317d72-…`, `fa5bc47a-…`, `3c4d89dd-…` | on |
| CMADD Full Test 2 (3 series) | `4f436f5f-…`, `8f92aaa2-…`, `304f1c19-…` | off, awaiting calibration |

The same paper often appears under several test series (each with its own mock test id); all ids of one paper point to the same `tests/<folder>`.

## What it does every hour
1. **Finds work.** A quick check, before anything is installed, looks for `test_attempts` of the tests in `tests/tests.json` that meet all of these:
   - completed
   - not marked invalid
   - have an answer sheet
   - have no `ai_checked_answer_url` yet

   Older attempts that an examiner has already checked are skipped. Attempts submitted on or after `SINCE` (19 Dec 2026) are AI-checked either way. If nothing qualifies, the run stops in about 10 seconds.
2. **Submits.** Each answer sheet is downloaded and its pages are straightened. The ruled lines are numbered so Claude can say where to write. All sheets go to Claude in one **Message Batch**, at half price. Each attempt gets a row in `ai_checks` with status `submitted`.
3. **Collects.** Most batches finish within an hour. On a later run, for each finished sheet, the job:
   - reads Claude's marks
   - checks them: marks rounded to 0.5 and capped at 5 per question; the total is always added up in code
   - draws the red-pen marks on the original pages
   - uploads the checked PDF to `checked-answers/ai-checked/<attempt id>_<time>_ai_checked.pdf`
   - fills in `test_attempts.ai_checked_answer_url`

   It never touches `checked_answer_url`, `checked_at` or the email columns, so nothing reaches students automatically.

## Tracking table: `ai_checks`
There is one row per attempt. Only the service key can read it. Its status is one of:
- `submitted`
- `done`, with total, per-question marks and reasons, and warnings
- `not_answer_sheet`: the upload isn't an answer to this paper (blank, another paper, damaged); no PDF is made, and the attempt is **marked invalid** (`is_invalid`, `invalid_marked_at`) as an admin would, unless an examiner has already checked it. The student then sees "Invalid Answer Sheet"; undo with **Mark Valid** in the admin panel. Set the repository variable `AUTO_INVALID` to `false` to stop this.
- `error`: retried once automatically, then left for you

The `usage` column holds token counts and an upper-bound cost (`cost_usd_max`).

To check an attempt again, delete its `ai_checks` row and clear its `ai_checked_answer_url`. A new upload by the student (a later `submitted_at`) is picked up again automatically.

## Setup (once)
1. Create a **private** GitHub repository and upload everything in this folder. Include the hidden `.github` folder: on a Mac, press Cmd+Shift+. in Finder to see it.
2. In the repo, go to **Settings → Secrets and variables → Actions**.
   - **Secrets** tab:
     - `ANTHROPIC_API_KEY`: from platform.claude.com → Settings → API keys.
     - `SUPABASE_SERVICE_ROLE_KEY`: from Supabase → Project Settings → API Keys → Secret keys → New secret key (an `sb_secret_…` key; the legacy `service_role` key also works until Supabase retires it). It bypasses all access rules, so keep it only here.
   - **Variables** tab:
     - `SUPABASE_URL` = `https://wdnzfykucprlawqtftil.supabase.co`
     - Optional `MODEL`: default `claude-sonnet-5-5`. Use `claude-opus-5-5` for about 2x the cost.
     - Optional `EFFORT`: default `medium`; `low` or `high` also work.
3. Go to **Actions → AI answer-sheet checking → Run workflow** and tick **dry run**. The log should list the waiting DPA attempts. Then run it again without dry run, or wait for the hourly schedule.

## Checking particular attempts (e.g. to compare with an examiner)
Actions → AI answer-sheet checking → Run workflow → paste attempt ids (comma-separated) into **attempt_ids**. Those attempts are checked even if their test is switched off or an examiner has already checked them; nothing else is submitted in that run. Results land in `ai_checks` and `ai_checked_answer_url` as usual.

## Either/or questions
A scheme can list `choices` (e.g. Q4 or Q4A). Claude marks every part the student wrote; the code counts the better-scoring alternative and writes "Not counted: Q4A counts" where the other one's marks would go.

## Adding another test later
1. Add `tests/<folder>/scheme.json`, the approved marking scheme, in the same format as DPA's.
2. Add `tests/<folder>/question_paper.txt`.
3. Add a line for the test's id to `tests/tests.json` with `"enabled": false`, try it on a few attempts with **attempt_ids**, then set it to `true`.

## Trying it without Supabase or the API
```
pip install -r requirements.txt
python worker/run.py build-request <test id> answer.pdf request.json       # shows pages, tokens, request size
python worker/run.py render-local  <test id> answer.pdf reply.txt out.pdf  # draws a saved Claude reply
```

## Cost
Unit Test 1, paper 5 has 18 pages. That's about 21k image tokens plus a 5k-token prompt, and a few thousand output tokens including Claude's thinking. At batch prices on Sonnet 5.5 this comes to about $0.05 a paper (about ₹4). GitHub Actions minutes stay within the free 2,000 a month: idle runs are about 1 billed minute each, 24 a day.

A full test (3 hours, often 30-50 pages, longer marking scheme) costs roughly $0.10-0.15 a paper (about ₹9-13).
