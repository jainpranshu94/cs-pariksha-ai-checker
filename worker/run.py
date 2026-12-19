"""CS Pariksha AI checking job.

    python worker/run.py               collect finished batches, then submit new answer sheets
    python worker/run.py --dry-run     list what would be submitted; change nothing

Offline tools (no Supabase, no API calls):
    python worker/run.py build-request <test id> <answer.pdf> <out.json>
    python worker/run.py render-local  <test id> <answer.pdf> <reply.txt> <checked.pdf>
"""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "checker"))

import checker  # noqa: E402
import grading  # noqa: E402
from supa import AUTO_INVALID, FOLDER, Supa, download, load_tests  # noqa: E402

MAX_PER_RUN = int(os.environ.get("MAX_PER_RUN", "25"))
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.0, 20.0)}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def log(*a):
    print(*a, flush=True)


def prepare_sheet(url, tmp):
    ext = os.path.splitext(url.split("?")[0])[1].lower() or ".pdf"
    if ext not in (".pdf", ".jpg", ".jpeg", ".png", ".webp"):
        raise ValueError(f"unsupported answer sheet type {ext}")
    src = download(url, os.path.join(tmp, "answer" + ext))
    work = os.path.join(tmp, "work")
    meta = checker.prepare(src, work)
    if not meta["pages"]:
        raise ValueError("answer sheet has no pages")
    if len(meta["pages"]) > grading.MAX_PAGES:
        raise ValueError(f"{len(meta['pages'])} pages; the limit is {grading.MAX_PAGES}")
    return work, meta


def cost_usd(model, u):
    pin, pout = PRICES.get(model, PRICES["claude-sonnet-5-5"])
    # cache writes cost 1.25x input, cache reads 0.1x; batch = half price
    tin = (u.get("input_tokens", 0) + 1.25 * u.get("cache_creation_input_tokens", 0) +
           0.1 * u.get("cache_read_input_tokens", 0))
    return round((tin * pin + u.get("output_tokens", 0) * pout) / 2e6, 4)


# ------------------------------------------------------------------ submit
def submit(db, client, tests, dry_run=False):
    todo = db.eligible_attempts(tests)[:MAX_PER_RUN]
    log(f"{len(todo)} attempt(s) to submit")
    if dry_run:
        for r in todo:
            log(" ", r["id"], r["submitted_at"], r["answer_sheet_url"].rsplit("/", 1)[-1])
        return
    loaded, requests, rows = {}, [], []
    for r in todo:
        test = tests[r["mock_test_id"]]
        if test["folder"] not in loaded:
            loaded[test["folder"]] = grading.load_test(test["folder"])
        scheme, paper = loaded[test["folder"]]
        row = {"attempt_id": r["id"], "mock_test_id": r["mock_test_id"], "model": grading.MODEL,
               "scheme_version": scheme["_version"], "tries": r["tries"] + 1, "submitted_at": now()}
        tmp = tempfile.mkdtemp()
        try:
            work, meta = prepare_sheet(r["answer_sheet_url"], tmp)
            requests.append({"custom_id": r["id"], "params": grading.build_params(scheme, paper, work, meta)})
            row.update(status="submitted", pages=len(meta["pages"]), error=None,
                       usage={"bands": [p["bands"] for p in meta["pages"]],
                              "image_tokens": sum(p["view_tokens"] for p in meta["pages"])})
            log(f"  prepared {r['id']}: {len(meta['pages'])} pages")
        except Exception as e:
            row.update(status="error", error=f"prepare: {e}"[:500])
            log(f"  could not prepare {r['id']}: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rows.append(row)
    if requests:
        batch = client.messages.batches.create(requests=requests)
        log(f"submitted batch {batch.id} with {len(requests)} request(s)")
        for row in rows:
            if row["status"] == "submitted":
                row["batch_id"] = batch.id
    if rows:
        keys = set().union(*rows)
        db.upsert("ai_checks", [{k: row.get(k) for k in keys} for row in rows])


# ------------------------------------------------------------------ collect
def finish(db, tests, check, message):
    """Render, upload and record one finished check."""
    aid = check["attempt_id"]
    attempt = db.select("test_attempts", f"select=answer_sheet_url,checked_answer_url,is_invalid&id=eq.{aid}")[0]
    scheme, _ = grading.load_test(tests[check["mock_test_id"]]["folder"])
    u = message.usage
    usage = dict(check.get("usage") or {})
    usage.update({k: getattr(u, k, 0) or 0 for k in
                  ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")})
    usage["cost_usd_max"] = cost_usd(check.get("model") or grading.MODEL, usage)
    usage["stop_reason"] = message.stop_reason
    base = {"usage": usage, "completed_at": now()}
    text = grading.reply_text(message)
    try:
        rec = grading.parse(text)
    except Exception as e:
        reason = "reply cut off (max_tokens)" if message.stop_reason == "max_tokens" else str(e)
        db.update("ai_checks", {"attempt_id": aid}, {**base, "status": "error", "error": f"parse: {reason}"[:500],
                                                    "marks": {"raw_reply": text[-4000:]}})
        return f"{aid}: could not read the reply ({reason})"

    tmp = tempfile.mkdtemp()
    try:
        work, meta = prepare_sheet(attempt["answer_sheet_url"], tmp)
        if usage.get("bands") and usage["bands"] != [p["bands"] for p in meta["pages"]]:
            raise RuntimeError("page preparation differs from the submitted one; resubmit this attempt")
        try:
            clean, warns = grading.validate(rec, scheme, meta)
        except grading.NotAnswerSheet as e:
            mark = AUTO_INVALID and not attempt.get("checked_answer_url") and not attempt.get("is_invalid")
            db.update("ai_checks", {"attempt_id": aid}, {**base, "status": "not_answer_sheet", "error": str(e),
                                                        "marks": {"marked_invalid": mark}})
            if mark:
                db.update("test_attempts", {"id": aid}, {"is_invalid": True, "invalid_marked_at": now()})
            return f"{aid}: not an answer sheet for this test ({e})" + (" -> marked invalid" if mark else "")
        marks_path = os.path.join(tmp, "marks.json")
        with open(marks_path, "w") as f:
            json.dump(clean, f)
        out_pdf = os.path.join(tmp, "checked.pdf")
        warns += checker.render(work, marks_path, out_pdf)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
        with open(out_pdf, "rb") as f:
            url = db.upload_pdf(f"{FOLDER}/{aid}_{stamp}_ai_checked.pdf", f.read())
        db.update("test_attempts", {"id": aid}, {"ai_checked_answer_url": url})
        db.update("ai_checks", {"attempt_id": aid},
                  {**base, "status": "done", "total": clean["total"], "max_marks": clean["max"],
                   "marks": {**clean, "warnings": warns}, "error": None})
        return f"{aid}: {clean['total']:g}/{clean['max']} -> {url}" + (f" ({len(warns)} warning(s))" if warns else "")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def collect(db, client, tests):
    pending = db.pending_checks(tests)
    by_batch = {}
    for c in pending:
        by_batch.setdefault(c["batch_id"], {})[c["attempt_id"]] = c
    for batch_id, checks in by_batch.items():
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status != "ended":
            log(f"batch {batch_id}: still {b.processing_status}")
            continue
        log(f"batch {batch_id}: ended, collecting {len(checks)} result(s)")
        seen = set()
        for res in client.messages.batches.results(batch_id):
            c = checks.get(res.custom_id)
            if not c:
                continue
            seen.add(res.custom_id)
            kind = res.result.type
            if kind != "succeeded":
                detail = getattr(getattr(res.result, "error", None), "error", None)
                msg = f"batch result {kind}" + (f": {getattr(detail, 'message', detail)}" if detail else "")
                db.update("ai_checks", {"attempt_id": c["attempt_id"]},
                          {"status": "error", "error": msg[:500], "completed_at": now()})
                log(f"  {c['attempt_id']}: {msg}")
                continue
            try:
                log("  " + finish(db, tests, c, res.result.message))
            except Exception as e:
                traceback.print_exc()
                db.update("ai_checks", {"attempt_id": c["attempt_id"]},
                          {"status": "error", "error": f"render/upload: {e}"[:500], "completed_at": now()})
        for aid in set(checks) - seen:
            db.update("ai_checks", {"attempt_id": aid},
                      {"status": "error", "error": "no result in the ended batch", "completed_at": now()})


# ------------------------------------------------------------------ offline tools
def offline(cmd, args):
    tests = load_tests()
    scheme, paper = grading.load_test(tests[args[0]]["folder"])
    tmp = tempfile.mkdtemp()
    work = os.path.join(tmp, "work")
    meta = checker.prepare(args[1], work)
    if cmd == "build-request":
        params = grading.build_params(scheme, paper, work, meta)
        with open(args[2], "w") as f:
            json.dump(params, f)
        sys_chars = len(params["system"][0]["text"])
        img = sum(p["view_tokens"] for p in meta["pages"])
        log(f"{len(meta['pages'])} pages, ~{img} image tokens, system prompt {sys_chars} chars (~{sys_chars // 4} tokens),"
            f" request {os.path.getsize(args[2]) / 1e6:.1f} MB")
    else:
        with open(args[2]) as f:
            text = f.read()
        clean, warns = grading.validate(grading.parse(text), scheme, meta)
        with open(os.path.join(tmp, "marks.json"), "w") as f:
            json.dump(clean, f)
        warns += checker.render(work, os.path.join(tmp, "marks.json"), args[3])
        log(f"total {clean['total']:g}/{clean['max']}; wrote {args[3]}")
        for w in warns:
            log("  warning:", w)
        shutil.copytree(work, os.path.splitext(args[3])[0] + "_pages", dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    args = sys.argv[1:]
    if args and args[0] in ("build-request", "render-local"):
        return offline(args[0], args[1:])
    import anthropic
    tests = load_tests()
    db = Supa()
    client = anthropic.Anthropic()
    dry = "--dry-run" in args
    if not dry:
        collect(db, client, tests)
    submit(db, client, tests, dry_run=dry)


if __name__ == "__main__":
    main()
