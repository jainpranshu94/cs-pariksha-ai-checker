"""Minimal Supabase client (database rows + storage) using only the Python standard library,
so the quick "is there any work?" check can run before any package is installed."""
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUCKET = "checked-answers"          # existing public bucket that holds checked answer sheets
FOLDER = "ai-checked"               # AI-checked copies go in their own folder inside it
UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
MAX_TRIES = int(os.environ.get("MAX_TRIES", "2"))
# When Claude finds an upload is not an answer sheet for the test (blank, another paper, damaged),
# mark the attempt invalid as an admin would, unless an examiner has already checked it.
AUTO_INVALID = (os.environ.get("AUTO_INVALID") or "true").lower() != "false"
# Attempts submitted on or after this moment are AI-checked even if an examiner checks them first.
# Older attempts are AI-checked only if no examiner has checked them.
SINCE = os.environ.get("SINCE") or "2026-12-19T00:00:00+00:00"


def when(ts):
    """Timestamps from PostgREST, compared as moments (formats differ in fractions of a second)."""
    import datetime as dt
    if not ts:
        return dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    t = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def load_tests():
    with open(os.path.join(ROOT, "tests", "tests.json")) as f:
        return json.load(f)


class Supa:
    def __init__(self, url=None, key=None):
        self.url = (url or os.environ["SUPABASE_URL"]).rstrip("/")
        self.key = key or os.environ["SUPABASE_SERVICE_ROLE_KEY"]

    def _req(self, method, path, body=None, headers=None, raw=False, timeout=120):
        h = {"apikey": self.key}
        if not self.key.startswith("sb_"):      # legacy service_role JWT also goes in Authorization;
            h["Authorization"] = f"Bearer {self.key}"   # new sb_secret_ keys go on apikey only
        h["User-Agent"] = "cs-pariksha-ai-checker"
        h.update(headers or {})
        data = None
        if body is not None:
            if isinstance(body, (bytes, bytearray)):
                data = bytes(body)
            else:
                data = json.dumps(body).encode()
                h.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path.split('?')[0]} -> {e.code}: {e.read()[:300]!r}") from None
        if raw:
            return out
        return json.loads(out) if out else None

    # ---- database (PostgREST)
    def select(self, table, query):
        return self._req("GET", f"/rest/v1/{table}?{query}")

    def update(self, table, match, values):
        q = "&".join(f"{k}=eq.{urllib.parse.quote(str(v))}" for k, v in match.items())
        self._req("PATCH", f"/rest/v1/{table}?{q}", values, {"Prefer": "return=minimal"})

    def upsert(self, table, rows):
        self._req("POST", f"/rest/v1/{table}", rows,
                  {"Prefer": "resolution=merge-duplicates,return=minimal"})

    # ---- storage
    def upload_pdf(self, path, data):
        self._req("POST", f"/storage/v1/object/{BUCKET}/{urllib.parse.quote(path)}", data,
                  {"Content-Type": "application/pdf", "x-upsert": "true", "Cache-Control": "max-age=3600"},
                  timeout=300)
        return f"{self.url}/storage/v1/object/public/{BUCKET}/{urllib.parse.quote(path)}"

    # ---- work lists
    def eligible_attempts(self, tests, only=None):
        """Completed, valid attempts that still need an AI check: those of enabled tests, or,
        when ONLY_ATTEMPTS lists attempt ids, just those (any configured test, even one switched
        off or already checked by an examiner; used to compare AI and examiner marks).
        Newest submissions first, so students waiting now are checked before the old backlog."""
        if only is None:
            only = os.environ.get("ONLY_ATTEMPTS", "").replace(" ", "").split(",")
        only = [x for x in only if UUID.fullmatch(x or "")]
        ids = ",".join(tests if only else [t for t, v in tests.items() if v.get("enabled", True)])
        if not ids:
            return []
        rows = self.select("test_attempts",
                           "select=id,mock_test_id,answer_sheet_url,submitted_at,checked_answer_url,is_invalid,ai_checked_answer_url"
                           f"&mock_test_id=in.({ids})&status=eq.completed"
                           "&answer_sheet_url=not.is.null&order=submitted_at.desc"
                           + (f"&id=in.({','.join(only)})" if only else ""))
        checks = {c["attempt_id"]: c for c in self.select(
            "ai_checks", f"select=attempt_id,status,tries,submitted_at&mock_test_id=in.({ids})")}
        out = []
        for r in rows:
            if r.get("is_invalid"):
                continue
            c = checks.get(r["id"])
            reupload = bool(c and c.get("submitted_at") and when(r.get("submitted_at")) > when(c["submitted_at"]))
            if r.get("ai_checked_answer_url") and not reupload:
                continue                       # already AI-checked
            if not only and r.get("checked_answer_url") and when(r.get("submitted_at")) < when(SINCE):
                continue                       # older attempt an examiner has already checked
            if c and not reupload and not (c["status"] == "error" and c["tries"] < MAX_TRIES):
                continue                       # already submitted, done, flagged, or out of tries
            r["tries"] = 0 if (not c or reupload) else c["tries"]
            out.append(r)
        return out

    def pending_checks(self, tests):
        ids = ",".join(tests)
        return self.select("ai_checks", "select=*&status=eq.submitted"
                                        f"&mock_test_id=in.({ids})&order=submitted_at.asc")


def download(url, dest, timeout=300):
    req = urllib.request.Request(urllib.parse.quote(url, safe=":/%?=&+"), headers={"User-Agent": "cs-pariksha-ai-checker"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest
