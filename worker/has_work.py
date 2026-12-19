"""Prints work=true/false for GitHub Actions, so idle runs stop before installing anything."""
import os

from supa import Supa, load_tests

tests = load_tests()
db = Supa()
on = [v["name"] for v in tests.values() if v.get("enabled", True)]
print("tests switched on:", ", ".join(on) or "none")
if os.environ.get("ONLY_ATTEMPTS", "").strip():
    print("only these attempts:", os.environ["ONLY_ATTEMPTS"])
n_new = len(db.eligible_attempts(tests))
n_wait = len(db.pending_checks(tests))
print(f"{n_new} attempt(s) to submit, {n_wait} waiting for results")
with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
    f.write(f"work={'true' if n_new or n_wait else 'false'}\n")
