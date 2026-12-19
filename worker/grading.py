"""The grading request sent to Claude, and the checks applied to what comes back."""
import base64
import hashlib
import json
import os
import re

import cv2

from supa import ROOT

MODEL = os.environ.get("MODEL") or "claude-sonnet-5-5"
EFFORT = os.environ.get("EFFORT") or "medium"
MAX_TOKENS = 32000
MAX_PAGES = 70

INSTRUCTIONS = """You are a senior examiner for the ICSI CS Professional examination. You are checking one student's handwritten answer sheet for "{test}" ({max} marks). Mark like a careful human examiner: {tone}, consistent with the marking scheme, and brief in comments.

# What you are given
1. The question paper.
2. The approved marking scheme (JSON). Each question lists its points as [id, marks, what earns the marks, comment to write when the point is missing or weak]. Follow its "rules" exactly; they were calibrated against senior examiners.
3. Photos of the student's pages, in order. In each photo, green numbers in the left margin label the ruled-line bands (band 1 is the top line). Refer to places on a page only by these band numbers.

# How to check
- Read every page. Find where each answer starts ("Q1", "Ans 1", "1." and so on). Answers can be out of order or run onto later pages.
- For each question id in the scheme, decide which scheme points the student earned, in any wording, and add them up in steps of {step}. Apply every rule in the scheme.
- Do not transcribe the student's writing. Ignore spelling and handwriting.
- Where a passage is hard to read, credit a point only if the readable words show it.
- If these pages are not answers to this question paper (blank pages, another test, an unrelated document), say so as shown under Output.

# Red-pen marks to plan (code draws them)
For each page, a list of actions:
- ["mark", "<question id>", <marks>, <band>]: that question's marks, once per attempted question id, on the page and band where that answer starts. Use the ids exactly as in the scheme.
- ["tick", <first band>, <last band>]: a large tick over a block of about 4 to 8 lines that earned credit. One tick per such block, none on writing that earned nothing; usually 1 to 3 per answer.
- ["note", <band>, "<comment>"]: a one-line comment of at most 8 words, at the band where that answer ends. Use the scheme's comment for the most important missing or weak point. At most 2 notes per answer, none on a full-marks answer.
- ["analysis", <band>, "Analysis: In this case:", ["<point>", "<point>", "<point>"]]: for a case question where the student did not apply the law to the facts, write this instead of a note, at the band where that answer ends: at most 3 points of about 15 words each, applying the provisions to the facts and naming the parties.
- A drafting answer without clause headings gets the note "Give each clause a heading".
- An unattempted question scores 0 and gets nothing drawn.

# Output
Reply with only this, nothing before or after:
<marks>
{{"answer_sheet": true,
 "q": {{"1": [<marks>, <max>, "<why, at most 30 words>"], ... one entry for every question {qlist}}},
 "remark": ["<overall remark, at most 10 words>", "<optional second line, at most 10 words>"],
 "pages": [{{"p": 1, "a": [["mark", "3", 3.5, 5], ["tick", 5, 12], ["note", 19, "State office use only; no tenancy is created"]]}},
           {{"p": 2, "a": [...]}}]}}
</marks>
Include every page, with an empty list where nothing is drawn. Do not add up the total; the code does.
If these pages are not answers to this question paper, reply with only:
<marks>{{"answer_sheet": false, "reason": "<what the pages are>"}}</marks>
"""


def load_test(folder):
    d = os.path.join(ROOT, "tests", folder)
    with open(os.path.join(d, "scheme.json"), encoding="utf-8") as f:
        scheme = json.load(f)
    with open(os.path.join(d, "question_paper.txt"), encoding="utf-8") as f:
        paper = f.read()
    raw = json.dumps(scheme, sort_keys=True).encode() + paper.encode()
    scheme["_version"] = f"{scheme.get('status', 'scheme')} #{hashlib.sha256(raw).hexdigest()[:8]}"
    return scheme, paper


def system_prompt(scheme, paper):
    qlist = ", ".join(f'"{q["q"]}"' for q in scheme["questions"])
    head = INSTRUCTIONS.format(test=scheme["test"], max=scheme["max"], step=scheme["step"], qlist=qlist,
                               tone=scheme.get("examiner_tone", "fair, a little strict"))
    marking = {k: scheme[k] for k in ("test", "max", "step", "choices", "rules", "questions") if k in scheme}
    return (head + "\n# Question paper\n" + paper.strip() +
            "\n\n# Marking scheme\n" + json.dumps(marking, ensure_ascii=False, indent=1))


def build_params(scheme, paper, workdir, meta):
    content = []
    for p in meta["pages"]:
        img = cv2.imread(os.path.join(workdir, f"view_{p['n']}.png"))
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
        content.append({"type": "text", "text": f"Page {p['n']} (bands 1 to {p['bands']})"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(jpg).decode()}})
    content.append({"type": "text", "text": f"Check this answer sheet: {len(meta['pages'])} pages."})
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "output_config": {"effort": EFFORT},
        "system": [{"type": "text", "text": system_prompt(scheme, paper), "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": content}],
    }


class NotAnswerSheet(Exception):
    pass


def reply_text(message):
    """Text blocks only: thinking blocks come back empty by default."""
    return "".join(getattr(b, "text", "") for b in message.content if getattr(b, "type", "") == "text")


def parse(text):
    m = re.search(r"<marks>\s*(.*?)\s*</marks>", text, re.S)
    body = m.group(1) if m else text
    body = re.sub(r"^```(?:json)?|```$", "", body.strip()).strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON marks record in the reply")
    return json.loads(body[start:end + 1])


def norm_id(s):
    """'Q4A(ii)', '4A.ii', '4aii' -> '4aii'; '1.3' -> '13'; 'Q10' -> '10'."""
    return re.sub(r"[^0-9a-z]", "", str(s).lower()).lstrip("q")


def _short(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0].rstrip(",;:") + "..."


def validate(rec, scheme, meta):
    """Returns a clean marks record for checker.render, plus a list of warnings.
    The total is always computed here, never taken from the model."""
    if rec.get("answer_sheet") is False:
        raise NotAnswerSheet(_short(rec.get("reason", "not an answer sheet for this test"), 200))
    warn = []
    step = float(scheme.get("step", 0.5))
    qmax = {str(q["q"]): float(q["max"]) for q in scheme["questions"]}
    canon = {norm_id(k): k for k in qmax}
    assert len(canon) == len(qmax), "question ids collide after normalising"
    got = {}
    for k, v in (rec.get("q") or {}).items():
        got[canon.get(norm_id(k), str(k))] = v
    q = {}
    for qid, mx in qmax.items():
        v = got.get(qid)
        if not isinstance(v, (list, tuple)) or not v:
            warn.append(f"Q{qid}: no marks returned, recorded as 0")
            q[qid] = [0, mx, "Not attempted"]
            continue
        try:
            val = float(v[0])
        except (TypeError, ValueError):
            warn.append(f"Q{qid}: unreadable marks {v[0]!r}, recorded as 0")
            val = 0.0
        clean = min(max(round(val / step) * step, 0.0), mx)
        if clean != val:
            warn.append(f"Q{qid}: {val:g} adjusted to {clean:g}")
        q[qid] = [clean, mx, _short(v[2] if len(v) > 2 else "", 240)]
    for k in got:
        if k not in qmax:
            warn.append(f"ignored unknown question {k!r}")

    bands = {p["n"]: p["bands"] for p in meta["pages"]}
    clamp = lambda b, n: max(1, min(int(round(float(b))), bands[n]))
    pages, marked = [], set()
    for pg in rec.get("pages") or []:
        try:
            n = int(pg.get("p"))
        except (TypeError, ValueError):
            continue
        if n not in bands:
            warn.append(f"ignored actions for page {n}, which does not exist")
            continue
        acts = []
        for a in pg.get("a") or []:
            try:
                k = a[0]
                if k == "mark":
                    qid = canon.get(norm_id(a[1]), str(a[1]))
                    if qid not in q or qid in marked:
                        continue
                    marked.add(qid)
                    acts.append(["mark", qid, q[qid][0], clamp(a[3], n)])
                elif k == "tick":
                    b1, b2 = sorted((clamp(a[1], n), clamp(a[2], n)))
                    acts.append(["tick", max(b1, b2 - 11), b2])
                elif k == "note":
                    acts.append(["note", clamp(a[1], n), _short(a[2], 70)])
                elif k == "analysis":
                    pts = [_short(x, 130) for x in (a[3] if len(a) > 3 else [])][:3]
                    if pts:
                        acts.append(["analysis", clamp(a[1], n), _short(a[2] or "Analysis: In this case:", 40), pts])
            except (IndexError, TypeError, ValueError):
                warn.append(f"page {n}: skipped malformed action {a!r}"[:160])
        pages.append({"p": n, "a": acts})
    # either/or questions (Q4 or Q4A): the better-scoring alternative counts
    not_counted = {}                      # question id -> label of the alternative that counts
    for ch in scheme.get("choices", []):
        opts, labels = ch["options"], ch.get("labels") or [o[0] for o in ch["options"]]
        sums = [sum(q[i][0] for i in opt) for opt in opts]
        best = max(range(len(opts)), key=lambda j: (sums[j], -j))
        for j, opt in enumerate(opts):
            if j == best:
                continue
            for i in opt:
                not_counted[i] = labels[best]
                if q[i][0] > 0:
                    q[i][2] = _short(f"Not counted ({labels[best]} counts). " + q[i][2], 240)
            if sums[j] > 0:
                warn.append(f"{labels[j]} ({sums[j]:g}) not counted: {labels[best]} ({sums[best]:g}) counts")
    for pg in pages:
        for a in pg["a"]:
            if a[0] == "mark" and a[1] in not_counted:
                a[:] = ["note", a[3], f"Not counted: {not_counted[a[1]]} counts"]
    for qid, v in q.items():
        if v[0] > 0 and qid not in marked and qid not in not_counted:
            warn.append(f"Q{qid}: {v[0]:g} marks counted but not drawn (no start band given)")

    remark = rec.get("remark") or []
    remark = [_short(r, 80) for r in (remark if isinstance(remark, list) else [remark]) if str(r).strip()][:2]
    total = sum(v[0] for k, v in q.items() if k not in not_counted)
    out = {"total": total, "max": scheme["max"], "remark": remark or ["Checked"], "q": q, "pages": pages}
    if not_counted:
        out["not_counted"] = [i for i in not_counted if q[i][0] > 0]
    return out, warn
