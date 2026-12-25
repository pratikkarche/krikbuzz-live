import json
import os
import re
from typing import Any, Dict, List, Optional

try:
    from google import genai
except Exception:  # pragma: no cover
    genai = None

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_client = None
if genai is not None and GEMINI_API_KEY:
    try:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception:  # pragma: no cover
        _client = None

BLOCKED_PATTERNS = [
    r"\b(idiot|stupid|moron|dumb|shut up|trash|scam)\b",
    r"\b(kill yourself|kys)\b",
    r"https?://\S+|www\.\S+",
]


def _fallback_commentary(context: Dict[str, Any]) -> str:
    ev = str(context.get("event_type", "0"))
    striker = context.get("striker", "Batter")
    bowler = context.get("bowler", "Bowler")
    over = context.get("over_number", 1)
    ball = context.get("ball_in_over", 1)
    runs = context.get("runs", 0)
    wickets = context.get("wickets", 0)

    if ev == "6":
        return f"Massive hit! {striker} launches {bowler} deep into the stands at {over}.{ball} ({runs}/{wickets})."
    if ev == "4":
        return f"Cracked to the fence! {striker} threads the gap off {bowler} ({runs}/{wickets})."
    if ev == "W":
        return f"Big breakthrough! {bowler} removes {striker} at {over}.{ball} ({runs}/{wickets})."
    if ev == "WD":
        return f"Wide called—extra run added for the batting side ({runs}/{wickets})."
    if ev == "NB":
        return f"No-ball! Free hit coming up after {bowler} oversteps ({runs}/{wickets})."
    if ev in ("1", "2", "3"):
        return f"Sharp running between the wickets: {ev} taken off {bowler} ({runs}/{wickets})."
    return f"Dot ball. {bowler} keeps {striker} honest at {over}.{ball} ({runs}/{wickets})."


def generate_commentary(context: Dict[str, Any]) -> str:
    if _client is None:
        return _fallback_commentary(context)

    prompt = (
        "Write ONE punchy, realistic cricket ball-by-ball commentary line (max 24 words). "
        "No markdown, no emojis, no hype clichés.\n"
        f"Context: {json.dumps(context)}"
    )
    try:
        resp = _client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = (resp.text or "").strip().splitlines()[0].strip()
        return text[:220] if text else _fallback_commentary(context)
    except Exception:
        return _fallback_commentary(context)


def moderate_chat_message(text: str) -> Dict[str, Any]:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return {"allowed": False, "flagged": True, "reason": "Empty message", "cleaned": ""}

    lowered = cleaned.lower()
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, lowered):
            return {
                "allowed": False,
                "flagged": True,
                "reason": "Message blocked by chat moderation (links/abusive language).",
                "cleaned": cleaned,
            }

    if _client is None:
        return {"allowed": True, "flagged": False, "reason": "ok", "cleaned": cleaned}

    prompt = (
        "Moderate this live cricket fan chat message. Reply ONLY with JSON: "
        '{"allowed": true/false, "reason": "short"}. Block hate speech, slurs, spam, threats.\n'
        f"Message: {cleaned}"
    )
    try:
        resp = _client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        raw = (resp.text or "").strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            allowed = bool(parsed.get("allowed", True))
            return {
                "allowed": allowed,
                "flagged": not allowed,
                "reason": str(parsed.get("reason", "ok")),
                "cleaned": cleaned,
            }
    except Exception:
        pass

    return {"allowed": True, "flagged": False, "reason": "ok", "cleaned": cleaned}


def answer_match_question(
    question: str,
    match_summary: Dict[str, Any],
    recent_balls: List[Dict[str, Any]],
) -> Dict[str, Any]:
    q = (question or "").strip()
    if not q:
        return {"answer": "Ask a question about the current score, required rate, or recent balls.", "grounded": True}

    runs = match_summary.get("runs", 0)
    wickets = match_summary.get("wickets", 0)
    balls_bowled = match_summary.get("balls_bowled", 0)
    overs_limit = match_summary.get("overs_limit", 20)
    target = match_summary.get("target_runs")
    win_prob = match_summary.get("win_prob_batting", 50)
    batting = match_summary.get("team_batting", "Batting XI")
    bowling = match_summary.get("team_bowling", "Bowling XI")

    balls_left = max(0, overs_limit * 6 - balls_bowled)
    crr = round((runs * 6) / balls_bowled, 2) if balls_bowled > 0 else 0.0
    rrr_text = ""
    if target is not None:
        need = max(0, target - runs)
        rrr = round((need * 6) / balls_left, 2) if balls_left > 0 else 0.0
        rrr_text = f" Need {need} off {balls_left} balls (RRR {rrr})."

    fallback = (
        f"{batting} are {runs}/{wickets} in {balls_bowled // 6}.{balls_bowled % 6} "
        f"vs {bowling} (CRR {crr}, win prob {win_prob}%).{rrr_text}"
    )

    if _client is None:
        return {"answer": fallback, "grounded": True}

    payload = {
        "question": q,
        "match": match_summary,
        "crr": crr,
        "balls_remaining": balls_left,
        "recent_balls": recent_balls[-8:],
    }
    prompt = (
        "Answer the user's cricket question using ONLY the provided match state and recent balls. "
        "If something is not in the data, say you don't have that stat. Keep it under 60 words.\n"
        f"Data: {json.dumps(payload)}"
    )
    try:
        resp = _client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        ans = (resp.text or "").strip()
        return {"answer": ans or fallback, "grounded": True}
    except Exception:
        return {"answer": fallback, "grounded": True}