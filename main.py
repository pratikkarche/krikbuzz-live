import asyncio
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import jwt
from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from ai_service import answer_match_question, generate_commentary, moderate_chat_message
from database import Ball, ChatMessage, Match, Prediction, User, get_db, init_db

JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-change-me-in-prod")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 72

password_hash = PasswordHash.recommended()
bearer_scheme = HTTPBearer(auto_error=False)

app = FastAPI(title="Krikbuzz Live", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

DEMO_SCRIPT = [
    ("0", 0, False, True, "S. Gill", "J. Bumrah"),
    ("4", 4, False, True, "S. Gill", "J. Bumrah"),
    ("1", 1, False, True, "V. Kohli", "J. Bumrah"),
    ("W", 0, True, True, "S. Gill", "J. Bumrah"),
    ("0", 0, False, True, "R. Sharma", "J. Bumrah"),
    ("6", 6, False, True, "V. Kohli", "J. Bumrah"),
    ("WD", 1, False, False, "V. Kohli", "M. Siraj"),
    ("2", 2, False, True, "V. Kohli", "M. Siraj"),
    ("4", 4, False, True, "R. Sharma", "M. Siraj"),
    ("1", 1, False, True, "R. Sharma", "M. Siraj"),
    ("NB", 1, False, False, "V. Kohli", "M. Siraj"),
    ("6", 6, False, True, "V. Kohli", "M. Siraj"),
]


class ConnectionManager:
    def __init__(self) -> None:
        self.rooms: Dict[int, Set[WebSocket]] = defaultdict(set)

    async def connect(self, match_id: int, ws: WebSocket) -> None:
        await ws.accept()
        self.rooms[match_id].add(ws)

    def disconnect(self, match_id: int, ws: WebSocket) -> None:
        self.rooms[match_id].discard(ws)

    async def broadcast(self, match_id: int, payload: Dict[str, Any]) -> None:
        sockets = list(self.rooms.get(match_id, set()))
        dead: List[WebSocket] = []
        for ws in sockets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.rooms[match_id].discard(ws)


manager = ConnectionManager()
chat_rate_buckets: Dict[int, deque] = defaultdict(deque)
sim_tasks: Dict[int, asyncio.Task] = {}


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    email: str = Field(..., min_length=5, max_length=128)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class CreateMatchRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=160)
    team_batting: str = Field(..., min_length=2, max_length=64)
    team_bowling: str = Field(..., min_length=2, max_length=64)
    overs_limit: int = Field(20, ge=1, le=50)
    target_runs: Optional[int] = Field(None, ge=1, le=999)


class BallEventRequest(BaseModel):
    event_type: str = Field(..., pattern="^(0|1|2|3|4|6|W|WD|NB)$")
    striker: str = Field("Batter", max_length=64)
    bowler: str = Field("Bowler", max_length=64)


class PredictionRequest(BaseModel):
    over_number: int = Field(..., ge=1, le=50)
    choice: str = Field(..., min_length=1, max_length=64)


class ChatRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=400)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=300)


class SimControlRequest(BaseModel):
    action: str = Field(..., pattern="^(start|pause|reset)$")
    interval_sec: float = Field(3.0, ge=1.0, le=15.0)


def create_access_token(user_id: int, username: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    return jwt.encode({"sub": str(user_id), "username": username, "exp": exp}, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if not creds:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    try:
        payload = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = int(payload["sub"])
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    return user


def compute_win_prob(match: Match) -> int:
    prob = 50 + (match.runs // 18) - (match.wickets * 7)
    if match.target_runs:
        balls_left = max(1, match.overs_limit * 6 - match.balls_bowled)
        need = match.target_runs - match.runs
        rrr = (need * 6) / balls_left
        prob = int(round(85 - (rrr - 6.0) * 6 - match.wickets * 4))
    return max(5, min(95, prob))


def serialize_match(match: Match) -> Dict[str, Any]:
    overs_str = f"{match.balls_bowled // 6}.{match.balls_bowled % 6}"
    return {
        "id": match.id,
        "title": match.title,
        "team_batting": match.team_batting,
        "team_bowling": match.team_bowling,
        "overs_limit": match.overs_limit,
        "target_runs": match.target_runs,
        "status": match.status,
        "runs": match.runs,
        "wickets": match.wickets,
        "balls_bowled": match.balls_bowled,
        "overs_display": overs_str,
        "current_over": match.current_over,
        "win_prob_batting": match.win_prob_batting,
        "sim_running": match.id in sim_tasks and not sim_tasks[match.id].done(),
    }


def serialize_ball(ball: Ball) -> Dict[str, Any]:
    return {
        "id": ball.id,
        "match_id": ball.match_id,
        "seq": ball.seq,
        "over_number": ball.over_number,
        "ball_in_over": ball.ball_in_over,
        "event_type": ball.event_type,
        "runs_added": ball.runs_added,
        "is_wicket": ball.is_wicket,
        "is_legal_delivery": ball.is_legal_delivery,
        "striker": ball.striker,
        "bowler": ball.bowler,
        "commentary": ball.commentary,
        "win_prob_batting": ball.win_prob_batting,
        "created_at": ball.created_at.isoformat(),
    }


def apply_ball_event(db: Session, match: Match, event_type: str, striker: str, bowler: str) -> Ball:
    is_legal = event_type not in ("WD", "NB")
    is_wicket = event_type == "W"
    if event_type in ("0", "W"):
        runs_added = 0
    elif event_type in ("WD", "NB"):
        runs_added = 1
    else:
        runs_added = int(event_type)

    next_seq = (db.query(Ball).filter(Ball.match_id == match.id).count()) + 1
    legal_before = match.balls_bowled
    over_number = (legal_before // 6) + 1
    ball_in_over = (legal_before % 6) + 1 if is_legal else max(1, (legal_before % 6))

    match.runs += runs_added
    if is_wicket:
        match.wickets = min(10, match.wickets + 1)
    if is_legal:
        match.balls_bowled += 1
    match.current_over = (match.balls_bowled // 6) + 1
    match.win_prob_batting = compute_win_prob(match)

    if match.wickets >= 10 or match.balls_bowled >= match.overs_limit * 6:
        match.status = "completed"
    if match.target_runs and match.runs >= match.target_runs:
        match.status = "completed"

    commentary = generate_commentary(
        {
            "event_type": event_type,
            "runs_added": runs_added,
            "striker": striker,
            "bowler": bowler,
            "over_number": over_number,
            "ball_in_over": ball_in_over,
            "runs": match.runs,
            "wickets": match.wickets,
            "team_batting": match.team_batting,
            "team_bowling": match.team_bowling,
        }
    )

    ball = Ball(
        match_id=match.id,
        seq=next_seq,
        over_number=over_number,
        ball_in_over=ball_in_over,
        event_type=event_type,
        runs_added=runs_added,
        is_wicket=is_wicket,
        is_legal_delivery=is_legal,
        striker=striker,
        bowler=bowler,
        commentary=commentary,
        win_prob_batting=match.win_prob_batting,
    )
    db.add(ball)

    # Settle predictions for completed overs
    completed_overs = match.balls_bowled // 6
    if completed_overs >= 1:
        pending = (
            db.query(Prediction)
            .filter(
                Prediction.match_id == match.id,
                Prediction.settled == False,  # noqa: E712
                Prediction.over_number <= completed_overs,
            )
            .all()
        )
        for pred in pending:
            over_balls = [b for b in match.balls if b.over_number == pred.over_number]
            over_runs = sum(b.runs_added for b in over_balls)
            over_wkts = sum(1 for b in over_balls if b.is_wicket)
            choice_l = pred.choice.lower()
            won = (
                ("wicket" in choice_l and over_wkts > 0)
                or ("10+" in choice_l and over_runs >= 10)
                or ("boundary" in choice_l and any(b.event_type in ("4", "6") for b in over_balls))
                or ("tight" in choice_l and over_runs <= 6)
            )
            pred.points_delta = 25 if won else -10
            pred.settled = True

    db.commit()
    db.refresh(ball)
    db.refresh(match)
    return ball


async def _run_demo_loop(match_id: int, interval_sec: float) -> None:
    idx = 0
    try:
        while True:
            await asyncio.sleep(interval_sec)
            from database import SessionLocal

            db = SessionLocal()
            try:
                match = db.query(Match).filter(Match.id == match_id).first()
                if not match or match.status != "live":
                    break
                ev, _, _, _, striker, bowler = DEMO_SCRIPT[idx % len(DEMO_SCRIPT)]
                idx += 1
                ball = apply_ball_event(db, match, ev, striker, bowler)
                payload = {
                    "type": "ball",
                    "match": serialize_match(match),
                    "ball": serialize_ball(ball),
                }
            finally:
                db.close()
            await manager.broadcast(match_id, payload)
    except asyncio.CancelledError:
        pass


def seed_default_match(db: Session) -> Match:
    existing = db.query(Match).order_by(Match.id.asc()).first()
    if existing:
        return existing
    match = Match(
        title="India AI Open Exhibition T20",
        team_batting="IND XI",
        team_bowling="AUS XI",
        overs_limit=20,
        target_runs=186,
        status="live",
        runs=42,
        wickets=1,
        balls_bowled=30,
        current_over=6,
        win_prob_batting=58,
    )
    db.add(match)
    db.commit()
    db.refresh(match)
    seed_ball = Ball(
        match_id=match.id,
        seq=1,
        over_number=5,
        ball_in_over=6,
        event_type="4",
        runs_added=4,
        is_wicket=False,
        is_legal_delivery=True,
        striker="V. Kohli",
        bowler="M. Starc",
        commentary="Whipped through midwicket to close out the powerplay.",
        win_prob_batting=58,
    )
    db.add(seed_ball)
    db.commit()
    return match


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    from database import SessionLocal

    db = SessionLocal()
    try:
        m = seed_default_match(db)
        if m.id not in sim_tasks or sim_tasks[m.id].done():
            sim_tasks[m.id] = asyncio.create_task(_run_demo_loop(m.id, 3.5))
    finally:
        db.close()


@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "krikbuzz-live"}


@app.post("/api/auth/register", status