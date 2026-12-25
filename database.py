import os
from datetime import datetime
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./krikbuzz.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(128), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    predictions = relationship("Prediction", back_populates="user")
    messages = relationship("ChatMessage", back_populates="user")


class Match(Base):
    __tablename__ = "matches"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(160), nullable=False)
    team_batting = Column(String(64), nullable=False)
    team_bowling = Column(String(64), nullable=False)
    overs_limit = Column(Integer, default=20, nullable=False)
    target_runs = Column(Integer, nullable=True)
    status = Column(String(32), default="live", nullable=False)
    runs = Column(Integer, default=0, nullable=False)
    wickets = Column(Integer, default=0, nullable=False)
    balls_bowled = Column(Integer, default=0, nullable=False)
    current_over = Column(Integer, default=1, nullable=False)
    win_prob_batting = Column(Integer, default=50, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    balls = relationship("Ball", back_populates="match", order_by="Ball.seq")
    predictions = relationship("Prediction", back_populates="match")
    messages = relationship("ChatMessage", back_populates="match")


class Ball(Base):
    __tablename__ = "balls"

    id = Column(Integer, primary_key=True, index=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False, index=True)
    seq = Column(Integer, nullable=False)
    over_number = Column(Integer, nullable=False)
    ball_in_over = Column(Integer, nullable=False)
    event_type = Column(String(24), nullable=False)  # 0,1,2,3,4,6,W,WD,NB
    runs_added = Column(Integer, default=0, nullable=False)
    is_wicket = Column(Boolean, default=False, nullable=False)
    is_legal_delivery = Column(Boolean, default=True, nullable=False)
    striker = Column(String(64), default="Batter", nullable=False)
    bowler = Column(String(64), default="Bowler", nullable=False)
    commentary = Column(Text, nullable=False)
    win_prob_batting = Column(Integer, default=50, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    match = relationship("Match", back_populates="balls")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    over_number = Column(Integer, nullable=False)
    choice = Column(String(64), nullable=False)
    points_delta = Column(Integer, default=0, nullable=False)
    settled = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    match = relationship("Match", back_populates="predictions")
    user = relationship("User", back_populates="predictions")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    username = Column(String(64), nullable=False)
    content = Column(Text, nullable=False)
    flagged = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    match = relationship("Match", back_populates="messages")
    user = relationship("User", back_populates="messages")


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()