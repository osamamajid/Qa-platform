import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode()[:72], bcrypt.gensalt(rounds=12)).decode()


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode()[:72], hashed.encode())
    except ValueError:
        return False


def create_access_token(user_id: int, role: str, secret: str, minutes: int, token_version: int = 0) -> tuple[str, str, int]:
    jti = uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    token = jwt.encode({"sub": str(user_id), "role": role, "jti": jti, "iat": int(now.timestamp()), "tv": token_version,
                        "exp": now + timedelta(minutes=minutes)}, secret, algorithm="HS256")
    return token, jti, minutes * 60


def decode_token(token: str, secret: str) -> dict | None:
    try:
        return jwt.decode(token, secret, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def new_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def new_reset_token() -> tuple[str, str]:
    t = secrets.token_urlsafe(32)
    return t, hashlib.sha256(t.encode()).hexdigest()


def hash_reset_token(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()
