"""Auth, CSRF, role checks and rate limiting as FastAPI dependencies."""
import hmac
import time

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.core.security import decode_token
from app.database.session import get_db
from app.models import RevokedToken, Role, User

UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}


def _token(request: Request) -> tuple[str | None, bool]:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:], False
    return request.cookies.get("access_token"), True


def get_current_user_optional(request: Request, db: Session = Depends(get_db)) -> User | None:
    return _resolve(request, db, check_csrf=True)


def _resolve(request: Request, db: Session, check_csrf: bool) -> User | None:
    token, from_cookie = _token(request)
    if not token:
        return None
    st = request.app.state
    claims = decode_token(token, st.settings.jwt_secret)
    if not claims or db.get(RevokedToken, claims["jti"]):
        return None
    if check_csrf and from_cookie and request.method in UNSAFE:
        sent, cookie = request.headers.get("X-CSRF-Token", ""), request.cookies.get("csrf_token", "")
        if not sent or not cookie or not hmac.compare_digest(sent, cookie):
            raise AppError("csrf_failed", "Missing or invalid CSRF token", 403)
    user = db.get(User, int(claims["sub"]))
    if not user or not user.is_active:
        return None
    if claims.get("tv", 0) != user.token_version:
        return None  # issued before a password reset
    request.state.token_claims = claims
    return user


def get_current_user(user: User | None = Depends(get_current_user_optional)) -> User:
    if user is None:
        raise AppError("unauthorized", "Authentication required", 401)
    return user


def require_role(*roles: Role):
    def dep(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise AppError("forbidden", "Insufficient permissions", 403)
        return user
    return dep


def is_staff(user: User | None) -> bool:
    return bool(user and user.role in (Role.moderator, Role.admin))


def enforce_rate(request: Request, db: Session, bucket: str, limit: int) -> None:
    st = request.app.state
    user = _resolve(request, db, check_csrf=False)
    who = f"u{user.id}" if user else f"ip{request.client.host if request.client else 'unknown'}"
    key = f"rl:{bucket}:{who}:{int(time.time() // 60)}"
    try:
        n = st.redis.incr(key)
        if n == 1:
            st.redis.expire(key, 61)
    except Exception:
        return
    if n > limit:
        raise AppError("rate_limited", "Too many requests, try again in a minute", 429)


def rate_limit(bucket: str, setting: str):
    """Fixed one-minute window per user (or client IP for guests), stored in Redis."""
    def dep(request: Request, db: Session = Depends(get_db)):
        st = request.app.state
        user = _resolve(request, db, check_csrf=False)
        limit = getattr(st.settings, setting)
        who = f"u{user.id}" if user else f"ip{request.client.host if request.client else 'unknown'}"
        key = f"rl:{bucket}:{who}:{int(time.time() // 60)}"
        try:
            n = st.redis.incr(key)
            if n == 1:
                st.redis.expire(key, 61)
        except Exception:
            return  # fail open if Redis is down; logged by health check
        if n > limit:
            raise AppError("rate_limited", "Too many requests, try again in a minute", 429)
    return dep
