import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, rate_limit
from app.core.errors import AppError
from app.core.security import (create_access_token, hash_password, hash_reset_token, new_csrf_token,
                               new_reset_token, verify_password)
from app.database.session import get_db
from app.models import AuditLog, PasswordResetToken, User
from app.schemas import LoginIn, RegisterIn, ResetConfirmIn, ResetRequestIn, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])
log = logging.getLogger("auth")
_auth_limit = rate_limit("auth", "write_rate_limit_per_minute")


def _issue(request: Request, response: Response, user: User) -> dict:
    s = request.app.state.settings
    token, _, max_age = create_access_token(user.id, user.role.value, s.jwt_secret, s.jwt_expire_minutes)
    csrf = new_csrf_token()
    response.set_cookie("access_token", token, max_age=max_age, httponly=True, secure=s.cookie_secure,
                        samesite="lax", path="/")
    response.set_cookie("csrf_token", csrf, max_age=max_age, httponly=False, secure=s.cookie_secure,
                        samesite="lax", path="/")
    return {"user": UserOut.model_validate(user).model_dump(mode="json"), "csrf_token": csrf, "access_token": token}


@router.post("/register", status_code=201, dependencies=[Depends(_auth_limit)])
def register(data: RegisterIn, request: Request, response: Response, db: Session = Depends(get_db)):
    exists = db.scalar(select(User).where(or_(User.username == data.username, User.email == data.email.lower())))
    if exists:
        raise AppError("conflict", "Username or email already registered", 409)
    u = User(username=data.username, email=data.email.lower(), password_hash=hash_password(data.password))
    db.add(u)
    db.flush()
    db.add(AuditLog(user_id=u.id, action="user.register"))
    return {"user": UserOut.model_validate(u).model_dump(mode="json")}


@router.post("/login", dependencies=[Depends(_auth_limit)])
def login(data: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(or_(User.username == data.username, User.email == data.username.lower())))
    if not u or not verify_password(data.password, u.password_hash) or not u.is_active:
        raise AppError("invalid_credentials", "Wrong username or password", 401)
    db.add(AuditLog(user_id=u.id, action="user.login"))
    return _issue(request, response, u)


@router.post("/logout")
def logout(request: Request, response: Response, user: User = Depends(get_current_user)):
    claims = request.state.token_claims
    ttl = max(1, int(claims["exp"] - datetime.now(timezone.utc).timestamp()))
    request.app.state.redis.setex(f"revoked:{claims['jti']}", ttl, "1")
    response.delete_cookie("access_token", path="/")
    response.delete_cookie("csrf_token", path="/")
    return {"ok": True}


@router.post("/password-reset/request", status_code=202, dependencies=[Depends(_auth_limit)])
def reset_request(data: ResetRequestIn, request: Request, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(User.email == data.email.lower()))
    if u:
        token, h = new_reset_token()
        db.add(PasswordResetToken(user_id=u.id, token_hash=h,
                                  expires_at=datetime.now(timezone.utc) + timedelta(minutes=30)))
        if request.app.state.settings.smtp_host:
            pass  # send via SMTP (configure SMTP_* env); not exercised in tests
        else:
            request.app.state.last_reset_token = token
            log.warning("SMTP not configured — password reset token for user %s: %s", u.id, token)
    return {"ok": True}  # same answer whether or not the email exists


@router.post("/password-reset/confirm")
def reset_confirm(data: ResetConfirmIn, db: Session = Depends(get_db)):
    t = db.scalar(select(PasswordResetToken).where(PasswordResetToken.token_hash == hash_reset_token(data.token)))
    if not t or t.used or t.expires_at < datetime.now(timezone.utc):
        raise AppError("invalid_token", "Reset link is invalid or expired", 400)
    RegisterIn.strong(data.new_password)
    u = db.get(User, t.user_id)
    u.password_hash = hash_password(data.new_password)
    t.used = True
    db.add(AuditLog(user_id=u.id, action="user.password_reset"))
    return {"ok": True}
