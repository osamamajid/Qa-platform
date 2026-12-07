import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, rate_limit
from app.core.errors import AppError
from app.core.security import (create_access_token, hash_password, hash_reset_token, new_csrf_token,
                               new_reset_token, verify_password)
from app.database.session import get_db
from app.models import AuditLog, PasswordResetToken, RevokedToken, User
from app.schemas import LoginIn, RegisterIn, ResetConfirmIn, ResetRequestIn, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])
log = logging.getLogger("auth")
_auth_limit = rate_limit("auth", "write_rate_limit_per_minute")


def _issue(request: Request, response: Response, user: User) -> dict:
    s = request.app.state.settings
    token, _, max_age = create_access_token(user.id, user.role.value, s.jwt_secret, s.jwt_expire_minutes,
                                            user.token_version)
    csrf = new_csrf_token()
    response.set_cookie("access_token", token, max_age=max_age, httponly=True, secure=s.cookie_secure,
                        samesite="lax", path="/")
    response.set_cookie("csrf_token", csrf, max_age=max_age, httponly=False, secure=s.cookie_secure,
                        samesite="lax", path="/")
    return {"user": UserOut.model_validate(user).model_dump(mode="json"), "csrf_token": csrf, "access_token": token}


@router.post("/register", status_code=201, dependencies=[Depends(_auth_limit)])
def register(data: RegisterIn, request: Request, response: Response, db: Session = Depends(get_db)):
    exists = db.scalar(select(User).where(or_(func.lower(User.username) == data.username.lower(),
                                              func.lower(User.email) == data.email.lower())))
    if exists:
        raise AppError("conflict", "Username or email already registered", 409)
    u = User(username=data.username, email=data.email.lower(), password_hash=hash_password(data.password))
    db.add(u)
    db.flush()
    db.add(AuditLog(user_id=u.id, action="user.register"))
    return {"user": UserOut.model_validate(u).model_dump(mode="json")}


@router.post("/login", dependencies=[Depends(_auth_limit)])
def login(data: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    st = request.app.state
    fail_key = f"login_fail:{data.username.strip().lower()}"
    try:
        if int(st.redis.get(fail_key) or 0) >= st.settings.login_max_failures:
            raise AppError("rate_limited", "Too many failed logins for this account; try again in 15 minutes", 429)
    except AppError:
        raise
    except Exception:
        pass
    ident = data.username.strip().lower()
    u = db.scalar(select(User).where(or_(func.lower(User.username) == ident, func.lower(User.email) == ident)))
    if not u or not verify_password(data.password, u.password_hash) or not u.is_active:
        try:
            st.redis.incr(fail_key)
            st.redis.expire(fail_key, 15 * 60)
        except Exception:
            pass
        raise AppError("invalid_credentials", "Wrong username or password", 401)
    try:
        st.redis.delete(fail_key)
    except Exception:
        pass
    db.add(AuditLog(user_id=u.id, action="user.login"))
    return _issue(request, response, u)


@router.post("/logout")
def logout(request: Request, response: Response, db: Session = Depends(get_db),
           user: User = Depends(get_current_user)):
    claims = request.state.token_claims
    db.merge(RevokedToken(jti=claims["jti"], expires_at=datetime.fromtimestamp(claims["exp"], timezone.utc)))
    db.execute(RevokedToken.__table__.delete().where(RevokedToken.expires_at < datetime.now(timezone.utc)))
    response.delete_cookie("access_token", path="/")
    response.delete_cookie("csrf_token", path="/")
    return {"ok": True}


@router.post("/password-reset/request", status_code=202, dependencies=[Depends(_auth_limit)])
def reset_request(data: ResetRequestIn, request: Request, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(func.lower(User.email) == data.email.lower()))
    if u:
        token, h = new_reset_token()
        db.add(PasswordResetToken(user_id=u.id, token_hash=h,
                                  expires_at=datetime.now(timezone.utc) + timedelta(minutes=30)))
        s = request.app.state.settings
        if s.smtp_host:
            _send_reset_email(s, u.email, token)
        elif s.environment != "production":
            request.app.state.last_reset_token = token   # development only
            log.warning("DEV ONLY (no SMTP): reset link %s/reset-password?token=%s", s.public_url, token)
        else:
            log.error("password reset requested but SMTP_HOST is not configured; no email sent")
    return {"ok": True}  # same answer whether or not the email exists


@router.post("/password-reset/confirm")
def reset_confirm(data: ResetConfirmIn, db: Session = Depends(get_db)):
    t = db.scalar(select(PasswordResetToken).where(PasswordResetToken.token_hash == hash_reset_token(data.token)))
    if not t or t.used or t.expires_at < datetime.now(timezone.utc):
        raise AppError("invalid_token", "Reset link is invalid or expired", 400)
    RegisterIn.strong(data.new_password)
    u = db.get(User, t.user_id)
    u.password_hash = hash_password(data.new_password)
    u.tokens_valid_after = datetime.now(timezone.utc)
    u.token_version += 1  # every token issued before this reset stops working
    for other in db.scalars(select(PasswordResetToken).where(PasswordResetToken.user_id == u.id)):
        other.used = True
    db.add(AuditLog(user_id=u.id, action="user.password_reset"))
    return {"ok": True}


def _send_reset_email(s, to: str, token: str) -> None:
    import smtplib
    from email.message import EmailMessage
    msg = EmailMessage()
    msg["Subject"] = "استعادة كلمة المرور / Password reset"
    msg["From"], msg["To"] = s.smtp_from, to
    msg.set_content(f"لتعيين كلمة مرور جديدة افتح الرابط (صالح 30 دقيقة):\n"
                    f"{s.public_url}/reset-password?token={token}\n\n"
                    "If you did not ask for this, ignore this email.")
    try:
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=10) as smtp:
            smtp.starttls()
            if s.smtp_user:
                smtp.login(s.smtp_user, s.smtp_password or "")
            smtp.send_message(msg)
    except Exception:
        log.exception("failed to send password reset email")
