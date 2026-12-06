"""Sending email over SMTP (OTP codes and the welcome message)."""

from __future__ import annotations

import asyncio
import html
import smtplib
import ssl
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import formataddr

OTP_HEADINGS = {
    "signup": ("Verify your email", "Use this code to verify your email address and finish creating your account."),
    "login": ("Your login code", "Use this code to finish logging in."),
    "reset": ("Reset your password", "Use this code to reset your password."),
}


class Mailer:
    """SMTP sender. `configured` is False until SMTP_HOST (and a from-address) are set."""

    def __init__(self, settings) -> None:
        self.host = settings.smtp_host
        self.port = settings.smtp_port
        self.username = settings.smtp_username
        self.password = settings.smtp_password
        self.security = (settings.smtp_security or "starttls").lower()
        self.from_addr = settings.smtp_from or settings.smtp_username
        self.app_name = settings.app_name

    @property
    def configured(self) -> bool:
        return bool(self.host and self.from_addr)

    def send_sync(self, to: str, subject: str, text: str, html_body: str | None = None) -> None:
        msg = EmailMessage()
        msg["From"] = formataddr((self.app_name, self.from_addr))
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(text)
        if html_body:
            msg.add_alternative(html_body, subtype="html")

        context = ssl.create_default_context()
        if self.security == "ssl":
            server: smtplib.SMTP = smtplib.SMTP_SSL(self.host, self.port, timeout=20, context=context)
        else:
            server = smtplib.SMTP(self.host, self.port, timeout=20)
            server.ehlo()
            if self.security == "starttls":
                server.starttls(context=context)
                server.ehlo()
        try:
            if self.username:
                server.login(self.username, self.password)
            server.send_message(msg)
        finally:
            try:
                server.quit()
            except Exception:
                pass

    async def send(self, to: str, subject: str, text: str, html_body: str | None = None) -> None:
        await asyncio.to_thread(self.send_sync, to, subject, text, html_body)


# ------------------------------------------------------------------ templates
def otp_email(app_name: str, purpose: str, otp: str, ttl_seconds: int) -> tuple[str, str, str]:
    """(subject, plain text, html) for a verification code."""
    heading, intro = OTP_HEADINGS.get(purpose, OTP_HEADINGS["login"])
    subject = f"{otp} is your {app_name} code"
    text = (
        f"{heading}\n\n{intro}\n\nYour code: {otp}\n\n"
        f"It expires in {ttl_seconds} seconds. If you did not request it, you can ignore this email."
    )
    boxes = "".join(
        f'<span style="display:inline-block;width:38px;height:46px;line-height:46px;margin:0 3px;'
        f'border:1px solid #c7d2fe;border-radius:8px;background:#eef2ff;font-size:24px;font-weight:700;'
        f'color:#3730a3;text-align:center">{d}</span>'
        for d in otp
    )
    html_body = (
        f'<div style="font-family:Segoe UI,Arial,sans-serif;max-width:480px;margin:auto;padding:24px">'
        f'<h2 style="margin:0 0 8px;color:#111827">{html.escape(heading)}</h2>'
        f'<p style="color:#4b5563">{html.escape(intro)}</p>'
        f'<p style="margin:24px 0">{boxes}</p>'
        f'<p style="color:#b91c1c;font-weight:600">This code expires in {ttl_seconds} seconds.</p>'
        f'<p style="color:#6b7280;font-size:13px">If you did not request this, you can ignore this email.</p>'
        f'<p style="color:#9ca3af;font-size:12px">{html.escape(app_name)}</p></div>'
    )
    return subject, text, html_body


def welcome_email(app_name: str, username: str) -> tuple[str, str, str]:
    when = datetime.now(timezone.utc).strftime("%d %B %Y, %H:%M UTC")
    subject = f"Welcome back to {app_name}, {username}!"
    text = (
        f"Hi {username},\n\nWelcome back to {app_name}! You just logged in on {when}.\n\n"
        "If this was not you, please reset your password right away.\n"
    )
    html_body = (
        f'<div style="font-family:Segoe UI,Arial,sans-serif;max-width:480px;margin:auto;padding:24px">'
        f'<h2 style="margin:0 0 8px;color:#111827">Welcome back, {html.escape(username)}! 👋</h2>'
        f'<p style="color:#4b5563">You just logged in to <strong>{html.escape(app_name)}</strong> on {when}.</p>'
        f'<p style="color:#6b7280;font-size:13px">If this was not you, please reset your password right away.</p></div>'
    )
    return subject, text, html_body


def password_changed_email(app_name: str, username: str) -> tuple[str, str, str]:
    subject = f"Your {app_name} password was changed"
    text = (
        f"Hi {username},\n\nYour {app_name} password was just changed and you were logged out everywhere.\n"
        "If this was not you, reset your password again immediately.\n"
    )
    html_body = (
        f'<div style="font-family:Segoe UI,Arial,sans-serif;max-width:480px;margin:auto;padding:24px">'
        f'<h2 style="color:#111827">Password changed</h2>'
        f'<p style="color:#4b5563">Hi {html.escape(username)}, your password was just changed and all your sessions were ended.</p>'
        f'<p style="color:#b91c1c">If this was not you, reset your password again immediately.</p></div>'
    )
    return subject, text, html_body
