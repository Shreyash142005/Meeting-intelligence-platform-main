"""The real Mailer talking to a real (local) SMTP server."""

from __future__ import annotations

import email
import email.policy
import socket

import pytest

aiosmtpd = pytest.importorskip("aiosmtpd")
from aiosmtpd.controller import Controller  # noqa: E402

from app.config import Settings  # noqa: E402
from app.lib.mailer import Mailer, otp_email, welcome_email  # noqa: E402


class Inbox:
    def __init__(self):
        self.messages = []

    async def handle_DATA(self, server, session, envelope):
        self.messages.append((envelope.mail_from, envelope.rcpt_tos, envelope.content))
        return "250 OK"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def smtp_server():
    inbox, port = Inbox(), free_port()
    controller = Controller(inbox, hostname="127.0.0.1", port=port)
    controller.start()
    yield inbox, port
    controller.stop()


def make_mailer(port, **kw):
    s = Settings(huggingface_token="", google_api_key="", audio_storage_path=".", max_upload_bytes=1,
                 low_confidence_threshold=0.5, whisper_model_size="small", allowed_origins=[],
                 smtp_host="127.0.0.1", smtp_port=port, smtp_security="none",
                 smtp_from="noreply@meeting.test", app_name="Meeting Intelligence", **kw)
    return Mailer(s)


def parse(raw: bytes):
    return email.message_from_bytes(raw, policy=email.policy.default)


async def test_otp_email_is_delivered_with_text_and_html_parts(smtp_server):
    inbox, port = smtp_server
    mailer = make_mailer(port)
    assert mailer.configured
    subject, text, html = otp_email("Meeting Intelligence", "login", "658907", 30)
    await mailer.send("priya@example.com", subject, text, html)

    sender, recipients, raw = inbox.messages[0]
    msg = parse(raw)
    assert sender == "noreply@meeting.test" and recipients == ["priya@example.com"]
    assert msg["Subject"] == "658907 is your Meeting Intelligence code"
    assert "Meeting Intelligence" in msg["From"] and "noreply@meeting.test" in msg["From"]
    assert "Your code: 658907" in msg.get_body(("plain",)).get_content()
    assert "658907".count("6") == 1 and ">6<" in msg.get_body(("html",)).get_content()


async def test_welcome_email_with_non_english_username(smtp_server):
    inbox, port = smtp_server
    subject, text, html = welcome_email("Meeting Intelligence", "प्रिया")
    await make_mailer(port).send("p@example.com", subject, text, html)
    msg = parse(inbox.messages[0][2])
    assert "प्रिया" in msg["Subject"] and "प्रिया" in msg.get_body(("plain",)).get_content()


def test_unreachable_server_raises(tmp_path):
    mailer = make_mailer(free_port())          # nothing is listening
    with pytest.raises(OSError):
        mailer.send_sync("a@b.com", "s", "t")


def test_not_configured_without_host_or_sender():
    s = Settings(huggingface_token="", google_api_key="", audio_storage_path=".", max_upload_bytes=1,
                 low_confidence_threshold=0.5, whisper_model_size="small", allowed_origins=[])
    assert not Mailer(s).configured
    s2 = Settings(huggingface_token="", google_api_key="", audio_storage_path=".", max_upload_bytes=1,
                  low_confidence_threshold=0.5, whisper_model_size="small", allowed_origins=[],
                  smtp_host="smtp.gmail.com", smtp_username="me@gmail.com")
    assert Mailer(s2).configured and Mailer(s2).from_addr == "me@gmail.com"     # sender defaults to the username
