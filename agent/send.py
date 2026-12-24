"""Email delivery over SMTP (Gmail app password, Brevo, Resend SMTP...), or a dry run."""

import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path

from agent.normalize import clean_text
from agent.storage import Store


class EmailConfigError(RuntimeError):
    pass


@dataclass
class SmtpConfig:
    host: str
    port: int
    user: str
    password: str
    sender: str
    recipient: str

    @staticmethod
    def from_env(env=None) -> "SmtpConfig":
        env = os.environ if env is None else env
        missing = [
            k for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "EMAIL_TO") if not env.get(k)
        ]
        if missing:
            raise EmailConfigError(f"missing environment variables: {', '.join(missing)}")
        return SmtpConfig(
            host=env["SMTP_HOST"],
            port=int(env.get("SMTP_PORT", "465")),
            user=env["SMTP_USER"],
            password=env["SMTP_PASSWORD"],
            sender=env.get("EMAIL_FROM", env["SMTP_USER"]),
            recipient=env["EMAIL_TO"],
        )


def build_message(subject: str, html: str, sender: str, recipient: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, sender, recipient
    msg.set_content(clean_text(html))  # plain-text fallback
    msg.add_alternative(html, subtype="html")
    return msg


def send_email(subject: str, html: str, config: SmtpConfig, smtp_factory=None) -> None:
    """Port 465 uses implicit TLS; any other port upgrades with STARTTLS."""
    msg = build_message(subject, html, config.sender, config.recipient)
    if smtp_factory is None:
        smtp_factory = smtplib.SMTP_SSL if config.port == 465 else smtplib.SMTP
    with smtp_factory(config.host, config.port, timeout=30) as smtp:
        if config.port != 465:
            smtp.starttls()
        smtp.login(config.user, config.password)
        smtp.send_message(msg)


def deliver(
    subject: str,
    html: str,
    *,
    dry_run: bool = True,
    out_dir: str | Path = "out",
    store: Store | None = None,
    run_id: int | None = None,
    config: SmtpConfig | None = None,
    smtp_factory=None,
) -> str:
    """Send (and record) the email, or write it to `out_dir` in dry-run mode. Returns where."""
    if dry_run:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / (subject.lower().replace(" ", "-") + ".html")
        path.write_text(html, encoding="utf-8")
        return str(path)
    config = config or SmtpConfig.from_env()
    send_email(subject, html, config, smtp_factory)
    if store is not None:
        store.save_email(run_id, config.recipient, subject, html)
    return config.recipient
