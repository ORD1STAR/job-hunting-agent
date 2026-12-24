import pytest

from agent.send import EmailConfigError, SmtpConfig, build_message, deliver
from agent.storage import Store

ENV = {
    "SMTP_HOST": "smtp.example.com",
    "SMTP_USER": "me@example.com",
    "SMTP_PASSWORD": "app-pass",
    "EMAIL_TO": "me+jobs@example.com",
}


class FakeSMTP:
    instances = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.calls, self.sent = host, port, [], []
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self):
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(("login", user))

    def send_message(self, msg):
        self.sent.append(msg)


def test_config_from_env_and_missing_vars():
    config = SmtpConfig.from_env(ENV)
    assert config.port == 465 and config.sender == "me@example.com"
    with pytest.raises(EmailConfigError, match="SMTP_PASSWORD"):
        SmtpConfig.from_env({k: v for k, v in ENV.items() if k != "SMTP_PASSWORD"})


def test_message_has_html_and_text_parts():
    msg = build_message("Top 3 jobs", "<p>Hello <b>you</b></p>", "a@x", "b@x")
    types = [part.get_content_type() for part in msg.iter_parts()]
    assert types == ["text/plain", "text/html"]
    assert msg.get_body(("plain",)).get_content().strip() == "Hello you"


def test_dry_run_writes_file_and_sends_nothing(tmp_path):
    where = deliver("Top 3 jobs for 29 Oct", "<html>x</html>", dry_run=True, out_dir=tmp_path)
    assert where.endswith("top-3-jobs-for-29-oct.html")
    assert (tmp_path / "top-3-jobs-for-29-oct.html").read_text(encoding="utf-8") == "<html>x</html>"


def test_send_uses_starttls_on_587_and_saves_copy():
    FakeSMTP.instances.clear()
    store = Store(":memory:")
    config = SmtpConfig.from_env({**ENV, "SMTP_PORT": "587"})
    deliver(
        "Top 1 jobs",
        "<p>x</p>",
        dry_run=False,
        store=store,
        run_id=None,
        config=config,
        smtp_factory=FakeSMTP,
    )
    smtp = FakeSMTP.instances[0]
    assert smtp.calls == ["starttls", ("login", "me@example.com")]
    assert smtp.sent[0]["To"] == "me+jobs@example.com"
    assert store.count("emails") == 1


def test_implicit_tls_on_465_has_no_starttls():
    FakeSMTP.instances.clear()
    deliver("s", "<p>x</p>", dry_run=False, config=SmtpConfig.from_env(ENV), smtp_factory=FakeSMTP)
    assert "starttls" not in FakeSMTP.instances[0].calls
