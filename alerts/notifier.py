"""
Email & Log Alert Notifier (Proposal Feature)
Uses smtplib + STARTTLS configured purely via environment variables:
  SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, ALERT_RECIPIENTS
Defaults to dry-run mode when SMTP credentials are absent, writing the email body
to a local alerts_log.jsonl file. Deduplicates alerts by (disease, month, risk_level).
"""

import json
import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import db_client

DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "alerts_log.jsonl"


class AlertNotifier:
    def __init__(self, log_path: Optional[Path] = None):
        self.log_path = Path(log_path) if log_path else DEFAULT_LOG_PATH
        self._sent_keys: Set[str] = set()

    @staticmethod
    def _smtp_config() -> Dict[str, Any]:
        host = os.getenv("SMTP_HOST", "").strip()
        port_raw = os.getenv("SMTP_PORT", "587").strip()
        try:
            port = int(port_raw)
        except ValueError:
            port = 587
        user = os.getenv("SMTP_USER", "").strip()
        password = os.getenv("SMTP_PASSWORD", "").strip()
        recipients_raw = os.getenv("ALERT_RECIPIENTS", "").strip()
        recipients = [r.strip() for r in recipients_raw.split(",") if r.strip()]
        return {
            "host": host,
            "port": port,
            "user": user,
            "password": password,
            "recipients": recipients,
        }

    def is_smtp_configured(self) -> bool:
        cfg = self._smtp_config()
        return bool(cfg["host"] and cfg["user"] and cfg["password"] and cfg["recipients"])

    def reset_dedupe(self) -> None:
        self._sent_keys.clear()

    def _write_local_log(self, entry: Dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def send_alert(
        self,
        disease: str,
        month: str,
        risk_level: str,
        z_score: float,
        message: str,
        region: str = "National Surveillance",
        force: bool = False,
        dry_run: Optional[bool] = None,
        persist_db: bool = True,
    ) -> Dict[str, Any]:
        """
        Dispatches an alert for Alert/Critical periods with (disease, month, risk_level) deduplication.
        Logs to Supabase when configured and falls back/records to alerts_log.jsonl.
        """
        if risk_level not in ("Alert", "Critical") and not force:
            return {"status": "skipped", "reason": f"Risk level '{risk_level}' below alert threshold."}

        month_str = str(month)[:10]
        dedupe_key = f"{disease}|{month_str}|{risk_level}"
        if not force and dedupe_key in self._sent_keys:
            return {"status": "deduped", "dedupe_key": dedupe_key}

        cfg = self._smtp_config()
        use_dry_run = (not self.is_smtp_configured()) if dry_run is None else dry_run

        subject = f"[Syndromic EWS · {risk_level}] {disease} Alert ({month_str})"
        body = (
            f"Syndromic Event Early Warning System — Outbreak Notification\n"
            f"Disease:    {disease}\n"
            f"Month:      {month_str}\n"
            f"Region:     {region}\n"
            f"Risk Level: {risk_level}\n"
            f"Z-Score:    {float(z_score):.2f}\n"
            f"Details:    {message}\n"
            f"Timestamp:  {datetime.now(timezone.utc).isoformat()}\n"
        )

        email_status = "dry_run"
        email_error = None
        if not use_dry_run:
            if not self.is_smtp_configured():
                use_dry_run = True
            else:
                try:
                    msg = EmailMessage()
                    msg["Subject"] = subject
                    msg["From"] = cfg["user"]
                    msg["To"] = ", ".join(cfg["recipients"])
                    msg.set_content(body)

                    with smtplib.SMTP(cfg["host"], cfg["port"], timeout=15) as server:
                        server.ehlo()
                        server.starttls()
                        server.ehlo()
                        server.login(cfg["user"], cfg["password"])
                        server.send_message(msg)
                    email_status = "sent"
                except Exception as exc:
                    email_status = "smtp_failed"
                    email_error = str(exc)

        db_logged = False
        if persist_db and getattr(db_client, "SUPABASE_KEY", None):
            try:
                db_client.create_outbreak_alert(
                    disease=disease,
                    region=region,
                    risk_level=risk_level,
                    z_score=float(z_score),
                    message=message,
                )
                db_logged = True
            except Exception:
                db_logged = False

        log_entry: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dedupe_key": dedupe_key,
            "disease": disease,
            "month": month_str,
            "region": region,
            "risk_level": risk_level,
            "z_score": round(float(z_score), 3),
            "message": message,
            "email_status": email_status,
            "recipients": cfg["recipients"] if not use_dry_run else [],
            "db_logged": db_logged,
        }
        if use_dry_run or not db_logged or email_error:
            log_entry["email_subject"] = subject
            log_entry["email_body"] = body
        if email_error:
            log_entry["email_error"] = email_error

        if not db_logged or use_dry_run or email_error:
            self._write_local_log(log_entry)

        self._sent_keys.add(dedupe_key)
        return {
            "status": email_status,
            "dedupe_key": dedupe_key,
            "db_logged": db_logged,
            "log_file": str(self.log_path),
            "email_error": email_error,
        }


default_notifier = AlertNotifier()
