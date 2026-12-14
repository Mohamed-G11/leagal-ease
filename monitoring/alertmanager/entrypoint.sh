#!/bin/sh
# Writes the Alertmanager configuration from the SMTP_* variables (smtp.env), then starts Alertmanager.
# Alertmanager cannot read variables itself, and the addresses must not be in the repository.
set -eu

dir=/tmp/legalease
mkdir -p "$dir"

# A YAML single-quoted string.
quote() { printf "'%s'" "$(printf %s "$1" | tr -d '\r' | sed "s/'/''/g")"; }

cat > "$dir/alertmanager.yml" <<CONFIG
route:
  receiver: team
  group_by: [alertname, env]
  group_wait: 10s
  group_interval: 1m
  repeat_interval: 4h
receivers:
  - name: team
CONFIG

if [ -n "${SMTP_USER:-}" ] && [ -n "${SMTP_PASSWORD:-}" ] && [ -n "${ALERT_EMAIL_TO:-}" ]; then
  # Google shows app passwords in groups of four: the spaces are not part of it.
  printf %s "$SMTP_PASSWORD" | tr -d ' \r' > "$dir/password"
  cat >> "$dir/alertmanager.yml" <<CONFIG
    email_configs:
      - to: $(quote "$ALERT_EMAIL_TO")
        from: $(quote "$SMTP_USER")
        smarthost: $(quote "${SMTP_HOST:-smtp.gmail.com:587}")
        auth_username: $(quote "$SMTP_USER")
        auth_password_file: $dir/password
        require_tls: true
        send_resolved: true
        headers:
          Subject: '[{{ .Status | toUpper }}] LegalEase {{ .CommonLabels.alertname }} ({{ .CommonLabels.env }})'
CONFIG
  echo "Alerts are sent by email."
else
  echo "No email settings (monitoring/alertmanager/smtp.env): alerts are shown in the web pages only."
fi
unset SMTP_PASSWORD

exec /bin/alertmanager --config.file="$dir/alertmanager.yml" --storage.path=/alertmanager
