#!/usr/bin/env bash
# Set up Akkio on a freshly installed Ubuntu 24.04 VPS.
#
#   git clone -b only-ai-models https://github.com/sainth-stack/akkio-fastapi.git /opt/akkio
#   bash /opt/akkio/backend/deploy/setup_vps.sh [/root/akkio-mongo.gz]
#
# The app runs as the unprivileged user "akkio". Nginx serves the built frontend and passes
# API calls to the backend, which only listens on localhost. No dev server is ever exposed.
# Safe to re-run after a git pull: the existing .env is kept.
set -euo pipefail

ARCHIVE="${1:-}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP_USER="akkio"
ENV_FILE="$APP_DIR/backend/.env"

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
as_app() { runuser -u "$APP_USER" -- env HOME="/home/$APP_USER" "$@"; }

[[ $EUID -eq 0 ]] || die "Run as root."
[[ "$APP_DIR" != /root* ]] || die "Clone the project into /opt/akkio, not under /root."
[[ -z "$ARCHIVE" || -f "$ARCHIVE" ]] || die "Database backup not found: $ARCHIVE"

SERVER_IP="${SERVER_IP:-$(curl -4 -fsS --max-time 10 https://api.ipify.org || hostname -I | awk '{print $1}')}"
SITE_URL="${SITE_URL:-http://$SERVER_IP}"

# ---------------------------------------------------------------- questions first
if [[ ! -f "$ENV_FILE" ]]; then
  read -rsp "NEW OpenAI API key (hidden while you type): " OPENAI_KEY; echo
  [[ -n "$OPENAI_KEY" ]] || die "An OpenAI key is needed."
  read -rp "Admin login email: " ADMIN_EMAIL
  [[ "$ADMIN_EMAIL" == *@* ]] || die "That is not an email address."
  read -rsp "NEW admin password (12+ letters and numbers): " ADMIN_PASSWORD; echo
  ALLOWED='^[A-Za-z0-9@%+=:,.!?*_-]{12,}$'
  [[ "$ADMIN_PASSWORD" =~ $ALLOWED ]] ||
    die "Use 12 or more letters, numbers or these symbols: @ % + = : , . ! ? * _ -"
  NEW_ENV=1
fi

# ---------------------------------------------------------------- packages
log "Installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y curl git gnupg nginx openssl python3-venv ufw
if ! command -v node >/dev/null 2>&1 || [[ "$(node -p 'process.versions.node.split(".")[0]')" -lt 22 ]]; then
  curl -fsSL https://deb.nodesource.com/setup_22.x -o /tmp/nodesource.sh
  bash /tmp/nodesource.sh
  apt-get install -y nodejs
fi

if [[ "$(swapon --show --noheadings | wc -l)" -eq 0 ]]; then
  log "Adding 4 GB swap so builds do not run out of memory"
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# ---------------------------------------------------------------- user and settings
id "$APP_USER" >/dev/null 2>&1 || useradd --create-home --shell /usr/sbin/nologin "$APP_USER"

if [[ -n "${NEW_ENV:-}" ]]; then
  log "Writing backend/.env"
  install -m 600 /dev/null "$ENV_FILE"
  JWT_SECRET="$(openssl rand -hex 48)"
  cat > "$ENV_FILE" <<EOF
OPENAI_API_KEY=$OPENAI_KEY
JWT_SECRET=$JWT_SECRET
MONGODB_URI=
MONGODB_DB_NAME=akkio
CORS_ORIGINS=$SITE_URL
PUBLIC_BASE_URL=$SITE_URL
SEED_ADMIN_EMAIL=$ADMIN_EMAIL
SEED_ADMIN_PASSWORD=$ADMIN_PASSWORD
APP_BUILDER_USE_E2B=false
NPM_INSTALL_TIMEOUT=600
NPM_BUILD_TIMEOUT=600
EOF
fi
printf 'VITE_BASE_URL=%s\n' "$SITE_URL" > "$APP_DIR/frontend/.env"
chown -R "$APP_USER:$APP_USER" "$APP_DIR"
chmod 600 "$ENV_FILE"

# ---------------------------------------------------------------- backend
log "Installing the backend"
cd "$APP_DIR/backend"
[[ -x venv/bin/python ]] || as_app python3 -m venv venv
as_app venv/bin/pip install --quiet --upgrade pip
as_app venv/bin/pip install --quiet -r requirements.txt

if [[ -n "${NEW_ENV:-}" || -n "$ARCHIVE" ]] || grep -qE '^MONGODB_URI=$' "$ENV_FILE"; then
  log "Setting up MongoDB"
  if [[ -n "$ARCHIVE" ]]; then
    BACKEND_DIR="$APP_DIR/backend" bash "$APP_DIR/backend/deploy/setup_local_mongodb.sh" "$ARCHIVE"
  else
    BACKEND_DIR="$APP_DIR/backend" bash "$APP_DIR/backend/deploy/setup_local_mongodb.sh"
  fi
  rm -f "$ENV_FILE".bak.*
  chown "$APP_USER:$APP_USER" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
fi

if [[ -n "${NEW_ENV:-}" || -n "$ARCHIVE" ]]; then
  log "Setting the admin password"
  as_app venv/bin/python scripts/seed_admin.py >/dev/null
fi

# ---------------------------------------------------------------- frontend
log "Building the frontend (takes a few minutes)"
cd "$APP_DIR/frontend"
as_app npm ci --legacy-peer-deps --no-audit --no-fund
as_app env NODE_OPTIONS=--max-old-space-size=3072 npm run build
[[ -f build/index.html ]] || die "The frontend build did not produce build/index.html."

# ---------------------------------------------------------------- services
log "Starting the services"
cat > /etc/systemd/system/akkio.service <<EOF
[Unit]
Description=Akkio backend
After=network-online.target mongod.service
Wants=network-online.target

[Service]
User=$APP_USER
WorkingDirectory=$APP_DIR/backend
ExecStart=$APP_DIR/backend/venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
Restart=always
RestartSec=3
NoNewPrivileges=true
ProtectSystem=full
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/nginx/sites-available/akkio <<EOF
map \$http_upgrade \$connection_upgrade { default upgrade; '' close; }

server {
    listen 80 default_server;
    server_name _;
    root $APP_DIR/frontend/build;
    client_max_body_size 25m;

    location ~ ^/(api|app|spec-app)/ {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection \$connection_upgrade;
        proxy_buffering off;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }

    location / {
        try_files \$uri \$uri/ /index.html;
    }
}
EOF
ln -sf /etc/nginx/sites-available/akkio /etc/nginx/sites-enabled/akkio
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl daemon-reload
systemctl enable akkio nginx >/dev/null 2>&1
systemctl restart akkio nginx

# ---------------------------------------------------------------- firewall
log "Opening only SSH and the website"
ufw allow 22/tcp >/dev/null
ufw allow 80/tcp >/dev/null
ufw allow 443/tcp >/dev/null
ufw --force enable >/dev/null

# ---------------------------------------------------------------- check
log "Checking that it works"
for _ in $(seq 1 45); do
  if curl -fsS http://127.0.0.1/api/health >/dev/null 2>&1; then
    curl -fsS http://127.0.0.1/ | grep -q '<div id="root"' || die "The website page is not being served."
    log "Akkio is running: $SITE_URL"
    exit 0
  fi
  sleep 2
done
journalctl -u akkio --no-pager -n 40
die "The backend did not start. The log is above."
