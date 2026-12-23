#!/usr/bin/env bash
# Install MongoDB 8.0 on this Ubuntu VPS, lock it to localhost with auth, restore the akkio
# database (optional) and point the backend at it.
#
#   sudo bash setup_local_mongodb.sh [/root/akkio.gz]
#
# Safe to re-run: existing users/credentials are reused, a restore replaces the akkio database.
set -euo pipefail

ARCHIVE="${1:-}"
BACKEND_DIR="${BACKEND_DIR:-/home/akkio-fastapi/backend}"
PM2_APP="${PM2_APP:-akkio-backend}"
DB_NAME="${DB_NAME:-akkio}"
APP_USER="${APP_USER:-akkio_app}"
CRED_FILE="/root/.akkio-mongo-credentials"
CONF="/etc/mongod.conf"

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "Run as root (sudo bash $0)."
[[ -z "$ARCHIVE" || -f "$ARCHIVE" ]] || die "Archive not found: $ARCHIVE"
[[ -f "$BACKEND_DIR/.env" ]] || die "Backend .env not found at $BACKEND_DIR/.env (set BACKEND_DIR=...)."
if [[ "$(uname -m)" == "x86_64" ]] && ! grep -qw avx /proc/cpuinfo; then
  die "This CPU has no AVX support, which MongoDB 5.0+ requires. Ask Hostinger to enable host CPU passthrough."
fi

# ---------------------------------------------------------------- install
if ! command -v mongod >/dev/null 2>&1; then
  log "Installing MongoDB 8.0"
  . /etc/os-release
  CODENAME="${UBUNTU_CODENAME:-${VERSION_CODENAME:-noble}}"
  if [[ "$CODENAME" != "jammy" && "$CODENAME" != "noble" ]]; then
    CODENAME="noble"
  fi
  apt-get update -y
  apt-get install -y gnupg curl
  curl -fsSL https://www.mongodb.org/static/pgp/server-8.0.asc | gpg --dearmor --yes -o /usr/share/keyrings/mongodb-server-8.0.gpg
  echo "deb [ arch=amd64,arm64 signed-by=/usr/share/keyrings/mongodb-server-8.0.gpg ] https://repo.mongodb.org/apt/ubuntu ${CODENAME}/mongodb-org/8.0 multiverse" \
    > /etc/apt/sources.list.d/mongodb-org-8.0.list
  apt-get update -y
  apt-get install -y mongodb-org
else
  log "MongoDB already installed: $(mongod --version | head -1)"
fi

# ---------------------------------------------------------------- config
# Cache = 25% of RAM (min 0.25 GB) so MongoDB leaves room for the API and app builds.
MEM_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
CACHE_MB=$(( MEM_KB / 1024 / 4 ))
[[ $CACHE_MB -ge 256 ]] || CACHE_MB=256
CACHE_GB=$(awk -v mb="$CACHE_MB" 'BEGIN { printf "%.2f", mb / 1024 }')

write_conf() {
  local auth="$1"
  cat > "$CONF" <<EOF
storage:
  dbPath: /var/lib/mongodb
  wiredTiger:
    engineConfig:
      cacheSizeGB: ${CACHE_GB}
systemLog:
  destination: file
  logAppend: true
  path: /var/log/mongodb/mongod.log
net:
  port: 27017
  bindIp: 127.0.0.1
processManagement:
  timeZoneInfo: /usr/share/zoneinfo
security:
  authorization: ${auth}
EOF
}

wait_ready() {
  for _ in $(seq 1 30); do
    mongosh --quiet --eval 'db.runCommand({ ping: 1 }).ok' "$@" >/dev/null 2>&1 && return 0
    sleep 1
  done
  journalctl -u mongod --no-pager -n 30 || true
  die "mongod did not become ready"
}

[[ -f "$CONF.orig" ]] || cp "$CONF" "$CONF.orig" 2>/dev/null || true

# ---------------------------------------------------------------- users
if [[ -f "$CRED_FILE" ]]; then
  log "Reusing credentials from $CRED_FILE"
  # shellcheck disable=SC1090
  . "$CRED_FILE"
else
  log "Creating database users"
  ADMIN_PASS=$(openssl rand -hex 24)
  APP_PASS=$(openssl rand -hex 24)
  write_conf disabled
  systemctl enable mongod >/dev/null
  systemctl restart mongod
  wait_ready
  mongosh --quiet admin --eval "
    if (!db.getUser('admin')) db.createUser({ user: 'admin', pwd: '${ADMIN_PASS}', roles: ['root'] });
    const app = db.getSiblingDB('${DB_NAME}');
    if (!app.getUser('${APP_USER}')) app.createUser({ user: '${APP_USER}', pwd: '${APP_PASS}', roles: [{ role: 'dbOwner', db: '${DB_NAME}' }] });
  "
  umask 077
  cat > "$CRED_FILE" <<EOF
ADMIN_PASS=${ADMIN_PASS}
APP_PASS=${APP_PASS}
EOF
fi

log "Enabling authentication (localhost only)"
write_conf enabled
systemctl enable mongod >/dev/null
systemctl restart mongod
ADMIN_URI="mongodb://admin:${ADMIN_PASS}@127.0.0.1:27017/?authSource=admin"
APP_URI="mongodb://${APP_USER}:${APP_PASS}@127.0.0.1:27017/${DB_NAME}?authSource=${DB_NAME}"
wait_ready "$ADMIN_URI"

# ---------------------------------------------------------------- restore
if [[ -n "$ARCHIVE" ]]; then
  log "Restoring ${DB_NAME} from $ARCHIVE"
  mongorestore --uri "$ADMIN_URI" --gzip --archive="$ARCHIVE" --nsInclude "${DB_NAME}.*" --drop
  mongosh --quiet "$APP_URI" --eval "
    db.getCollectionNames().sort().forEach(c => print('  ' + c.padEnd(32) + db.getCollection(c).estimatedDocumentCount()));
  "
fi

# ---------------------------------------------------------------- backend .env
log "Pointing the backend at local MongoDB"
ENV_FILE="$BACKEND_DIR/.env"
cp "$ENV_FILE" "$ENV_FILE.bak.$(date +%Y%m%d%H%M%S)"
set_env() {
  local key="$1" value="$2"
  if grep -qE "^${key}=" "$ENV_FILE"; then
    sed -i "s|^${key}=.*|${key}=${value}|" "$ENV_FILE"
  else
    printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
}
set_env MONGODB_URI "$APP_URI"
set_env MONGODB_DB_NAME "$DB_NAME"

PY="$BACKEND_DIR/venv/bin/python"
[[ -x "$PY" ]] || PY="$BACKEND_DIR/.venv/bin/python"
if [[ -x "$PY" ]]; then
  (cd "$BACKEND_DIR" && "$PY" -c "
from dotenv import dotenv_values
from pymongo import MongoClient
uri = dotenv_values('.env')['MONGODB_URI']
print('Backend connection check:', MongoClient(uri, serverSelectionTimeoutMS=5000).admin.command('ping'))
")
fi

if command -v pm2 >/dev/null 2>&1 && pm2 describe "$PM2_APP" >/dev/null 2>&1; then
  log "Restarting $PM2_APP"
  pm2 restart "$PM2_APP" --update-env >/dev/null
  pm2 save >/dev/null || true
fi

log "Done"
echo "  MongoDB 8.0 listening on 127.0.0.1:27017 (auth on, not exposed to the internet)"
echo "  Backend .env MONGODB_URI -> ${APP_USER}@127.0.0.1/${DB_NAME} (old .env backed up)"
echo "  Credentials: $CRED_FILE"
echo "  Watch startup: pm2 logs $PM2_APP --lines 20"
