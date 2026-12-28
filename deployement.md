# Akkio deployment

Use this for the Hostinger VPS. The live site is **not** `/home/akkio-fastapi`.

| Item | Live value |
|---|---|
| Server | `root@200.234.37.29` |
| Site | http://200.234.37.29 |
| App directory | `/opt/akkio` |
| Backend | `/opt/akkio/backend` |
| Frontend source | `/opt/akkio/frontend` |
| Frontend served by nginx | `/opt/akkio/frontend/build` |
| Backend process | pm2 `akkio-backend` |
| Backend listen | `127.0.0.1:8000` only |
| Frontend process | none. Nginx serves the static build. Do not start the frontend with pm2. |

Nginx proxies `/api`, `/app`, and `/spec-app` to the backend. The browser must call port 80, not port 8000.

`frontend/.env` on the server must stay:

```bash
VITE_BASE_URL=http://200.234.37.29
```

Do not set `VITE_BASE_URL` to `http://200.234.37.29:8000`. Port 8000 is closed from outside.

## Fast deploy from this laptop

Run these from the repo root: `/Users/sainathreddyguraka/tech/akkio`.

Do not copy local `.env` files, `venv`, `.venv`, `.purge-venv`, `node_modules`, `chroma_store`, or `uploads_multi_model`.

### 1. Backend

```bash
rsync -az \
  --exclude '.env' \
  --exclude '.env.*' \
  --exclude 'venv/' \
  --exclude '.venv/' \
  --exclude '.purge-venv/' \
  --exclude 'chroma_store/' \
  --exclude 'uploads_multi_model/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  backend/ root@200.234.37.29:/opt/akkio/backend/

ssh root@200.234.37.29 '
  chown -R akkio:akkio /opt/akkio/backend
  cd /opt/akkio/backend
  ./venv/bin/python -c "from app_builder.services.json_app_generator import run_json_app_codegen; print(\"import_ok\")"
  pm2 restart akkio-backend --update-env
'
```

Wait until the backend is listening. A check made immediately after restart can return 502.

```bash
ssh root@200.234.37.29 'sleep 4; curl -sS -m 8 http://127.0.0.1:8000/api/health'
```

Install Python packages only when `backend/requirements.txt` changed:

```bash
ssh root@200.234.37.29 '
  cd /opt/akkio/backend
  ./venv/bin/pip install -r requirements.txt
  pm2 restart akkio-backend --update-env
'
```

### 2. Frontend

```bash
rsync -az \
  --exclude '.env' \
  --exclude 'node_modules/' \
  --exclude 'build/' \
  frontend/ root@200.234.37.29:/opt/akkio/frontend/

ssh root@200.234.37.29 '
  chown -R akkio:akkio /opt/akkio/frontend
  grep "^VITE_BASE_URL=" /opt/akkio/frontend/.env
  sudo -u akkio -H bash -lc "cd /opt/akkio/frontend && NODE_OPTIONS=--max-old-space-size=4096 npm run build"
'
```

Install frontend packages only when `frontend/package.json` or `frontend/package-lock.json` changed:

```bash
ssh root@200.234.37.29 '
  sudo -u akkio -H bash -lc "cd /opt/akkio/frontend && npm ci --legacy-peer-deps --no-audit --no-fund"
'
```

Then run the build command above. Nginx serves `/opt/akkio/frontend/build` immediately after the build. No frontend pm2 restart is needed.

### 3. Check

```bash
curl -sS -m 8 -o /dev/null -w "home %{http_code}\n" http://200.234.37.29/
curl -sS -m 8 http://200.234.37.29/api/health
curl -sS -m 8 http://200.234.37.29/ | grep -o 'assets/index-[^"]*'
ssh root@200.234.37.29 'pm2 status'
```

Hard-refresh the browser after a frontend deploy. The new `index.html` must point at a new `assets/index-*.js` file.

## Deploy only one side

- Backend-only change: run the backend rsync, import check, and `pm2 restart akkio-backend --update-env`.
- Frontend-only change: run the frontend rsync and `npm run build`.

## Do not do this

- Do not deploy into `/home/akkio-fastapi`. That copy is not what nginx serves.
- Do not run `pm2 restart` from `/home/akkio-fastapi/backend`. pm2 starts `/opt/akkio/backend`.
- Do not overwrite `/opt/akkio/backend/.env` or `/opt/akkio/frontend/.env`.
- Do not open port 8000. The API is reached through nginx on port 80.
- Do not use `https://200.234.37.29` until a certificate and port 443 are set up. Port 443 is closed.

## If the site does not open

```bash
ssh root@200.234.37.29 '
  pm2 status
  pm2 logs akkio-backend --lines 40 --nostream
  ss -tlnp | grep -E ":80|:8000"
  nginx -t
  ufw status
'
```

Expected: nginx on port 80, Python on `127.0.0.1:8000`, `akkio-backend` online, and `ufw` allowing 22 and 80.
