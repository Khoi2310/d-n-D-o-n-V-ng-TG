"""API compatible with the existing frontend. Unvalidated inference/payment fail closed."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from pathlib import Path
from zoneinfo import ZoneInfo

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import IntegrityError

from backend.db import (Audit, GuestQuota, Idempotency, Ledger, Order, Prediction,
                        RateBucket, Session, User, connect, now, uid)
from backend.settings import Settings

HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2)
DUMMY_HASH = HASHER.hash(secrets.token_urlsafe(32))
MODELS = ("LightGBM", "LSTM", "GRU", "Ensemble")
MODEL_TOKEN_COST = {"LightGBM": 2, "LSTM": 2, "GRU": 2, "Ensemble": 5}
GOLD_SPOT_URL = "https://api.gold-api.com/price/XAU"
GOLD_SPOT_BACKUP_URL = "https://data-asg.goldprice.org/dbXRates/USD"
_spot_headers = {"Accept": "application/json", "User-Agent": "Mozilla/5.0 (compatible; LaBanVang/1.0)"}
_spot_cache = {"value": None, "expires": 0.0}
SAFE = {400: "INVALID_REQUEST", 401: "AUTH_REQUIRED", 402: "INSUFFICIENT_TOKENS",
        403: "FORBIDDEN", 404: "NOT_FOUND", 409: "CONFLICT", 422: "INVALID_INPUT",
        429: "RATE_LIMITED", 503: "NOT_READY"}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def spot_quote():
    """Return one shared, timestamped XAU/USD quote for all viewers."""
    now_ts = time.monotonic()
    if _spot_cache["value"] is not None and now_ts < _spot_cache["expires"]:
        return _spot_cache["value"]
    try:
        response = httpx.get(GOLD_SPOT_URL, timeout=8.0, headers=_spot_headers)
        response.raise_for_status()
        data = response.json()
        price = data.get("price")
        updated = data.get("updatedAt") or data.get("timestamp")
        if not isinstance(price, (int, float)) or price <= 0 or not isinstance(updated, str):
            raise ValueError("invalid quote")
        value = {"symbol": "XAU", "currency": "USD", "price": float(price),
                 "updatedAt": updated, "source": "Gold API", "status": "delayed"}
        _spot_cache.update(value=value, expires=now_ts + 60.0)
        return value
    except Exception:
        try:
            backup = httpx.get(GOLD_SPOT_BACKUP_URL, timeout=8.0, headers=_spot_headers)
            backup.raise_for_status()
            payload = backup.json()
            item = next((x for x in payload.get("items", []) if x.get("curr") == "USD"), None)
            price = item.get("xauPrice") if item else None
            ts_ms = payload.get("ts")
            if not isinstance(price, (int, float)) or price <= 0 or not isinstance(ts_ms, (int, float)):
                raise ValueError("invalid backup quote")
            updated = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            value = {"symbol": "XAU", "currency": "USD", "price": float(price),
                     "updatedAt": updated, "source": "GoldPrice.org", "status": "delayed"}
            _spot_cache.update(value=value, expires=now_ts + 60.0)
            return value
        except Exception:
            cached = _spot_cache["value"]
            if cached is not None:
                return {**cached, "status": "stale"}
            raise HTTPException(503, "QUOTE_UNAVAILABLE")


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Credentials(Input):
    email: str = Field(min_length=3, max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    password: str = Field(min_length=12, max_length=128)


class Registration(Credentials):
    name: str = Field(min_length=1, max_length=100)


class Profile(Input):
    name: str = Field(min_length=1, max_length=100)


class Password(Input):
    currentPassword: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=12, max_length=128)


class Topup(Input):
    amount: StrictInt = Field(ge=20000, le=10000000)
    method: str = Field(pattern=r"^(bank|momo)$")


class Forecast(Input):
    modelIds: list[str] = Field(min_length=1, max_length=4)
    horizon: StrictInt = Field(ge=1, le=366)
    series: str = Field(pattern=r"^XAU/USD$")
    requested_horizon: str = Field(default="sessions", pattern=r"^(sessions|week|month|quarter|year)$")


class SandboxEvent(Input):
    provider: str = Field(pattern=r"^local-simulator$")
    merchant: str = Field(min_length=1, max_length=100)
    orderId: str = Field(pattern=r"^[0-9a-f]{32}$")
    amount: StrictInt = Field(ge=20000, le=10000000)
    status: str = Field(pattern=r"^(paid|failed|cancelled)$")
    transactionId: str = Field(min_length=8, max_length=48, pattern=r"^[A-Za-z0-9_-]+$")
    timestamp: StrictInt


class AdminUser(Input):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    email: str | None = Field(default=None, min_length=3, max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    role: str | None = Field(default=None, pattern=r"^(user|admin)$")
    locked: bool | None = None


class AdminCreate(Registration):
    role: str = Field(default="user", pattern=r"^(user|admin)$")


class Adjustment(Input):
    delta: StrictInt = Field(ge=-100000, le=100000)
    reason: str = Field(min_length=3, max_length=100)


def account(user):
    return {"id": user.id, "email": user.email, "name": user.name,
            "role": user.role, "balance": user.balance, "locked": user.locked}


def order_json(order):
    return {"id": order.id, "userId": order.user_id, "amount": order.amount,
            "tokens": order.tokens, "method": order.method, "status": order.status,
            "createdAt": order.created_at.isoformat() + "Z", "environment": "local-simulator"}


class UnavailableInference:
    def catalog(self):
        return [{"id": name, "version": "unavailable", "active": False, "horizon": 0,
                 "description": "Chưa có artifact và lịch giao dịch đã kiểm định.",
                 "mae": None, "rmse": None, "mape": None, "r2": None,
                 "instruments": ["XAU/USD"], "supportedHorizons": []} for name in MODELS]

    def prepare(self, options):
        raise HTTPException(503, "MODEL_NOT_READY")


def create_app(settings=None, inference=None):
    settings = settings or Settings.from_env()
    engine, sessions = connect(settings.database_url)
    if inference is None and settings.research_bundle:
        from backend.inference import ResearchInference
        inference = ResearchInference(settings.research_bundle)
    runner = inference or UnavailableInference()
    app = FastAPI(title="La Bàn Vàng API", version="0.1.0",
                  docs_url="/api/docs" if settings.environment == "local" else None,
                  redoc_url=None)
    app.state.engine, app.state.sessions = engine, sessions
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.origins),
                       allow_credentials=True, allow_methods=["GET", "POST", "PATCH", "DELETE"],
                       allow_headers=["Content-Type", "X-CSRF-Token", "Idempotency-Key"],
                       expose_headers=["X-Request-ID"])

    @contextmanager
    def transaction(write=False):
        with sessions() as db:
            try:
                if write and engine.dialect.name == "sqlite":
                    db.execute(text("BEGIN IMMEDIATE"))
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise

    @app.middleware("http")
    async def guard(request: Request, call_next):
        trace = uid()
        request.state.trace = trace
        if request.method in {"POST", "PATCH", "PUT", "DELETE"} and request.url.path != "/api/billing/sandbox-notification":
            origin = request.headers.get("origin")
            csrf, cookie = request.headers.get("x-csrf-token", ""), request.cookies.get("lbv_csrf", "")
            if origin not in settings.origins or not csrf or not hmac.compare_digest(csrf, cookie):
                return JSONResponse({"code": "CSRF_REJECTED", "traceId": trace}, status_code=403)
        try:
            response = await call_next(request)
        except Exception:
            # No exception text, SQL, headers, bodies, passwords or account data in logs.
            logging.getLogger("lbv").error("request_failed trace=%s", trace)
            response = JSONResponse({"code": "INTERNAL_ERROR", "traceId": trace}, status_code=500)
        cache_policy = ("public, max-age=31536000, immutable"
                        if request.url.path.startswith("/assets/") else "no-store")
        response.headers.update({"X-Request-ID": trace, "Cache-Control": cache_policy,
                                 "X-Content-Type-Options": "nosniff"})
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        code = exc.detail if exc.detail in ("DATASET_NOT_READY", "MODEL_NOT_READY", "PAYMENTS_NOT_READY") else SAFE.get(exc.status_code, "REQUEST_FAILED")
        return JSONResponse({"code": code,
                             "traceId": request.state.trace}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse({"code": "INVALID_INPUT", "traceId": request.state.trace}, status_code=422)

    @app.exception_handler(IntegrityError)
    async def conflict(request, exc):
        return JSONResponse({"code": "CONFLICT", "traceId": request.state.trace}, status_code=409)

    def current(db, request, optional=False, lock=False):
        session = db.get(Session, digest(request.cookies.get("lbv_session", "")))
        if session is None or session.expires_at <= now():
            if optional:
                return None
            raise HTTPException(401)
        query = select(User).where(User.id == session.user_id)
        if lock:
            query = query.with_for_update()
        user = db.scalar(query)
        if user is None or user.locked or user.deleted:
            raise HTTPException(401)
        if request.method not in {"GET", "HEAD"}:
            if not hmac.compare_digest(session.csrf_hash, digest(request.headers.get("x-csrf-token", ""))):
                raise HTTPException(403)
        return user

    def admin(db, request):
        user = current(db, request)
        if user.role != "admin":
            raise HTTPException(403)
        return user

    def cookie(response, name, value, httponly=True):
        response.set_cookie(name, value, httponly=httponly, secure=settings.secure_cookie,
                            samesite="lax", max_age=settings.session_hours * 3600, path="/")

    def login_session(db, response, user):
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        db.add(Session(token_hash=digest(token), user_id=user.id, csrf_hash=digest(csrf),
                       expires_at=now() + timedelta(hours=settings.session_hours)))
        cookie(response, "lbv_session", token)
        cookie(response, "lbv_csrf", csrf, False)

    def limit(request, email=""):
        # Persisted across workers. Never trust unconfigured X-Forwarded-For.
        identifiers = ["ip:" + (request.client.host if request.client else "unknown")]
        if email:
            identifiers.append("account:" + email.lower())
        exceeded = False
        with transaction(True) as db:
            for identifier in identifiers:
                key = digest(identifier)
                row = db.scalar(select(RateBucket).where(RateBucket.key == key).with_for_update())
                if row is None:
                    row = RateBucket(key=key, count=0, expires_at=now() + timedelta(minutes=15))
                    db.add(row)
                if row.expires_at <= now():
                    row.count, row.expires_at = 0, now() + timedelta(minutes=15)
                row.count += 1
                exceeded |= row.count > (30 if identifier.startswith("ip:") else 10)
        if exceeded:
            raise HTTPException(429)

    def key_of(request):
        key = request.headers.get("idempotency-key", "")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{8,128}", key):
            raise HTTPException(422)
        return key

    def previous(db, owner, operation, key, fingerprint=None):
        item = db.scalar(select(Idempotency).where(Idempotency.owner == owner,
            Idempotency.operation == operation, Idempotency.key == key))
        if item and fingerprint and item.fingerprint != fingerprint:
            raise HTTPException(409)
        return item

    def identity(db, request, lock=False):
        user = current(db, request, optional=True, lock=lock)
        if user:
            return user.id, user
        guest = request.cookies.get("lbv_guest", "")
        if not re.fullmatch(r"[0-9a-f]{32}", guest):
            raise HTTPException(401)
        # IP quota also prevents resetting cookies for a new free daily forecast.
        return "guest:" + digest(guest), None

    @app.get("/api/health")
    def health():
        with transaction() as db:
            db.execute(text("SELECT 1"))
        return {"status": "ok", "inferenceReady": bool(settings.research_bundle), "paymentsReady": False,
                "inferenceMode": "research_snapshot" if settings.research_bundle else "unavailable",
                "environment": settings.environment}

    @app.get("/api/auth/csrf")
    def csrf(request: Request, response: Response):
        token = request.cookies.get("lbv_csrf")
        with transaction(True) as db:
            session = db.get(Session, digest(request.cookies.get("lbv_session", "")))
            if not token or (session and digest(token) != session.csrf_hash):
                token = secrets.token_urlsafe(32)
                if session:
                    session.csrf_hash = digest(token)
        cookie(response, "lbv_csrf", token, False)
        if not request.cookies.get("lbv_guest"):
            cookie(response, "lbv_guest", uid())
        return {"csrfToken": token}

    @app.post("/api/auth/register", status_code=201)
    def register(data: Registration, request: Request, response: Response):
        limit(request, data.email)
        password_hash = HASHER.hash(data.password)
        try:
            with transaction(True) as db:
                user = User(email=data.email.lower(), name=data.name, password_hash=password_hash)
                db.add(user)
                db.flush()
                login_session(db, response, user)
                return account(user)
        except IntegrityError:
            raise HTTPException(409)

    @app.post("/api/auth/admin-login")
    @app.post("/api/auth/login")
    def login(data: Credentials, request: Request, response: Response):
        limit(request, data.email)
        with transaction(True) as db:
            user = db.scalar(select(User).where(User.email == data.email.lower()))
            try:
                valid = HASHER.verify(user.password_hash if user else DUMMY_HASH, data.password)
            except VerificationError:
                valid = False
            if not valid or not user or user.locked or user.deleted:
                raise HTTPException(401)
            if request.url.path.endswith("admin-login") and user.role != "admin":
                raise HTTPException(403)
            old = request.cookies.get("lbv_session", "")
            db.execute(delete(Session).where(Session.token_hash == digest(old)))
            login_session(db, response, user)
            return account(user)

    @app.get("/api/auth/session")
    def session_status(request: Request):
        """Return session state with HTTP 200 for guests to avoid 401 console noise on boot."""
        with transaction() as db:
            try:
                user = current(db, request, optional=True)
            except HTTPException:
                user = None
            return {"authenticated": user is not None, "account": account(user) if user else None}

    @app.get("/api/auth/me")
    def me(request: Request):
        with transaction() as db:
            return account(current(db, request))

    @app.patch("/api/auth/me")
    def profile(data: Profile, request: Request):
        with transaction(True) as db:
            user = current(db, request, lock=True)
            user.name = data.name
            return account(user)

    @app.post("/api/auth/logout", status_code=204)
    def logout(request: Request, response: Response):
        with transaction(True) as db:
            current(db, request)
            db.execute(delete(Session).where(Session.token_hash == digest(request.cookies.get("lbv_session", ""))))
        response.delete_cookie("lbv_session", path="/")
        response.delete_cookie("lbv_csrf", path="/")

    @app.post("/api/auth/change-password", status_code=204)
    def password(data: Password, request: Request, response: Response):
        with transaction(True) as db:
            user = current(db, request, lock=True)
            try:
                HASHER.verify(user.password_hash, data.currentPassword)
            except VerificationError:
                raise HTTPException(401)
            user.password_hash = HASHER.hash(data.password)
            db.execute(delete(Session).where(Session.user_id == user.id))
            db.add(Audit(actor=user.id, action="password_changed_sessions_revoked", details={}))
        response.delete_cookie("lbv_session", path="/")

    @app.get("/api/models")
    def models():
        return runner.catalog()

    @app.get("/api/market/spot")
    def market_spot():
        return spot_quote()

    @app.get("/api/models/evaluation")
    def evaluations():
        return runner.evaluations() if hasattr(runner, "evaluations") else []

    @app.get("/api/gold/history")
    def history():
        if hasattr(runner, "history"):
            return runner.history()
        raise HTTPException(503, "DATASET_NOT_READY")

    @app.get("/api/models/dataset")
    def dataset():
        if not hasattr(runner, "dataset"):
            raise HTTPException(503, "DATASET_NOT_READY")
        return runner.dataset()

    @app.get("/api/gold/latest-close")
    def latest_close():
        if not hasattr(runner, "latest_close"):
            raise HTTPException(503, "DATASET_NOT_READY")
        return runner.latest_close()

    @app.get("/api/admin/data/raw/{filename}")
    def raw_download(filename: str, request: Request):
        with transaction() as db:
            admin(db, request)
        metadata = runner.dataset() if hasattr(runner, "dataset") else {}
        entry = next((x for x in metadata.get("raw_files", []) if x["name"] == filename), None)
        root = Path("data/raw").resolve()
        path = (root / filename).resolve()
        if not entry or not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404)
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise HTTPException(409)
        return FileResponse(path, filename=filename, media_type="text/csv")

    @app.post("/api/predict")
    def predict(data: Forecast, request: Request):
        key = key_of(request)
        fingerprint = digest(json.dumps(data.model_dump(), sort_keys=True))
        with transaction() as db:
            owner, user = identity(db, request)
            item = previous(db, owner, "predict", key, fingerprint)
            if item:
                return db.get(Prediction, item.result_id).payload
            ids = data.modelIds
            if len(set(ids)) != len(ids) or any(x not in MODELS for x in ids):
                raise HTTPException(422)
            role = user.role if user else "guest"
            if (role == "user" and len(ids) not in {1, 3}):
                raise HTTPException(422)
            if role == "guest" and (ids != ["LightGBM"] or data.horizon != 1 or data.requested_horizon != "sessions"):
                raise HTTPException(403)
            cost = sum(MODEL_TOKEN_COST[m] for m in ids) if role == "user" else 0
        # Expensive inference runs outside the DB transaction. No charge on failure.
        result = runner.prepare(data.model_dump())
        with transaction(True) as db:
            locked_owner, user = identity(db, request, lock=True)
            if locked_owner != owner or (user.role if user else "guest") != role:
                raise HTTPException(409)
            item = previous(db, owner, "predict", key, fingerprint)
            if item:
                return db.get(Prediction, item.result_id).payload
            if user and user.balance < cost:
                raise HTTPException(402)
            if not user:
                day = now().replace(tzinfo=timezone.utc).astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).date().isoformat()
                quota = digest(request.client.host if request.client else "unknown") + ":" + day
                if db.get(GuestQuota, quota):
                    raise HTTPException(429)
                db.add(GuestQuota(id=quota))
            prediction_id = uid()
            result = {**result, "id": prediction_id, "userId": owner, "cost": cost,
                      "createdAt": now().isoformat() + "Z", "demonstration": False}
            db.add(Prediction(id=prediction_id, owner=owner, payload=result))
            if user:
                user.balance -= cost
                if cost:
                    db.add(Ledger(user_id=user.id, delta=-cost, reason="prediction", reference=prediction_id))
            db.add(Idempotency(owner=owner, operation="predict", key=key,
                               fingerprint=fingerprint, result_id=prediction_id))
            db.add(Audit(actor=owner, action="prediction_completed", details={"predictionId": prediction_id, "cost": cost}))
            return result

    @app.get("/api/predict/status/{key}")
    def status(key: str, request: Request):
        with transaction() as db:
            owner, _ = identity(db, request)
            item = previous(db, owner, "predict", key)
            if item:
                return {"status": "completed", "result": db.get(Prediction, item.result_id).payload}
            # Unknown/failed requests can be retried with the SAME key safely. There is no background job.
            return {"status": "not_found"}

    @app.get("/api/predictions")
    def predictions(request: Request):
        with transaction() as db:
            user = current(db, request)
            items = [p.payload for p in db.scalars(select(Prediction).where(Prediction.owner == user.id))]
            items.sort(key=lambda x: x.get("createdAt", ""), reverse=True)
            return items

    @app.get("/api/predictions/{id}")
    def prediction_detail(id: str, request: Request):
        with transaction() as db:
            user = current(db, request)
            item = db.get(Prediction, id)
            if not item or item.owner != user.id:
                raise HTTPException(404)
            return item.payload

    @app.get("/api/billing/capabilities")
    def billing_capabilities():
        return {"realPayments": False, "localSimulator": bool(settings.sandbox_secret)}

    @app.post("/api/billing/orders", status_code=201)
    def new_order(data: Topup, request: Request):
        if data.amount % 5000:
            raise HTTPException(422)
        key = key_of(request)
        with transaction(True) as db:
            user = current(db, request, lock=True)
            if not settings.sandbox_secret:
                raise HTTPException(503, "PAYMENTS_NOT_READY")
            fingerprint = digest(json.dumps(data.model_dump(), sort_keys=True))
            previous_order = previous(db, user.id, "topup", key, fingerprint)
            if previous_order:
                return order_json(db.get(Order, previous_order.result_id))
            order = Order(user_id=user.id, amount=data.amount, tokens=data.amount // 5000,
                          method=data.method)
            db.add(order)
            db.flush()
            db.add(Idempotency(owner=user.id, operation="topup", key=key,
                               fingerprint=fingerprint, result_id=order.id))
            db.add(Audit(actor=user.id, action="local_simulator_order_created", details={"orderId": order.id}))
            return order_json(order)

    @app.post("/api/billing/sandbox-notification")
    async def sandbox_notification(request: Request):
        # This is our own simulator protocol, NOT a MoMo/bank sandbox integration.
        if not settings.sandbox_secret:
            raise HTTPException(503)
        raw = await request.body()
        if len(raw) > 4096:
            raise HTTPException(422)
        signature = hmac.new(settings.sandbox_secret.encode(), raw, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, request.headers.get("x-sandbox-signature", "")):
            raise HTTPException(403)
        try:
            event = SandboxEvent.model_validate_json(raw)
        except ValueError:
            raise HTTPException(422)
        if event.merchant != settings.sandbox_merchant or abs(now().replace(tzinfo=timezone.utc).timestamp() - event.timestamp) > 300:
            raise HTTPException(403)
        with transaction(True) as db:
            order = db.scalar(select(Order).where(Order.id == event.orderId).with_for_update())
            if order is None:
                raise HTTPException(404)
            if order.amount != event.amount:
                raise HTTPException(409)
            reference = "sandbox:" + event.transactionId
            receipt = db.scalar(select(Ledger).where(Ledger.reference == reference))
            if receipt and (receipt.reason != "sandbox_topup:" + order.id or receipt.user_id != order.user_id):
                raise HTTPException(409)
            if order.status != "pending":
                if order.status == event.status and (event.status != "paid" or receipt):
                    return {"status": order.status}
                raise HTTPException(409)
            if now() - order.created_at > timedelta(minutes=30):
                order.status = "expired"
                db.add(Audit(actor="local-simulator", action="late_payment_reconciliation_required", details={"orderId": order.id}))
                return {"status": "expired"}
            if event.status == "paid":
                user = db.scalar(select(User).where(User.id == order.user_id).with_for_update())
                user.balance += order.tokens
                db.add(Ledger(user_id=user.id, delta=order.tokens, reason="sandbox_topup:" + order.id, reference=reference))
            order.status = event.status
            db.add(Audit(actor="local-simulator", action="sandbox_payment_" + event.status,
                         details={"orderId": order.id, "transactionId": event.transactionId}))
            return {"status": order.status}

    @app.get("/api/billing/orders")
    def orders(request: Request):
        with transaction() as db:
            user = current(db, request)
            return [order_json(x) for x in db.scalars(select(Order).where(Order.user_id == user.id))]

    @app.get("/api/billing/orders/{id}")
    def order_detail(id: str, request: Request):
        with transaction() as db:
            user = current(db, request)
            item = db.get(Order, id)
            if not item or item.user_id != user.id:
                raise HTTPException(404)
            return order_json(item)

    @app.get("/api/billing/transactions")
    def transactions(request: Request):
        with transaction() as db:
            user = current(db, request)
            return [{"id": x.id, "userId": x.user_id, "delta": x.delta, "reason": x.reason,
                     "reference": x.reference, "createdAt": x.created_at.isoformat() + "Z"}
                    for x in db.scalars(select(Ledger).where(Ledger.user_id == user.id).order_by(Ledger.created_at.desc()))]

    @app.get("/api/admin/users")
    def users(request: Request):
        with transaction() as db:
            admin(db, request)
            return [account(x) for x in db.scalars(select(User).where(User.deleted == False).limit(100))]

    @app.post("/api/admin/users", status_code=201)
    def create_user(data: AdminCreate, request: Request):
        with transaction(True) as db:
            actor = admin(db, request)
            target = User(email=data.email.lower(), name=data.name, role=data.role,
                          password_hash=HASHER.hash(data.password))
            db.add(target)
            db.flush()
            db.add(Audit(actor=actor.id, action="admin_user_created", details={"userId": target.id, "role": target.role}))
            return account(target)

    @app.delete("/api/admin/users/{id}", status_code=204)
    def delete_user(id: str, request: Request):
        with transaction(True) as db:
            admins = list(db.scalars(select(User).where(User.role == "admin").order_by(User.id).with_for_update()))
            actor = admin(db, request)
            target = db.scalar(select(User).where(User.id == id).with_for_update())
            if not target:
                raise HTTPException(404)
            if target.id == actor.id or (target.role == "admin" and len([u for u in admins if not u.locked and not u.deleted]) <= 1):
                raise HTTPException(409)
            if not target.deleted:
                target.deleted, target.locked = True, True
                db.execute(delete(Session).where(Session.user_id == id))
                db.add(Audit(actor=actor.id, action="admin_user_deleted", details={"userId": id, "accounting_preserved": True}))

    @app.get("/api/admin/audit")
    def audit(request: Request):
        with transaction() as db:
            admin(db, request)
            return [{"id": x.id, "actor": x.actor, "action": x.action,
                     "details": x.details, "createdAt": x.created_at.isoformat() + "Z"}
                    for x in db.scalars(select(Audit).order_by(Audit.created_at.desc()).limit(100))]

    @app.patch("/api/admin/users/{id}")
    def edit_user(id: str, data: AdminUser, request: Request):
        with transaction(True) as db:
            # Serialize administrator lifecycle changes in a consistent row order.
            admins = list(db.scalars(select(User).where(User.role == "admin").order_by(User.id).with_for_update()))
            actor = admin(db, request)
            target = db.scalar(select(User).where(User.id == id).with_for_update())
            if not target or target.deleted:
                raise HTTPException(404)
            changes = data.model_dump(exclude_unset=True)
            if not changes or any(v is None for v in changes.values()):
                raise HTTPException(422)
            disabling = changes.get("locked", False) or changes.get("role", target.role) != "admin"
            if target.role == "admin" and disabling:
                if target.id == actor.id or len([x for x in admins if not x.locked and not x.deleted]) <= 1:
                    raise HTTPException(409)
            if "email" in changes:
                changes["email"] = changes["email"].lower()
            role_changed = "role" in changes and changes["role"] != target.role
            for key, value in changes.items():
                setattr(target, key, value)
            if role_changed or changes.get("locked"):
                db.execute(delete(Session).where(Session.user_id == target.id))
            db.add(Audit(actor=actor.id, action="admin_user_updated", details={"userId": id, "fields": sorted(changes)}))
            db.flush()
            return account(target)

    @app.post("/api/admin/users/{id}/tokens")
    def adjust_tokens(id: str, data: Adjustment, request: Request):
        key = key_of(request)
        if data.delta == 0:
            raise HTTPException(422)
        with transaction(True) as db:
            actor = admin(db, request)
            target = db.scalar(select(User).where(User.id == id).with_for_update())
            if not target or target.deleted:
                raise HTTPException(404)
            fingerprint = digest(json.dumps({"userId": id, **data.model_dump()}, sort_keys=True))
            item = previous(db, actor.id, "adjustment", key, fingerprint)
            if item:
                return {"transactionId": item.result_id, "account": account(target)}
            if target.balance + data.delta < 0:
                raise HTTPException(402)
            ledger = Ledger(user_id=id, delta=data.delta, reason="Admin: " + data.reason, reference="adjust:" + uid())
            target.balance += data.delta
            db.add(ledger)
            db.flush()
            db.add(Idempotency(owner=actor.id, operation="adjustment", key=key, fingerprint=fingerprint, result_id=ledger.id))
            db.add(Audit(actor=actor.id, action="admin_token_adjustment", details={"userId": id,
                "delta": data.delta, "reason": data.reason, "transactionId": ledger.id}))
            return {"transactionId": ledger.id, "account": account(target)}

    @app.get("/api/admin/predictions")
    def admin_predictions(request: Request):
        with transaction() as db:
            admin(db, request)
            return [x.payload for x in db.scalars(select(Prediction).limit(100))]

    @app.get("/api/admin/topups")
    def admin_topups(request: Request):
        with transaction() as db:
            admin(db, request)
            return [order_json(x) for x in db.scalars(select(Order).order_by(Order.created_at.desc()).limit(100))]

    if settings.serve_frontend:
        dist = Path(__file__).resolve().parent.parent / "dist"
        if not (dist / "index.html").is_file():
            raise ValueError("Build frontend before enabling SERVE_FRONTEND")
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404)
            candidate = (dist / path).resolve()
            if not candidate.is_relative_to(dist.resolve()) or any(part.startswith(".") for part in Path(path).parts):
                raise HTTPException(404)
            if path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
