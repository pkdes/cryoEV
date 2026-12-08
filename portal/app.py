"""
CryoEV portal, P1 shell (admin only, tailnet): one address, one sign-in, one look. Spec: P1_SHELL_SPEC.md (private).

    python -m portal.app --host 127.0.0.1 --port 8770 [--registry <dir>] [--review-upstream http://127.0.0.1:8766]
        [--review-package <dir with .review_key>] [--roster <path>] [--state-dir <path>] [--origin <url> ...]
    python -m portal.app --auth access --port 8448 [--access-config <path>] [same options]

Two sign-in modes, one app, never mixed on one port (--auth):
  key     (default) key links -> session cookie (portal/auth.py); tailnet. A Cf-Access-Jwt-Assertion header is ignored.
  access  Cloudflare Access (portal/access.py): ONLY the verified Cf-Access-Jwt-Assertion JWT counts; its email must
          be one active roster person's. Binds 127.0.0.1 and [::1] (cloudflared in front). /login answers 404, session
          cookies are ignored, admins are refused unless CJ_ACCESS_ADMIN=on, sandbox links are hidden, the bar gets a
          Sign out link (/cdn-cgi/access/logout), and writes need Origin = https://<configured host>.

Routes (everything except OPEN needs a session; see Gate):
  /                      home: platform status from <registry>/live/live.json + module cards from modules.json
  /about                 About CryoEV (every signed-in role): text from a private JSON file outside the repo
                         ($CJ_ABOUT_FILE, default ~/.cryoev/about.json; keys platform, credit, support, cite);
                         missing -> "[not set yet]" placeholders. Never under static/ (served without sign-in)
  /changes               What changed (every signed-in role): the repo's CHANGELOG.md ($CJ_CHANGELOG_FILE overrides)
                         as escaped HTML (render_changelog: headings, bullets, **bold**, `code`; no raw HTML)
  /login?k=<key>         key link -> session cookie -> relative redirect to /
  /healthz               {"ok": true}
  /cj/cj.css, brand.json, header.js, live.js, review.js, modules.json, me.json     the shell's own files
  /cj/cryoev_client.py   the one-file agent API client (client/cryoev_client.py; signed-in download, docs/API.md)
  /cj/version.json       {"version": the portal's stamp, "review_page": {"version", "updated"} of the real review
                         package's index.html, "review_tool": the same for the repo's review tool (prediction
                         packages)}: PAGE_VERSION parsed from the page ("unknown" without it) + the file's mtime
  /history/history.html, /history/live/live.json               served from the registry folder (allowlist only);
                         history.html gets the cj.css / header.js include lines before </head> (file untouched).
                         A hidden "classic" page: not in the nav, linked from home's footer.
  /review/               the review shell: the bar + a full-height same-origin iframe of /review/app/ (its query,
                         minus any k, goes into the iframe's src; review.js mirrors the frame's URL back)
  /review/app/*          proxy to the real review server (portal/proxy.py), upstream path = the part after /review/app
  /review/<pkg_id>/      a prediction review package (pred_ps_<8 digits>_<6 hex>) in the same shell; its tool at
                         /review/<pkg_id>/app/... -> <pred upstream>/<pkg_id>/... with the package's own key; owner or
                         admin only (pred_mount). Anything else under /review/ -> 404
                         Round 13: a server-rendered switcher strip above the frame on /review/<pkg>/ (and on
                         /review/ only with CJ_REVIEW_STRIP_CORE on), built off the event loop within STRIP_BUDGET_S;
                         any error or timeout = no strip. A blind audit's owner can't PUT edits / POST group (403)
The sandbox is NOT proxied (it shares the real package's localStorage key); modules.json links out to :8443.
Roles: plug-in modules declare ROLES (portal/modules); the core pages start from CORE_ROLES (review, history: admin)
and a valid modules.json entry may replace one (manifest_rules; fail closed). The rules are read once at start (an
unreadable modules.json stops the portal; a role change needs a restart). The Gate answers 403 to any other role.
A top-level document GET of /review/app/ (a copied tool link) answers 302 /review/?<query minus k>.

Agent API (round 10 #60, docs/API.md): `Authorization: Bearer cev_...` (portal/auth.py TokenStore, one shared store)
opens ONLY the exact (GET, route template) pairs in BEARER_ROUTES, existing JSON read routes; everything else answers
401 with no cookie fallback, and cookies (and the Authorization header) are dropped from the request before the app
sees it. The person's role is capped at advanced (BEARER_ROLE_CAP), then the normal module rules and the handlers'
owner checks apply as for a browser. No Origin check (a browser never sends a bearer token by itself). scope
cj_auth = "bearer", cj_via = the token's agent, cj_scope = its scope. CJ_API=off refuses every bearer request (the
kill switch). The Cloudflare (access) door refuses bearer: the API is tailnet-only for now (a Cloudflare service
token comes next round); access_user is unchanged.
Write scope (round 11 #65): a "write" token also opens the exact pairs in BEARER_WRITE_ROUTES (upload, start a
prediction from a session, compute results, send feedback; never admin, review, Apply, Box, Roboflow or training).
A read token there gets 403 saying so; CJ_API_WRITE=off refuses them all (403; reads go on). Limits per PERSON across
all their tokens (WriteLimiter, in memory): WRITE_LIMIT POSTs per rolling hour (an upload's chunks count once), 429 +
Retry-After over it; one open agent upload and the active-set cap for every agent are the Predict module's
(portal/predict_parts: uploads.upload_start, create.check_active). No bearer route checks a form token: binding() is
"" for every bearer request, so one would be one shared token (portal/tests/test_agent_api.py guards it).

Defaults: --registry = data_utils.config.registry_root(); --review-package = the --package of the review_server.py
service with --port 8766 in the services config (registry_review_package; only when that config can't be read, the
one open revise job on port 8766 in the registry, never a pick among several), with a WARNING at start when the package in use isn't that
one; roster and state dir under %USERPROFILE%\\.cryoev (portal/auth.py).
uvicorn runs with its access log OFF and proxy headers OFF; the app writes its own access log with `k` redacted.

Audit (Admin > Recent actions): after every POST/PUT/DELETE/PATCH, done or refused, the Gate queues one line in
<state dir>/audit/portal.jsonl (portal/audit.py Writer: one worker thread, never blocks or raises): actor, a readable
action from AUDIT_LABELS (keyed by the matched route template), a safe id target, {"status"}. Upload chunks, review
saves / claims and gallery marks: the first per person x action x target per 10 min, then a counter line. Plus the
first sign-in per person per day on this door. main() removes CRYOEV_VIA / CRYOEV_FOR (registry/actor.strip_env).
Bearer requests: door portal.audit.API_DOOR, detail.via = the token's agent (sign-ins de-duplicated per agent).
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import errno
import html
import importlib.util
import json
import logging
import os
import re
import socket
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, unquote_plus, urlparse, urlsplit

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request, cookie_parser  # noqa: E402
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response  # noqa: E402
from starlette.routing import Match, Route  # noqa: E402

from data_utils import config as repo_config  # noqa: E402
from portal import audit as PA  # noqa: E402
from portal import auth as A  # noqa: E402
from portal import feedback_store as FEEDBACK  # noqa: E402
from portal import modules as M  # noqa: E402
from portal import proxy as P  # noqa: E402
from annotation import multi_review_server as MRS  # noqa: E402

OPEN = frozenset({"/login", "/cj/cj.css", "/cj/brand.json", "/healthz"})   # the ONLY routes without a session
UNSAFE = frozenset({"POST", "PUT", "DELETE", "PATCH"})                      # need Origin == this portal
# ---- the agent API (round 10 #60, docs/API.md): the ONLY (method, route template) pairs a bearer token opens. Exact
# templates of existing JSON read routes (the router's own match, never a path prefix); read-only tonight.
BEARER_ROUTES = frozenset({
    ("GET", "/cj/me.json"),
    ("GET", "/data/api/overview"), ("GET", "/data/api/search"), ("GET", "/data/api/list/{kind}"),
    ("GET", "/data/api/{kind}/{eid}"), ("GET", "/data/api/lineage/{kind}/{eid}"), ("GET", "/data/api/lineage/graph"),
    ("GET", "/predict/api/mine"), ("GET", "/predict/api/set/{ps}"),
    ("GET", "/results/{ps}/api/status"),
    ("GET", "/jobs/api/summary"),
})
# ---- write scope (round 11 #65): the ONLY extra pairs a "write" token opens. Exact templates again; the GETs are the
# upload's state, the create's progress (polled), the session form (?json=1 only: its sig and samples, which a POST
# of it needs) and an agent's own raw conversion (polled; its tiles' key when done); they are never counted as writes.
# On the upload and conversion routes an agent reaches only what it made itself (owner_via / made_via).
BEARER_WRITE_ROUTES = frozenset({
    ("POST", "/predict/api/upload"), ("POST", "/predict/api/upload/{uid}/file"),
    ("POST", "/predict/api/upload/{uid}/create"), ("POST", "/predict/api/upload/{uid}/cancel"),
    ("GET", "/predict/api/upload/{uid}"), ("GET", "/predict/api/preparing/{tid}"),
    ("POST", "/predict/api/box/list"), ("POST", "/predict/api/upload/{uid}/box"),   # raw from Box (allowlisted people)
    ("GET", "/predict/new/session/{key}/"), ("POST", "/predict/new/session/{key}/"),
    ("GET", "/predict/api/convert/{cid}"),
    ("POST", "/results/{ps}/compute"),
    ("POST", "/feedback/"),
})
BEARER_ONCE_PER = {"/predict/api/upload/{uid}/file": "uid"}   # counted once per this path parameter (an upload)
BEARER_ROLE_CAP = {"admin": "advanced"}       # an agent never acts as an admin
API_ENV = "CJ_API"                            # off / 0 / false / no: every bearer request refused (the kill switch)
API_WRITE_ENV = "CJ_API_WRITE"                # off / 0 / false / no: every write-scope route refused (reads go on)
WRITE_LIMIT = A.WRITE_LIMIT                   # bearer writes per person per rolling WRITE_WINDOW_S, across tokens
WRITE_WINDOW_S = 3600.0
API_DOCS = "See docs/API.md."
API_TAILNET_ONLY = ("API is tailnet-only for now: use the portal's Tailscale address. Agent tokens are not accepted "
                    "through the Cloudflare sign-in yet.")
SECURITY_HEADERS = ((b"x-content-type-options", b"nosniff"), (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"same-origin"))
INCLUDES = b'<link rel="stylesheet" href="/cj/cj.css">\n<script src="/cj/header.js" defer></script>\n'
STATIC = {"cj.css": "text/css; charset=utf-8", "header.js": "text/javascript; charset=utf-8",
          "live.js": "text/javascript; charset=utf-8", "review.js": "text/javascript; charset=utf-8",
          "brand.json": "application/json"}
GUEST_WARN_S = 600.0              # round 17: one refusal warning per guest email per 10 min
GUEST_WARN_MAX = 2048
GUEST_EDIT_MAX = 1 << 20          # a guest's PUT api/edits body, read in full before it is rebuilt
GUEST_JOIN_RETRY_S = 300.0        # a failed guest join is not retried for this long (per package and guest)
REVIEW_BASE = "/review"           # the real review: shell at /review/, tool proxied at /review/app/
MANIFEST = HERE / "modules.json"
CORE_ROLES = {"/review": ("admin",), "/history": ("admin",)}   # built-in defaults; modules.json may only replace
                                                                # one with a valid entry (manifest_rules)
CORE_IDS = {"/review": "review", "/history": "history"}       # the only entry that may set each core prefix
PRED_PORT = 8767                                              # annotation/multi_review_server.py
# review package ids the multi server serves: prediction (pred_ps_*) and lab / compare (lab_*); never "app"
PRED_ID_RE = re.compile(r"^(?:pred_ps_\d{8}_[0-9a-f]{6}|pred_obj_[a-z0-9][a-z0-9_]{0,40}_[0-9a-f]{4}"
                        r"|lab_[A-Za-z0-9][A-Za-z0-9_.-]{0,100})\Z")      # pred_obj_: object sets (round 14)
OWNER_PATH_RE = re.compile(r"^/review/(?!app(?:/|$))[^/]+(?:/|$)")   # /review/<pkg id>...: owner-checked routes
TPL_RE = re.compile(r"\{\{(\w+)\}\}")
# module icons (24 x 24, stroked; design direction A)
ICONS = {
    "home": '<path d="M4 11l8-7 8 7"/><path d="M6 10v10h12V10"/>',
    "data": '<ellipse cx="12" cy="6" rx="7" ry="2.6"/><path d="M5 6v12c0 1.4 3.1 2.6 7 2.6s7-1.2 7-2.6V6"/>'
            '<path d="M5 12c0 1.4 3.1 2.6 7 2.6s7-1.2 7-2.6"/>',
    "jobs": '<path d="M9 6h11M9 12h11M9 18h11"/><circle cx="5" cy="6" r="1.3"/><circle cx="5" cy="12" r="1.3"/>'
            '<circle cx="5" cy="18" r="1.3"/>',
    "history": '<circle cx="6" cy="6" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="13" r="2"/>'
               '<path d="M6 8v8M8 6h3a5 5 0 015 5v0"/>',
    "review": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="5.5" stroke-dasharray="2 2"/>'
              '<path d="M9.5 12.2l1.8 1.8 3.4-3.6"/>',
    "sandbox": '<rect x="4" y="4" width="16" height="16" rx="2" stroke-dasharray="3 2.2"/><path d="M9 15l6-6M10 9h5v5"/>',
    "predict": '<path d="M12 15V4M8 8l4-4 4 4M4 14v6h16v-6"/>',
    "gallery": '<rect x="4" y="4" width="7" height="7" rx="1.2"/><rect x="13" y="4" width="7" height="7" rx="1.2"/>'
               '<rect x="4" y="13" width="7" height="7" rx="1.2"/><path d="M13 20l3.2-4.2 2.2 2.4 1.6-2.2"/>',
    "results": '<path d="M5 20v-8M10 20V5M15 20v-6M20 20v-10"/>',
    "reviews": '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M8 9.5l1.5 1.5L12 8.5M14 10h3M8 15.5l1.5 1.5 2.5-2.5M14 16h3"/>',
    "train": '<path d="M19.5 13a7.5 7.5 0 01-13.3 4.2M4.5 11a7.5 7.5 0 0113.3-4.2"/><path d="M18 3.5v3.5h-3.5M6 20.5V17h3.5"/>',
    "admin": '<path d="M12 3l7 3v5.5c0 4.3-2.9 7.6-7 9.5-4.1-1.9-7-5.2-7-9.5V6z"/><path d="M9.5 12l1.8 1.8 3.4-3.5"/>',
}
EXT_ICON = '<svg class="cj-ext" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 16L16 8M10 8h6v6"/></svg>'
REVIEW_PORT = 8766
# ---- the review switcher strip (round 13): server-rendered above the review tool's frame, never JS. Built off the
# event loop in its own small pool with a time budget; any error or timeout = no strip (the page never fails for it)
STRIP_CORE_ENV = "CJ_REVIEW_STRIP_CORE"     # on / 1 / true / yes: the strip on /review/ (the core package) too
STRIP_BUDGET_S = 0.3
STRIP_PER_GROUP = 8
STRIP_KIND = {"prediction": "Prediction", "label_review": "Label set", "audit": "Audit", "sandbox": "Practice"}
STRIP_STATUS = {"finished": "Finished", "applied": "Applied"}      # shown on a dropdown item; open ones need no chip
_STRIP_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="cj-strip")
_STRIP_SLOTS = threading.BoundedSemaphore(2)   # strips building at once; none free = no strip, at once (never queued)
# ---- the audit owner can't decide cards (round 13): the owner of a compare package whose review_package.json has no
# purpose "revise" (a blind audit) may only read, and claim a card; every other write to the tool is refused
AUDIT_OWNER_WRITES = frozenset({("POST", "api/claim")})   # the ONLY writes an audit owner may make (an allowlist)
AUDIT_OWNER_REFUSED = ("You made this blind audit, so you can't decide its cards: the reviewers do. "
                       "You can still look at it.")
PUBLIC_PORTS = {"", "443", "8443", "8445", "8446"}   # tailscale serve's https ports (links use https there)
HOST_RE = re.compile(r"[A-Za-z0-9.-]{1,253}|\[[0-9A-Fa-f:.]{2,45}\]")
AUTH_MODES = ("key", "access")       # key links (tailnet) | Cloudflare Access JWT (portal/access.py); never mixed
KEY_PORT = 8770
ACCESS_PORT = 8448
ACCESS_SIGN_IN = ("This address is reached through the lab's Cloudflare sign-in. If you signed in and still see this, "
                  "ask the admin to add your email to the portal.")
# ---- the Gate's audit catch-all (round 9 #17): one line per POST/PUT/DELETE/PATCH, successful or refused. The action
# is a readable name keyed by the matched route TEMPLATE (never the request path); the target is a safe id path
# parameter only (AUDIT_IDS, SAFE_ID_RE); detail = {"status"}. Never a body, key, token, cookie or session id.
_CONVERT = (("stop", "stopped"), ("retry", "retried"), ("inputs", "inputs changed"), ("stitch", "stitch run"),
            ("register", "registration run"), ("details", "details edited"), ("preview", "preview made"),
            ("reconvert", "reconverted"))
AUDIT_LABELS = {      # route template -> (action, frequent: first per 10 min written, then counted)
    "/apply/preview": ("apply preview", False),
    "/apply/run": ("label set applied", False),
    "/reviews/start/build": ("review build started", False),
    "/reviews/{pkg_id}/reviewers": ("reviewers changed", False),
    "/reviews/start/objects": ("object set built", False),
    "/reviews/{pkg_id}/close": ("object set closed", False),
    "/reviews/{pkg_id}/done": ("review marked done", False),
    "/reviews/{pkg_id}/reopen": ("review reopened", False),
    "/train/collapse": ("dataset derived (collapse)", False),
    "/results/{ps}/recipe": ("results recomputed (recipe)", False),
    "/predict/api/upload":("upload started", False),
    "/predict/api/upload/{uid}/file": ("upload chunk", True),
    "/predict/api/upload/{uid}/create": ("prediction set created", False),
    "/predict/api/upload/{uid}/cancel": ("upload cancelled", False),
    "/predict/api/box/list": ("Box folder listed", False),
    "/predict/api/upload/{uid}/box": ("raw pulled from Box", False),
    "/predict/new/upload/": ("prediction set created", False),
    "/predict/new/session/{key}/": ("prediction set created", False),
    "/predict/new/raw/": ("conversion started", False),
    "/predict/new/raw/sessions/{key}/": ("conversion started", False),
    "/predict/preparing/{tid}/retry": ("prediction set retried", False),
    "/predict/{ps}/start": ("prediction set started", False),
    "/predict/{ps}/rename": ("prediction set renamed", False),
    "/predict/{ps}/review": ("review package made", False),
    "/predict/{ps}/results": ("results requested", False),
    **{f"/predict/convert/{{cid}}/{a}": (f"conversion {w}", False) for a, w in _CONVERT},
    "/results/{ps}/compute": ("results computed", False),
    "/gallery/{cid}/api/event": ("gallery mark", True),
    "/feedback/": ("feedback filed", False),
    "/feedback/{rid:int}/status": ("feedback status changed", False),
    "/feedback/{rid:int}/reply": ("feedback reply", False),
    "/data/session/{eid}/details": ("session details edited", False),
    "/train/check": ("training checked", False),
    "/train/queue": ("training queued", False),
    "/jobs/api/cancel": ("job cancel", False),
    "/jobs/api/release": ("job release", False),
    "/admin/people/add": ("person added", False),
    "/admin/people/role": ("role changed", False),
    "/admin/people/email": ("sign-in email changed", False),
    "/admin/people/key": ("key link made", False),
    "/admin/people/revoke": ("person revoked", False),
    "/admin/people/token-revoke": ("agent token revoked", False),
    "/account/tokens/new": ("agent token made", False),
    "/account/tokens/revoke": ("agent token revoked", False),
    "/admin/predict/label": ("Predict session renamed", False),
    "/admin/predict/show": ("Predict session shown / hidden", False),
    "/review/{rest:path}": ("review write (no such page)", False),
}
REVIEW_TOOL_TEMPLATES = frozenset({"/review/app/{path:path}", "/review/{pkg_id}/app/{path:path}"})
REVIEW_TOOL_ACTIONS = {"api/edits": ("review save", True), "api/claim": ("review claim", True)}   # review_server.py
# routes whose handler writes its own, richer line on success: the catch-all logs them only when refused / failed
SELF_LOGGED = frozenset({"/admin/people/add", "/admin/people/role", "/admin/people/email", "/admin/people/key",
                         "/admin/people/revoke", "/admin/predict/label", "/admin/predict/show", "/jobs/api/cancel",
                         "/jobs/api/release", "/train/queue", "/admin/people/token-revoke", "/account/tokens/new",
                         "/account/tokens/revoke", "/apply/preview",
                         "/apply/run", "/reviews/start/build", "/reviews/{pkg_id}/reviewers",
                         "/reviews/start/objects", "/train/collapse",
                         "/reviews/{pkg_id}/close", "/reviews/{pkg_id}/done", "/reviews/{pkg_id}/reopen"})
AUDIT_IDS = ("ps", "pkg_id", "cid", "rid", "eid", "uid", "tid")      # the only path parameters a line may carry
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
SWEEP_S = 60.0                                                       # close due 10-min windows this often
ABOUT_ENV = "CJ_ABOUT_FILE"                                          # /about's private text (never under static/)
ABOUT_KEYS = (("platform", "The platform"), ("credit", "Who builds it"), ("support", "Support"),
              ("cite", "How to cite"))
ABOUT_UNSET = "[not set yet]"
CHANGELOG_ENV = "CJ_CHANGELOG_FILE"                                  # /changes' source (default: REPO/CHANGELOG.md)
CLIENT_FILE = REPO / "client" / "cryoev_client.py"                 # served at /cj/cryoev_client.py (signed in)
PAGE_VERSION_RE = re.compile(r'\bPAGE_VERSION\s*=\s*"([0-9A-Za-z][0-9A-Za-z._-]{0,39})"')
log = logging.getLogger("cj")
access_log = logging.getLogger("cj.access")


@dataclass
class Config:
    registry: Path | None
    roster: Path
    state_dir: Path
    review_upstream: str = f"http://127.0.0.1:{REVIEW_PORT}"
    review_key: str | None = None
    review_package: Path | None = None
    origins: tuple = ()
    review_timeout: float = P.TIMEOUT_S
    max_body: int = P.MAX_BODY
    manifest: Path = MANIFEST
    pred_upstream: str = f"http://127.0.0.1:{PRED_PORT}"
    review_root: Path | None = None              # <CryoAI-laptop>/review: the prediction packages
    auth: str = "key"                            # AUTH_MODES
    access: object = None                        # portal.access.AccessConfig (access mode only)
    access_admin: bool | None = None             # admins via Cloudflare; None = env CJ_ACCESS_ADMIN ("on" only)
    tokens: Path | None = None                   # the agent token store (None = auth.default_tokens(): $CJ_AGENT_TOKENS
                                                 # or ~/.cryoev/agent_tokens.json, shared by every door)


# ---------------------------------------------------------------- helpers
def redact_query(qs: str) -> str:
    """The query string for logs: any `k` value replaced by ***."""
    return "&".join(("k=***" if unquote_plus(p.split("=", 1)[0]) == "k" else p) for p in qs.split("&") if p)


def header(scope, name: bytes) -> str | None:
    for k, v in scope.get("headers", []):
        if k.lower() == name:
            return v.decode("latin-1")
    return None


def origin_ok(scope, extra=()) -> bool:
    """Origin must be this portal's own origin (scheme://Host); http only for a loopback Host. No Origin = no."""
    origin = header(scope, b"origin")
    if not origin or origin == "null":
        return False
    if origin in extra:
        return True
    host = (header(scope, b"host") or "").lower()
    u = urlsplit(origin)
    if u.scheme not in ("https", "http") or u.path or not host:
        return False
    if u.scheme == "http" and (u.hostname or "") not in ("127.0.0.1", "localhost", "::1"):
        return False
    return u.netloc.lower() == host


def bearer_of(scope) -> str | None:
    """The token of the request's `Authorization: Bearer <token>`; None when no Authorization header says Bearer
    (any other scheme is ignored, as before); "" for a bearer header that is empty or not the only Authorization
    header (refused, never guessed)."""
    vals = [v.decode("latin-1").strip() for k, v in scope.get("headers", []) if k.lower() == b"authorization"]
    parts = [v.split(None, 1) for v in vals]            # the scheme ends at any whitespace (a tab too)
    bearers = [p for p in parts if p and p[0].lower() == "bearer"]
    if not bearers:
        return None
    if len(vals) != 1 or len(bearers[0]) != 2:
        return ""
    return bearers[0][1].strip()


def api_error(status: int, text: str) -> Response:
    """The bearer branch's refusals: JSON for an agent ({"error": text}), never the HTML page."""
    r = JSONResponse({"error": text}, status_code=status)
    r.headers["Cache-Control"] = "no-store"
    if status == 401:
        r.headers["WWW-Authenticate"] = 'Bearer realm="cryoev"'
    return r


OFF_WORDS = ("off", "0", "false", "no")       # a kill switch's "off", any case, spaces around ignored


def switch_off(name, env=None) -> bool:
    return str((os.environ if env is None else env).get(name) or "").strip().lower() in OFF_WORDS


def api_enabled(env=None) -> bool:
    return not switch_off(API_ENV, env)


def api_writes_enabled(env=None) -> bool:
    return not switch_off(API_WRITE_ENV, env)


class WriteLimiter:
    """Agent writes per PERSON (all their tokens together) in a rolling window: at most `limit` counted events per
    `window` s. An event with a `once` key (an upload's id, for its chunks) is counted the first time only, and a
    request whose key is already counted in the window always passes (the rest of that upload). In memory, per
    process: one portal process per door, and the access door refuses bearer."""

    def __init__(self, limit: int = WRITE_LIMIT, window: float = WRITE_WINDOW_S, clock=time.monotonic):
        self.limit, self.window, self.clock = int(limit), float(window), clock
        self._ev: dict = {}                       # person -> [(t, once key or None)], oldest first
        self._lock = threading.Lock()

    def take(self, person: str, once=None) -> float:
        """Count one write for `person`. -> 0.0 when allowed (counted), else the seconds until one is free again."""
        now = self.clock()
        with self._lock:
            ev = [e for e in self._ev.get(person, ()) if now - e[0] < self.window]
            self._ev[person] = ev
            if once is not None and any(k == once for _, k in ev):
                return 0.0
            if len(ev) >= self.limit:
                return max(1.0, self.window - (now - ev[0][0]))
            ev.append((now, once))
            for p in [p for p, v in self._ev.items() if not v or now - v[-1][0] >= self.window]:
                self._ev.pop(p, None)                      # people with nothing left in the window
            return 0.0


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def page(status: int, title: str, text: str) -> HTMLResponse:
    return P.error_page(status, title, text)


def dur(s) -> str:
    """Seconds -> '40 s' / '12 min' / '3 h 5 min' / '2 d 4 h' (as the history page's Live tab)."""
    if s is None:
        return "?"
    try:
        s = max(0, round(float(s)))
    except (TypeError, ValueError):
        return "?"
    if s < 60:
        return f"{s} s"
    m = round(s / 60)
    if m < 60:
        return f"{m} min"
    h, m = divmod(m, 60)
    if h < 48:
        return f"{h} h" + (f" {m} min" if m else "")
    return f"{h // 24} d {h % 24} h"


def snapshot_age(live) -> float | None:
    try:
        t = datetime.fromisoformat(str(live["generated_utc"]).replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - t).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


def is_stale(live) -> bool:
    age = snapshot_age(live)
    try:
        every = float(live.get("interval_s") or 30)
    except (TypeError, ValueError):
        every = 30.0
    return age is None or age > 3 * every


def external_href(mod: dict, host: str | None) -> str | None:
    """A module on its own port (the sandbox): https://<host>:<public_port> behind tailscale serve, else
    http://<host>:<local_port>. None for a Host header that is not a plain host name."""
    ext = mod.get("external") or {}
    if not host:
        return None
    name, _, port = host.rpartition(":") if not host.endswith("]") else (host, "", "")
    if not name:
        name, port = host, ""
    if not HOST_RE.fullmatch(name):
        return None
    path = ext.get("path") or "/"
    if port in PUBLIC_PORTS:
        return f"https://{name}:{int(ext['public_port'])}{path}"
    return f"http://{name}:{int(ext['local_port'])}{path}"


def _argv_value(argv, flag: str):
    """The value of `flag` (`--flag v` or `--flag=v`) in argv as given, else in its whole-command-line elements split
    (annotation/multi_review_server._tokens: quoted parts kept together)."""
    def find(tok):
        return next((b for a, b in zip(tok, tok[1:]) if a == flag), None) or next(
            (a.split("=", 1)[1] for a in tok if a.startswith(flag + "=")), None)
    return find(argv) or find(MRS._tokens([a for a in argv if MRS.SINGLE_RE.search(a) or flag in a]))


def services_review_package(port: int = REVIEW_PORT, environ=None) -> tuple:
    """(package Path or None, readable): the --package of the annotation/review_server.py service started with
    `--port <port>` in the services config (multi_review_server.services_config: $CRYOEV_SERVICES_CONFIG, else
    $CRYOEV_SERVICES, else ~/.cryoev/services.json; read only, never written). Parsed fail-closed as
    multi_review_server._parse_services: no file, unreadable, not JSON, no / empty services list, or any service whose
    argv isn't a list of strings -> (None, False), "can't be read". Readable but no such service, or two enabled
    services on that port with different packages -> (None, True). Disabled services count only when no enabled one
    matches. {repo}, %VARS% and ~ in the package are expanded; nothing on disk is touched."""
    path = MRS.services_config(environ)
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
        services = json.loads(text).get("services")
        if not isinstance(services, list) or not services:
            return None, False
    except (OSError, ValueError, UnicodeError, AttributeError):
        return None, False
    hits = []                                       # (enabled, package text)
    for svc in services:
        argv = svc.get("argv") if isinstance(svc, dict) else None
        if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
            return None, False
        if not any(MRS.SINGLE_RE.search(a) for a in argv) and not MRS.SINGLE_RE.search(" ".join(argv)):
            continue
        if str(_argv_value(argv, "--port") or "").strip() != str(port):
            continue
        pkg = _argv_value(argv, "--package")
        if not pkg or not pkg.strip() or pkg.startswith("-"):
            return None, False                      # a review server on that port with no readable package
        hits.append((svc.get("enabled", True) is not False, pkg.strip()))
    chosen = [p for on, p in hits if on] or [p for _, p in hits]
    paths = list(dict.fromkeys(os.path.expanduser(os.path.expandvars(p.replace("{repo}", str(REPO)))) for p in chosen))
    if len(paths) > 1:
        log.warning("services config: %d review servers on port %d with different packages; none is used", len(paths),
                    port)
        return None, True
    return (Path(paths[0]) if paths else None), True


def same_package(a, b) -> bool:
    """Two package paths name the same folder (text only: case and slashes normalised, nothing on disk touched)."""
    if a is None or b is None:
        return False
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def registry_review_package(registry: Path | None, port: int = REVIEW_PORT, environ=None) -> Path | None:
    """The real review package. First the services config: the review_server.py service with `--port <port>` -> its
    --package (services_review_package); a readable config is the answer, also when it has no such service (None).
    Only when the config can't be read: the ONE open revise job on `port` in the registry -> its review_package path,
    read through registry.store's current(); None (and a warning) when there are several, None when anything is
    missing. A newer lab_ package with its own revise job can never take /review/ over."""
    pkg, readable = services_review_package(port, environ)
    if readable:
        return pkg
    if registry is None or not Path(registry).is_dir():
        return None
    try:
        from registry import store as reg
        jobs = reg.current("job", Path(registry))
        pkgs = reg.current("review_package", Path(registry))
    except Exception as e:          # an unreadable registry must not stop the portal
        log.warning("registry not readable for the review package: %s", e)
        return None
    open_jobs = [j for j in jobs.values() if j.get("type") == "revise" and j.get("port") == port
                 and j.get("status") not in ("done", "cancelled") and j.get("package") in pkgs]
    if len(open_jobs) != 1:                         # none, or several: never guess which package /review/ is
        if open_jobs:
            log.warning("/review/ package: the services config can't be read and the registry has %d open revise jobs "
                        "on port %d; none is used (start the portal with --review-package)", len(open_jobs), port)
        return None
    path = pkgs[open_jobs[0]["package"]].get("path")
    return Path(path) if path else None


def audit_label(template, params, method) -> tuple:
    """-> (readable action, frequent) for a write on `template` (None = no route matched). The review tool's
    proxied writes are told apart by their API path (a fixed set), never logged as a path."""
    if template in REVIEW_TOOL_TEMPLATES:
        return REVIEW_TOOL_ACTIONS.get(str((params or {}).get("path") or "").strip("/"), ("review tool write", False))
    if template is None:
        return "write to an unknown address", False
    return AUDIT_LABELS.get(template, (f"{method} {template}", False))


def audit_target(params) -> str | None:
    """The first safe id among the path parameters (AUDIT_IDS, SAFE_ID_RE), else None. "#<n>" for a feedback id."""
    for k in AUDIT_IDS:
        v = (params or {}).get(k)
        if v is not None and SAFE_ID_RE.match(str(v)) and ".." not in str(v):
            return f"#{v}" if k == "rid" else str(v)
    return None


def about_path() -> Path:
    return Path(os.environ.get(ABOUT_ENV) or (Path.home() / ".cryoev" / "about.json"))


def render_about(doc, version: str) -> str:
    """/about's body: each ABOUT_KEYS text (escaped; blank lines = paragraphs), ABOUT_UNSET when missing."""
    doc = doc if isinstance(doc, dict) else {}
    secs = []
    for key, head in ABOUT_KEYS:
        v = doc.get(key)
        text = v.strip() if isinstance(v, str) else ""
        paras = [p.strip() for p in text.split("\n\n") if p.strip()] or [ABOUT_UNSET]
        body = "".join(f'<p{" class=cj-mut" if p == ABOUT_UNSET else ""}>{html.escape(p)}</p>' for p in paras)
        secs.append(f'<section class="cj-about-sec" data-key="{key}"><h2>{html.escape(head)}</h2>{body}</section>')
    return (f'<div class="cj-about"><h1>About CryoEV</h1>{"".join(secs)}'
            f'<p class="cj-mut cj-about-ver">Portal version: {html.escape(version)} · '
            '<a href="/changes">What changed (changelog)</a></p>'
            '<p class="cj-mut cj-about-ver"><a href="/account/">My account</a>: tokens for your own AI agent '
            '(read-only API).</p>'
            '<p class="cj-mut cj-about-ver">Only signed-in people see this page.</p></div>')


def changelog_path() -> Path:
    return Path(os.environ.get(CHANGELOG_ENV) or (REPO / "CHANGELOG.md"))


def _md_inline(text: str) -> str:
    """Escaped text with `code` and **bold** (the markers survive html.escape; nothing else becomes markup)."""
    if text.count("`") % 2:                         # an unpaired backtick: no code spans at all
        text = text.replace("`", "'")
    out = []
    for i, part in enumerate(text.split("`")):
        if i % 2:
            out.append(f"<code>{html.escape(part)}</code>")
        else:
            out.append(re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(part)))
    return "".join(out)


def render_changelog(md: str) -> str:
    """CHANGELOG.md -> HTML, in file order (newest first by convention). A tiny subset: #/##/### headings, "- "/"* "
    bullets, paragraphs (blank-line separated), **bold**, `code`. Every character of text is escaped: raw HTML in the
    file shows as text."""
    out, para, items = [], [], []

    def flush():
        if para:
            out.append(f"<p>{_md_inline(' '.join(para))}</p>")
            para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{_md_inline(t)}</li>" for t in items) + "</ul>")
            items.clear()
    for raw in md.splitlines():
        line = raw.strip()
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if not line:
            flush()
        elif m:
            flush()
            n = len(m.group(1)) + 1                     # # -> h2 (the page's own h1 is the title)
            out.append(f'<h{n} class="cj-chg-h{n}">{_md_inline(m.group(2))}</h{n}>')
        elif re.match(r"^[-*]\s+", line):
            if para:
                flush()
            items.append(re.sub(r"^[-*]\s+", "", line))
        elif items and raw[:1] in (" ", "\t"):      # a bullet's wrapped continuation line
            items[-1] += " " + line
        else:
            if items:
                flush()
            para.append(line)
    flush()
    return "".join(out)


_PAGE_VER_CACHE: dict = {}


def page_version(path: Path | None) -> dict:
    """{"version": PAGE_VERSION in the page (else "unknown"), "updated": the file's mtime "YYYY-MM-DD HH:MM" (None when
    there is no file)}. Re-read only when the file's mtime/size change (one stat per call). Never shows a path."""
    try:
        st = Path(path).stat()
    except (OSError, TypeError):
        return {"version": "unknown", "updated": None}
    key = str(path)
    hit = _PAGE_VER_CACHE.get(key)
    if hit and hit[0] == (st.st_mtime_ns, st.st_size):
        return dict(hit[1])
    try:
        m = PAGE_VERSION_RE.search(Path(path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        m = None
    res = {"version": m.group(1) if m else "unknown",
           "updated": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")}
    _PAGE_VER_CACHE[key] = ((st.st_mtime_ns, st.st_size), res)
    return dict(res)


def read_review_key(pkg: Path | None) -> str | None:
    if pkg is None:
        return None
    try:
        return (Path(pkg) / ".review_key").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


# ---------------------------------------------------------------- gate
class Gate:
    """Outermost ASGI layer: security headers on every response, deny by default (only OPEN without a session),
    Origin check on unsafe methods, and the access log with `k` redacted (never cookies or keys)."""

    def __init__(self, app: Starlette, auth: A.Auth, origins=(), rules=(), mode: str = "key", verifier=None,
                 access_admin: bool = False, writer=None, review_target=None, tokens=None, limiter=None):
        if mode not in AUTH_MODES or (mode == "access") != (verifier is not None):
            raise ValueError(f"auth mode {mode!r} needs {'a' if mode == 'access' else 'no'} JWT verifier")
        self.tokens = tokens if tokens is not None else A.TokenStore(A.default_tokens())   # agent tokens (bearer)
        self.limiter = limiter if limiter is not None else WriteLimiter()                # agent writes per person
        self.app = app
        self.auth = auth
        self.origins = tuple(origins)
        self.rules = list(rules)            # [(module PREFIX, roles)] from portal.modules.load, longest first
        self.routes = app.routes
        self.mode = mode                    # "key": key-link session cookie only; "access": Cloudflare JWT only
        self.verifier = verifier            # portal.access.Verifier in access mode
        self.access_admin = bool(access_admin)
        self.writer = writer                # portal.audit.Writer: the catch-all (None = no audit lines)
        self.review_target = review_target  # the real review package's id, the target of /review/app/ writes
        # round 17: guests exist only through the Cloudflare door
        cfg_domains = getattr(getattr(verifier, "cfg", None), "guest_domains", ()) or ()
        self.guest_domains = tuple(cfg_domains) if mode == "access" else ()
        self.guest_warned: dict = {}        # email -> last refusal warning (monotonic s), GUEST_WARN_S apart

    def route_of(self, scope) -> tuple:
        """-> (route template or None, path params) of this request. The endpoint the router chose when it ran (one
        route with that endpoint), else the router's own matching (a refused request never reached it): the first
        FULL match, else the first PARTIAL (wrong method)."""
        ep = scope.get("endpoint")
        if ep is not None:
            hits = [r for r in self.routes if getattr(r, "endpoint", None) is ep]
            if len(hits) == 1:
                return getattr(hits[0], "path", None), dict(scope.get("path_params") or {})
        partial = (None, {})
        probe = {**scope, "type": "http", "path_params": {}}
        for r in self.routes:
            try:
                m, child = r.matches(probe)
            except Exception:                           # noqa: BLE001  a route that can't match this scope
                continue
            if m == Match.FULL:
                return getattr(r, "path", None), dict(child.get("path_params") or {})
            if m == Match.PARTIAL and partial[0] is None:
                partial = (getattr(r, "path", None), dict(child.get("path_params") or {}))
        return partial

    def record(self, scope, user, status) -> None:
        """The audit catch-all, after the response: the day's first sign-in per person on this door, and one line
        per unsafe-method request (successful or refused). Only queues work (portal.audit.Writer); never raises."""
        w = self.writer
        if w is None:
            return
        try:
            bearer = scope.get("cj_auth") == "bearer"          # a token the Gate verified (even on a refused route)
            via = scope.get("cj_via") if bearer else None
            door = PA.API_DOOR if bearer else PA.DOOR_NAMES.get(self.mode, self.mode)
            if scope.get("cj_login") and status == 303:
                w.signin(scope["cj_login"], door, "key link")
            elif user and user.get("id"):
                w.signin(user["id"], door, "bearer" if bearer else "session" if self.mode == "key" else "cloudflare",
                         via=via)
            method = scope.get("method")
            if method not in UNSAFE:
                return
            st = int(status or 500)                     # no response started = the app raised
            tpl, params = self.route_of(scope)
            if tpl in SELF_LOGGED and st < 400:
                return
            action, frequent = audit_label(tpl, params, method)
            target = audit_target(params)
            if target is None and tpl == REVIEW_BASE + "/app/{path:path}":
                target = self.review_target
            actor = (user or {}).get("id") or "-"
            detail = {"status": st, "via": via} if via else {"status": st}
            w.event(actor, action, target, detail, frequent=frequent or actor == "-")
        except Exception as e:                          # noqa: BLE001  the audit never breaks a request
            log.error("audit catch-all failed (%s)", type(e).__name__)

    async def access_user(self, scope):
        """Access mode: -> (roster person, None) or (None, the 403 page). Only the verified JWT counts; cookies and
        key links are never looked at. Refusals are logged with a reason and Cf-Connecting-IP, never the token."""
        from portal import access as AX
        vals = [v for k, v in scope.get("headers", []) if k.lower() == AX.HEADER]
        ip = AX.client_ip(header(scope, b"cf-connecting-ip"))
        if len(vals) != 1:
            claims, why = None, ("no Cf-Access-Jwt-Assertion header" if not vals else "repeated JWT header")
        else:
            claims, why = await self.verifier.verify(vals[0].decode("latin-1"))
        if claims is None:
            log.warning("access refused: %s (cf ip %s)", why, ip)
            return None, page(403, "Not signed in", ACCESS_SIGN_IN)
        email = A.access_email(claims["email"])          # ASCII + EMAIL_RE checked before lower-casing
        if email is None:
            log.warning("access refused: the email claim is not a plain ASCII address (cf ip %s)", ip)
            return None, page(403, "Not on the list", ACCESS_SIGN_IN)
        person = self.auth.roster.match_email(email)
        if person is None and self.guest_domains:      # round 17: an unlisted email at a guest domain (guests.py)
            from portal import guests as G
            if G.domain_ok(email, self.guest_domains):
                known = list(self.auth.roster.people().values())        # cached: no lock for known emails
                try:
                    person = await asyncio.to_thread(G.ensure_guest, self.auth.roster.path, email,
                                                     self.guest_domains, known)
                except OSError:
                    log.warning("access refused: guest sign-in, the roster is busy (cf ip %s)", ip)
                    return None, page(503, "Busy", "The portal is busy. Try again in a moment.")
                except G.GuestRefused as e:
                    self.guest_warn(email, f"no new guest ({e})", ip)
                    return None, page(403, "Not on the list", ACCESS_SIGN_IN)
                if person is None:
                    self.guest_warn(email, "guest revoked or blocked", ip)
                    return None, page(403, "Not on the list", ACCESS_SIGN_IN)
        if person is None:
            log.warning("access refused: %r is not the email of one active person (cf ip %s)", email[:254], ip)
            return None, page(403, "Not on the list", f"You signed in as {email}, but that email is not on the "
                                                      "portal's list. Ask the admin to add your email.")
        if person.get("role") == "admin" and not self.access_admin:
            log.warning("access refused: %s is an admin and CJ_ACCESS_ADMIN is off (cf ip %s)", person.get("id"), ip)
            return None, page(403, "Admin is available on Tailscale only", "Admin is available on Tailscale only. "
                                                                            "Open the portal over Tailscale.")
        return person, None

    def guest_warn(self, email, why, ip) -> None:
        """A guest refusal's log line, at most once per GUEST_WARN_S per email (a revoked guest's every click would
        otherwise log one). The memory is bounded: cleared when it holds GUEST_WARN_MAX emails."""
        now = time.monotonic()
        last = self.guest_warned.get(email)
        if last is not None and now - last < GUEST_WARN_S:
            return
        if len(self.guest_warned) >= GUEST_WARN_MAX:
            self.guest_warned.clear()
        self.guest_warned[email] = now
        log.warning("access refused: %s: %r (cf ip %s)", why, email[:254], ip)

    def bearer_user(self, scope, token) -> tuple:
        """The bearer branch: -> (user, deny, credited). user = the token's person with the role capped
        (BEARER_ROLE_CAP) when the token is valid AND the request is an allowlisted (method, template): BEARER_ROUTES
        for every token, BEARER_WRITE_ROUTES for a write token only (and not with CJ_API_WRITE=off); deny = the JSON
        refusal otherwise (a read token on a write route: 403 saying so); credited = who the audit line names (a
        valid token on a route it doesn't open is still that person's agent). Sets scope cj_auth = "bearer",
        cj_via and cj_scope for every valid token. Refusals are logged with a reason, never the token."""
        if self.mode == "access":                       # tailnet-only for now; access_user is never asked
            log.warning("bearer refused: the access door does not take agent tokens yet")
            return None, api_error(403, API_TAILNET_ONLY), None
        if not api_enabled():
            log.warning("bearer refused: %s=off", API_ENV)
            return None, api_error(401, f"The agent API is switched off on this portal. {API_DOCS}"), None
        person, rec = self.tokens.check(token, self.auth.roster)
        if person is None:
            log.warning("bearer refused: token %s", rec)
            return None, api_error(401, f"This token is unknown, expired or revoked. {API_DOCS}"), None
        self.tokens.used(rec["id"])
        user = dict(person)
        user["role"] = BEARER_ROLE_CAP.get(user.get("role"), user.get("role"))
        scope["cj_auth"], scope["cj_via"], scope["cj_scope"] = "bearer", rec["agent"], rec.get("scope")
        tpl, _ = self.route_of(scope)
        pair = (scope.get("method"), tpl)
        if pair in BEARER_ROUTES:
            return user, None, user
        if pair not in BEARER_WRITE_ROUTES:
            return None, api_error(401, f"Agent tokens open only the API's read routes and, with a read + write "
                                        f"token, its write routes. {API_DOCS}"), user
        if rec.get("scope") != "write":
            log.warning("bearer refused: a read-only token on a write route")
            return None, api_error(403, f"This token is read-only. Make a read + write token on My account to "
                                        f"upload, start predictions, compute results or send feedback. "
                                        f"{API_DOCS}"), user
        if not api_writes_enabled():
            log.warning("bearer refused: %s=off", API_WRITE_ENV)
            return None, api_error(403, f"Agent writes are switched off on this portal (reads still work). "
                                        f"{API_DOCS}"), user
        return user, None, user

    def write_limited(self, scope, user):
        """A bearer write (a POST on BEARER_WRITE_ROUTES) that passed every other check: counted per person. -> None,
        or the 429 JSON answer with Retry-After when the person's agents used WRITE_LIMIT in the window."""
        if scope.get("method") not in UNSAFE:
            return None
        tpl, params = self.route_of(scope)
        if (scope.get("method"), tpl) not in BEARER_WRITE_ROUTES:
            return None
        key = BEARER_ONCE_PER.get(tpl)
        once = (tpl, str(params.get(key))) if key else None
        wait = self.limiter.take(str(user.get("id")), once)
        if not wait:
            return None
        log.warning("bearer refused: %s's agents made %d writes in the last hour", user.get("id"), self.limiter.limit)
        r = api_error(429, f"Too many agent writes: at most {self.limiter.limit} an hour for each person, across all "
                           f"their tokens (an upload's pieces count once). Try again later. {API_DOCS}")
        r.headers["Retry-After"] = str(int(wait + 0.999))
        return r

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":                     # no websockets in P1
            await receive()
            return await send({"type": "websocket.close", "code": 1008})
        box = {"status": None}

        frameable = scope.get("path", "").startswith("/review/")   # the shell may frame the review tool (same origin)

        async def send_secure(msg):
            if msg["type"] == "http.response.start":
                names = {k for k, _ in SECURITY_HEADERS}
                sec = [(k, (b"SAMEORIGIN" if frameable and k == b"x-frame-options" else v)) for k, v in SECURITY_HEADERS]
                hdrs = [(k, v) for k, v in msg.get("headers", []) if k.lower() not in names] + sec
                msg = {**msg, "headers": hdrs}
                box["status"] = msg["status"]
            await send(msg)

        user = credited = None
        try:
            path, method = scope["path"], scope["method"]
            deny = None
            token = bearer_of(scope)
            if token is not None:                       # the agent API: allowlist only, never a cookie fallback
                user, deny, credited = self.bearer_user(scope, token)
                if deny is None:                        # the app never sees the cookie or the token
                    scope["headers"] = [(k, v) for k, v in scope.get("headers", [])
                                        if k.lower() not in (b"cookie", b"authorization")]
            elif path not in OPEN and self.mode == "access":
                user, deny = await self.access_user(scope)
            elif path not in OPEN:
                cookies = cookie_parser(header(scope, b"cookie") or "")
                state, user = self.auth.check(cookies.get(A.COOKIE))
                if state == "none":
                    deny = page(401, "Sign in", "Open your key link (the address ending in /login?k=...) on this "
                                                "device to sign in.")
                elif state != "ok":
                    deny = page(403, "Not signed in", "This sign-in is unknown, expired or revoked. Open a current "
                                                      "key link.")
            guest_door = token is None and self.mode == "access"
            if (deny is None and user is not None and user.get("role") == A.GUEST_ROLE
                    and not guest_path_ok(path, method, guest_door)):
                deny = (api_error(403, "Your role can't open this part of the portal.") if token is not None else
                        page(403, "Not allowed", "Your role can't open this part of the portal."))
            if (deny is None and user is not None and not owner_checked(path)     # pred packages: owner check
                    and not M.allowed(self.rules, path, user.get("role"))):
                deny = (api_error(403, "Your role can't open this part of the portal.") if token is not None else
                        page(403, "Not allowed", "Your role can't open this part of the portal."))
            # the Origin check is for browsers' writes: a bearer write carries its own credential (a browser never
            # adds one), and the bearer routes never check a form token (binding() is "" for them)
            if deny is None and token is None and method in UNSAFE and not self.origin_allowed(scope):
                deny = page(403, "Refused", "Cross-origin request refused.")
            if deny is None and token is not None:      # the last check: only writes that would run are counted
                deny = self.write_limited(scope, user)
            if deny is not None:
                return await deny(scope, receive, send_secure)
            scope["cj_user"] = user
            scope["cj_auth"] = "bearer" if token is not None else self.mode
            await self.app(scope, receive, send_secure)
        finally:
            qs = redact_query(scope.get("query_string", b"").decode("latin-1"))
            client = (scope.get("client") or ("-",))[0]
            if self.mode == "access":
                from portal import access as AX
                client = f"{client} cf={AX.client_ip(header(scope, b'cf-connecting-ip'))}"
            who = (user or credited or {}).get("id") or scope.get("cj_login") or "-"
            if scope.get("cj_auth") == "bearer":
                who = f"{who} via {scope.get('cj_via')} (bearer)"
            access_log.info('%s "%s %s%s" %s %s', client, scope.get("method"), scope.get("path"),
                            f"?{qs}" if qs else "", box["status"], who)
            self.record(scope, user or credited, box["status"])

    def origin_allowed(self, scope) -> bool:
        """Key mode: origin_ok (this portal's own scheme://Host, or an --origin). Access mode: ONLY the configured
        public origin https://<host> (and any --origin), whatever the Host header says."""
        if self.mode == "access":
            o = header(scope, b"origin")
            return bool(o) and o in self.origins
        return origin_ok(scope, self.origins)


# ---------------------------------------------------------------- app
def load_manifest(path: Path = MANIFEST) -> list:
    """modules.json, strictly: the Gate's rules come from it at start, so a file that can't be read or parsed stops
    the portal (ValueError) instead of starting with guessed roles."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"modules.json not readable ({path}): {e}") from None
    mods = doc.get("modules") if isinstance(doc, dict) else None
    if not isinstance(mods, list) or not all(isinstance(m, dict) for m in mods):
        raise ValueError(f"modules.json has no list of module objects ({path})")
    return mods


def manifest(path: Path = MANIFEST) -> list:
    """modules.json for display (home cards, /cj/modules.json), read per request; [] when unreadable. Never used for
    access decisions: those are the Gate's rules, fixed at start."""
    try:
        return load_manifest(path)
    except ValueError:
        return []


def manifest_roles(mods, mod_id) -> tuple:
    for m in mods:
        if m.get("id") == mod_id:
            return tuple(m.get("roles") or ())
    return ()


def valid_roles(roles):
    """A non-empty list of known roles (portal/auth.py ROLES) as a tuple, else None."""
    if not isinstance(roles, (list, tuple)) or not roles or not all(isinstance(r, str) and r in A.ROLES for r in roles):
        return None
    return tuple(dict.fromkeys(roles))


def manifest_rules(mods, taken=()) -> list:
    """Gate rules for the core pages: [(prefix, roles)]. Starts from the built-in CORE_ROLES (fail closed); a
    modules.json entry with a local route below "/" and valid roles sets its prefix (replacing a default only then).
    A missing, route-less or invalid entry leaves the default. A plug-in module's own ROLES win: its prefix is in
    `taken`. A core prefix (/review, /history) may be set only by its own entry (id "review" / "history"); two
    entries on one prefix raise ValueError (refuse to start)."""
    rules, owner = dict(CORE_ROLES), {}
    for m in mods:
        if not isinstance(m, dict):
            continue
        r = m.get("route")
        if m.get("external") or not isinstance(r, str) or not r.startswith("/") or r.startswith("//") or r == "/":
            continue
        prefix = "/" + r.strip("/").split("/")[0]
        if prefix in owner:
            raise ValueError(f"modules.json: {owner[prefix]!r} and {m.get('id')!r} both map to {prefix}")
        owner[prefix] = m.get("id")
        roles = valid_roles(m.get("roles"))
        if roles is None or (prefix in CORE_IDS and m.get("id") != CORE_IDS[prefix]):
            continue
        rules[prefix] = roles
    return [(p, r) for p, r in rules.items() if p not in taken]


def fill(tpl: str, values: dict) -> str:
    """{{name}} placeholders in one pass (a value containing "{{x}}" is never expanded again)."""
    return TPL_RE.sub(lambda mt: values.get(mt.group(1), mt.group(0)), tpl)


def script_json(obj) -> str:
    """JSON for a <script type="application/json"> block: no "<", ">" or "&" can end the element."""
    return (json.dumps(obj, ensure_ascii=True).replace("&", "\\u0026").replace("<", "\\u003c")
            .replace(">", "\\u003e"))


def icon(name) -> str:
    return f'<svg viewBox="0 0 24 24" aria-hidden="true">{ICONS.get(name, ICONS["home"])}</svg>'


def guest_sets(cfg, user) -> list:
    """[(pkg id, title)] a guest may open: reviews.served_packages (may_open: open_to "guests" only), sorted."""
    from portal.modules.reviews import served_packages
    out = []
    for d, meta in served_packages(cfg, user, M.Ctx.can_see):
        t = meta.get("title") if isinstance(meta.get("title"), str) and meta["title"].strip() else d.name
        out.append((d.name, t.strip()[:120]))
    return out


def render_guest_home(sets) -> str:
    """A guest's home: links to the open sets, nothing else (no names, owners or emails)."""
    esc = html.escape
    if not sets:
        return ('<div class="cj-about"><h1>Welcome</h1><p class="cj-mut">Nothing is open to guests right now. '
                'Check back later.</p></div>')
    items = "".join(f'<li><a href="{REVIEW_BASE}/{esc(pid)}/">{esc(t)}</a></li>' for pid, t in sets)
    return f'<div class="cj-about"><h1>Welcome</h1><p>Open to guests:</p><ul>{items}</ul></div>'


def render_home(request: Request, cfg: Config, user: dict, rules=None) -> str:
    """Home's body (goes into base.html): status cards for roles the Gate lets read the live snapshot (History's
    rules), module cards from modules.json for the user's role, and the Classic history link."""
    brand = read_json(HERE / "static" / "brand.json") or {"name": "CryoEV"}
    mods = manifest(cfg.manifest)
    role = user.get("role")
    esc = html.escape
    rules = list(rules) if rules is not None else manifest_rules([])
    sees_live = M.allowed(rules, "/history/live/live.json", role)       # the Gate's answer, not the file's
    live = read_json(cfg.registry / "live" / "live.json") if (cfg.registry and sees_live) else None
    stale = live is None or is_stale(live)
    age = snapshot_age(live) if live else None

    def dot(state):
        return f'<span class="cj-dot {state}" aria-hidden="true"></span>'

    def card(title, inner, extra=""):
        return f'<section class="cj-card"{extra}><h2>{title}</h2>{inner}</section>'

    status = ""
    if sees_live:
        if live is None:
            snap = "No live snapshot (is jobs/monitor.py running?)"
        elif stale:
            snap = f"Live snapshot is stale ({dur(age)} old): the dots show unknown."
        else:
            snap = f"From live.json, {dur(age)} old."
        servers, n_up = [], 0
        srv_list = (live or {}).get("servers") or []
        for s in srv_list:
            st = "unk" if stale else ("up" if s.get("up") else "down")
            n_up += st == "up"
            word = {"unk": "unknown", "up": "up", "down": "down"}[st]
            ms = f" · {s['ms']} ms" if st == "up" and s.get("ms") is not None else ""
            servers.append(f'{dot(st)}<b>{esc(str(s.get("name", "?")).capitalize())}</b> '
                           f'<span class="cj-mut">{word}{esc(ms)}</span>')
        if not servers:
            servers = [f'{dot("unk")}<span class="cj-mut">unknown (no snapshot)</span>']
        big = (f'<div class="cj-big">{n_up} <small>of {len(srv_list)} up</small></div>' if srv_list and not stale
               else '<div class="cj-big">? <small>unknown</small></div>')
        srv_card = card("Servers", big + '<ul class="cj-list">' + "".join(f"<li>{r}</li>" for r in servers) + "</ul>")

        watchers, running = [], []
        for q in (live or {}).get("queues") or []:
            where = esc(str((q.get("watcher") or {}).get("machine") or "desktop"))
            if q.get("reach") != "ok":
                watchers.append(f'<div class="cj-big warn">{dot("down")}{esc(str(q.get("reach") or "?"))}</div>'
                                f'<div class="cj-mut">{where}</div>')
                continue
            w = q.get("watcher") or {}
            disp = str(w.get("display") or "unknown")
            st = "up" if disp == "alive" and not stale else "unk" if stale else "down"
            hb = f"heartbeat {dur(w.get('age_s'))} ago" if w.get("age_s") is not None else "no heartbeat"
            watchers.append(f'<div class="cj-big">{dot(st)}{esc(disp.capitalize())}</div>'
                            f'<div class="cj-mut">{esc(disp)} · {esc(hb)} · {where}</div>')
            r = q.get("running")
            if r and not stale:
                ep = f"epoch {r.get('epoch') if r.get('epoch') is not None else '?'}/{r.get('epochs') or '?'}"
                eta = f"ETA {dur(r.get('eta_s'))}" if r.get("eta_s") is not None else "ETA ?"
                running.append(f'<div class="cj-wrap"><b>{esc(str(r.get("job") or "?"))}</b></div>'
                               f'<div class="cj-mut">{esc(str(r.get("phase") or ""))} · {esc(ep)} · {esc(eta)}</div>')
        if not watchers:
            watchers = ['<div class="cj-big">? <small>unknown</small></div>'
                        '<div class="cj-mut">no queue in the snapshot</div>']
        if not running:
            running = ['<div class="cj-mut">' + ("unknown" if live is None else
                                                 "unknown (stale snapshot)" if stale else "no job running") + "</div>"]
        # the training snapshot: server-rendered text first, then CJLive (live.js) draws the epoch bar, ETA and last
        # mAP from the embedded snapshot and refreshes it every 30 s
        slim = None if live is None else {
            "generated_utc": live.get("generated_utc"), "interval_s": live.get("interval_s"),
            "queues": [{"reach": q.get("reach"), "running": q.get("running")} for q in live.get("queues") or []]}
        train = (f'<script type="application/json" id="cj-live-data">{script_json(slim)}</script>'
                 f'<div id="cj-train" data-cj-live="compact" data-cj-live-json="cj-live-data" '
                 f'data-cj-live-src="/history/live/live.json" data-cj-live-every="30">{"".join(running)}</div>')
        status = (f'<h2 class="cj-sec">Status</h2><div class="cj-mut" id="cj-snap">{esc(snap)}</div>'
                  f'<div class="cj-cards" id="cj-status">'
                  + srv_card + card("Desktop watcher", "".join(watchers)) + card("Training", train, ' id="cj-training"')
                  + card("Last backup", '<div class="cj-big warn">Unknown</div>'
                                        '<div class="cj-mut">live.json has no backup field yet</div>')
                  + "</div>")

    srv = {s.get("name"): s for s in (live or {}).get("servers") or []}
    cards = []
    for m in mods:
        if m.get("id") == "home" or not m.get("nav") or role not in (m.get("roles") or []):
            continue
        if m.get("external") and getattr(cfg, "auth", "key") == "access":    # host:port links don't exist through the tunnel
            continue
        mid = str(m.get("id", ""))
        name, desc = esc(m.get("name", "?")), esc(m.get("desc", ""))
        ico = f'<span class="cj-ico">{icon(m.get("icon"))}</span>'
        label = f'<span class="cj-evh">{esc(m["label"])}</span>' if m.get("label") and mid == "reviews" else ""
        if m.get("status") != "on":
            cards.append(f'<div class="cj-mod off" data-id="{esc(mid)}" aria-disabled="true"><div class="cj-mt">{ico}'
                         f'<b>{name}</b><span class="cj-tag">coming</span></div><p>{desc}</p></div>')
            continue
        href = m.get("route") if not m.get("external") else external_href(m, request.headers.get("host"))
        h = m.get("health")
        st = "" if not h or not sees_live else dot("unk" if stale or h not in srv else
                                                   ("up" if srv[h].get("up") else "down"))
        ext = f' <span class="cj-mut">(own address)</span>{EXT_ICON}' if m.get("external") else ""
        cls = "cj-mod cj-mod-review" if mid == "reviews" else "cj-mod"      # the eVHarmony tile (round 13: Reviews)
        cards.append(f'<a class="{cls}" data-id="{esc(mid)}" href="{esc(href or "#")}"><div class="cj-mt">{ico}'
                     f'<b>{name}</b>{label}{ext}{st}</div><p>{desc}</p></a>')
    if not cards:
        cards = ['<div class="cj-mut">No modules for your role yet.</div>']
    footer = ""
    hist = next((m for m in mods if m.get("id") == "history"), None)
    if hist and sees_live and role in (hist.get("roles") or []) and hist.get("status") == "on":
        footer = (f'<footer class="cj-foot"><a href="{esc(hist.get("route") or "/history/")}" id="cj-classic">'
                  f'Classic history</a><span>registry history, queue and the Live tab</span></footer>')

    tpl = (HERE / "templates" / "home.html").read_text(encoding="utf-8")
    return fill(tpl, {"heading": esc(brand.get("name", "CryoEV")), "tagline": esc(brand.get("tagline", "")),
                      "user": esc(user.get("id", "")), "status": status, "module_cards": "".join(cards),
                      "footer": footer})


def strip_core_on(environ=None) -> bool:
    """$CJ_REVIEW_STRIP_CORE is on / 1 / true / yes: the switcher strip shows on /review/ (the core package) too. Off
    by default while the live audit runs (its entry page stays as it is); read per request."""
    env = os.environ if environ is None else environ
    return str(env.get(STRIP_CORE_ENV, "")).strip().lower() in ("on", "1", "true", "yes")


def _strip_href(url) -> str | None:
    """A same-site absolute path ("/x", never "//x", no backslash or control character), else None."""
    if not isinstance(url, str) or not url.startswith("/") or url.startswith("//") \
            or any(c == "\\" or ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        return None
    return url


def _strip_count(row) -> str:
    """"D / T" for a dropdown item, "" when the row has no card count."""
    d, t = row.get("decided"), row.get("cards")
    return f"{d} / {t}" if isinstance(d, int) and isinstance(t, int) else ""


def render_strip(rows, current_id, groups) -> str:
    """The switcher strip's HTML (everything escaped): "← All reviews", the current package's kind chip and name as a
    <details> dropdown (groups from review_index.switcher_groups: "Needs you" first, then by kind; each item links to
    its go_url, the current one marked and not a link), "D of T cards", and an "All reviews" footer link. `rows` are
    review_index.list_reviews rows (already filtered to what this person may open)."""
    esc = html.escape
    cur = next((r for r in rows or () if isinstance(r, dict) and r.get("id") == current_id), None) \
        if current_id else None

    def chip(kind, cls="cj-rs-kind"):
        k = kind if kind in STRIP_KIND else "other"
        return f'<span class="{cls}" data-kind="{esc(k)}">{esc(STRIP_KIND.get(kind, "Review"))}</span>'

    if cur is not None:
        summary = (chip(cur.get("kind")) + f'<span class="cj-rs-name">{esc(str(cur.get("title") or cur.get("id")))}</span>')
    else:
        summary = '<span class="cj-rs-name">Switch review</span>'
    parts = []
    for gi, group in enumerate(groups or ()):
        try:
            label, items = group
        except (TypeError, ValueError):
            continue
        items = [r for r in (items or ())[:STRIP_PER_GROUP] if isinstance(r, dict)]
        if not items:
            continue
        needs = gi == 0 and str(label).lower().startswith("needs")
        lines = []
        for r in items:
            bits = (chip(r.get("kind"), "cj-rs-kind cj-rs-sm") if needs else "") + \
                f'<span class="cj-rs-t">{esc(str(r.get("title") or r.get("id") or "?"))}</span>'
            if r.get("blind"):
                bits += '<span class="cj-rs-tag">blind</span>'
            st = STRIP_STATUS.get(r.get("status"))
            if st:
                bits += f'<span class="cj-rs-st" data-status="{esc(str(r.get("status")))}">{esc(st)}</span>'
            n = _strip_count(r)
            if current_id is not None and r.get("id") == current_id:
                bits += '<span class="cj-rs-cur">current</span>'
                lines.append(f'<span class="cj-rs-item is-current" aria-current="page">{bits}'
                             f'<span class="cj-rs-n">{esc(n)}</span></span>')
                continue
            href = _strip_href(r.get("go_url"))
            if href is None:
                continue
            lines.append(f'<a class="cj-rs-item" href="{esc(href)}">{bits}<span class="cj-rs-n">{esc(n)}</span></a>')
        if lines:
            total = sum(1 for r in rows or () if isinstance(r, dict) and r.get("needs_you")) if needs else 0
            more = (f'{total - len(items)} more in All reviews' if total > len(items) else
                    "More in All reviews" if not needs and len(items) >= STRIP_PER_GROUP else "")
            parts.append(f'<div class="cj-rs-group"><div class="cj-rs-gh">{esc(str(label))}'
                         f'<span class="cj-rs-gn">{len(lines)}</span></div>{"".join(lines)}'
                         + (f'<a class="cj-rs-more" href="/reviews/">{esc(more)}</a>' if more else "") + '</div>')
    menu = "".join(parts) or '<div class="cj-rs-empty">No other reviews yet.</div>'
    prog = ""
    if cur is not None and isinstance(cur.get("cards"), int) and isinstance(cur.get("decided"), int):
        t, d = max(0, cur["cards"]), max(0, cur["decided"])
        prog = (f'<span class="cj-rs-prog"><progress max="{max(t, 1)}" value="{min(d, max(t, 1))}" '
                f'aria-hidden="true"></progress><b>{d}</b><span class="cj-rs-of">&#160;of&#160;</span><b>{t}</b>'
                f'<span class="cj-rs-of">&#160;card{"" if t == 1 else "s"}</span></span>')   # nbsp: flex drops spaces
    return ('<nav class="cj-rstrip" id="cj-rstrip" aria-label="Switch review">'
            '<a class="cj-rs-back" href="/reviews/" title="All reviews"><span aria-hidden="true">←</span>'
            '<span class="cj-rs-long"> All reviews</span></a>'
            f'<details class="cj-rs-pick"><summary>{summary}<span class="cj-rs-caret" aria-hidden="true"></span>'
            f'</summary><div class="cj-rs-menu">{menu}'
            '<div class="cj-rs-foot"><a href="/reviews/">All reviews</a></div></div></details>'
            f'{prog}</nav>\n')


def build_strip(cfg, user: dict, current_id, access_mode: bool = False) -> str:
    """Blocking (run it in the strip pool): review_index.list_reviews for this person (admins: everyone's), the
    switcher groups, render_strip. Raises on any error (review_strip turns that into no strip)."""
    from portal import review_index as RI       # looked up per call: B1's module, and the tests' fakes
    rows = RI.list_reviews(cfg, user, M.Ctx.can_see, show_all=(user or {}).get("role") == "admin",
                           access_mode=access_mode, with_facets=False)       # the strip never shows facets
    groups = RI.switcher_groups(rows, current_id, per_group=STRIP_PER_GROUP)
    return render_strip(rows, current_id, groups)


async def review_strip(cfg, request: Request, current_id, budget_s: float | None = None) -> str:
    """The strip for this request, built in _STRIP_POOL within STRIP_BUDGET_S; "" on any error or timeout (logged
    without details). Never blocks the event loop. At most 2 build at once (_STRIP_SLOTS, taken without waiting): a
    build that runs past its budget keeps its slot until it ends, so hung lists can't pile up threads."""
    user = request.scope.get("cj_user")
    if not user or user.get("role") == A.GUEST_ROLE:   # round 17: a guest gets no switcher (its links are 403s)
        return ""
    if not _STRIP_SLOTS.acquire(blocking=False):    # both slots held (e.g. a hung list): no strip, no waiting
        log.warning("review strip: no free slot, page shown without it")
        return ""
    try:
        cf = _STRIP_POOL.submit(build_strip, cfg, user, current_id, getattr(cfg, "auth", "key") == "access")
    except Exception:                               # noqa: BLE001  (e.g. the pool shut down)
        _STRIP_SLOTS.release()
        return ""
    cf.add_done_callback(lambda _f: _STRIP_SLOTS.release())   # once per acquire: done, failed or cancelled
    try:
        return await asyncio.wait_for(asyncio.wrap_future(cf), STRIP_BUDGET_S if budget_s is None else budget_s)
    except asyncio.TimeoutError:
        log.warning("review strip: over its %g s budget, page shown without it", STRIP_BUDGET_S if budget_s is None
                    else budget_s)
    except Exception as e:                          # noqa: BLE001  the page never fails for the strip
        log.warning("review strip failed (%s), page shown without it", type(e).__name__)
    return ""


def shell_response(request: Request, base: str, title: str = "Review", strip: str = "") -> HTMLResponse:
    """The review shell page for the tool at base/app/: the bar + the switcher strip (`strip`, already rendered and
    escaped; "" = none) + an iframe (the shell's query, minus k, goes along)."""
    app_prefix = base + "/app"
    q = P.strip_k(request.scope.get("query_string", b"").decode("latin-1"))
    src = app_prefix + "/" + (f"?{q}" if q else "")
    body = (strip + f'<iframe id="cj-review-frame" class="cj-review-frame" title="{html.escape(title)} tool" '
            f'src="{html.escape(src)}" data-base="{html.escape(base)}/" data-app="{html.escape(app_prefix)}/" '
            f'allow="clipboard-write; fullscreen"></iframe>\n<script src="/cj/review.js" defer></script>')
    return M.Ctx.page(request, title, body, active="review")


EVH_APP = "evharmony"             # review_package.json "app" (object_set build --app evharmony): its own bare page
EVH_TITLE = "eVHarmony"
EVH_ICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath fill='%23e11d74' "
            "d='M16 29 3.6 16.9A7.6 7.6 0 0 1 16 7.3a7.6 7.6 0 0 1 12.4 9.6Z'/%3E%3C/svg%3E")


def bare_shell_response(request: Request, base: str, title: str = EVH_TITLE) -> HTMLResponse:
    """Round 17g: the shell page of a package that is its own app (eVHarmony): no CryoEV bar, no header.js / cj.css,
    its own title and heart icon; only the full-window iframe of base/app/ (the same src as shell_response) and
    /cj/review.js (URL sync, links out of the tool open in this window, never a bar inside the bar). Same URL, access,
    guest join and headers (the Gate's) as the usual shell."""
    app_prefix = base + "/app"
    q = P.strip_k(request.scope.get("query_string", b"").decode("latin-1"))
    src = app_prefix + "/" + (f"?{q}" if q else "")
    t = html.escape(title)
    out = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
           '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
           f'<meta name="color-scheme" content="light dark">\n<title>{t}</title>\n'
           f'<link rel="icon" href="{EVH_ICON}">\n'
           '<style>html,body{margin:0;height:100%;overflow:hidden;background:#f6f6f4}'
           '@media (prefers-color-scheme:dark){html,body{background:#161615}}'
           '.cj-review-frame{display:block;width:100%;height:100%;border:0}</style>\n</head>\n<body>\n'
           f'<iframe id="cj-review-frame" class="cj-review-frame" title="{t}" src="{html.escape(src)}" '
           f'data-base="{html.escape(base)}/" data-app="{html.escape(app_prefix)}/" '
           'allow="clipboard-write; fullscreen"></iframe>\n<script src="/cj/review.js" defer></script>\n</body></html>')
    return M.no_store(HTMLResponse(out))


def wants_shell(request: Request, base: str) -> bool:
    """A browser opening the tool's page (base/app/) as the whole window, not in the shell's frame."""
    app_prefix = base + "/app"
    if request.method != "GET" or request.url.path not in (app_prefix + "/", app_prefix + "/index.html"):
        return False
    dest = request.headers.get("sec-fetch-dest")
    if dest is not None:
        return dest == "document"                       # the frame's loads say "iframe"
    if "text/html" not in request.headers.get("accept", ""):
        return False
    ref = request.headers.get("referer")                # older browsers: framed loads come from the shell page
    if not ref:
        return False                                    # unknown: serve the tool (a redirect could loop)
    u = urlsplit(ref)
    return not (u.netloc.lower() == (request.headers.get("host") or "").lower() and u.path.startswith(base + "/"))


def shell_redirect(request: Request, base: str) -> Response:
    q = P.strip_k(request.scope.get("query_string", b"").decode("latin-1"))
    r = RedirectResponse(base + "/" + (f"?{q}" if q else ""), status_code=302)
    r.headers["Cache-Control"] = "no-store"
    return r


def review_mount(base: str, proxy: P.ReviewProxy, title: str = "Review", strip=None) -> list:
    """The routes for one review under `base` (no trailing slash):
         base/          the shell page: the bar + an iframe of base/app/ (the shell's query, minus k, goes along)
         base/app       -> base/app/
         base/app/...   the tool, through `proxy` (whose prefix must be base + "/app"). A top-level document GET of
                        the tool's page (a copied link) is sent to the shell instead: 302 base/?<query minus k>
    The real review is review_mount("/review", ...); prediction packages are pred_mount (/review/<pkg_id>/).
    `strip`: an async (request) -> the switcher strip's HTML ("" = none), or None for no strip."""
    app_prefix = base + "/app"
    if proxy.prefix != app_prefix:
        raise ValueError(f"review proxy prefix {proxy.prefix!r} != {app_prefix!r}")

    async def shell(request: Request):
        return shell_response(request, base, title, strip=(await strip(request)) if strip else "")

    async def tool(request: Request):
        if wants_shell(request, base):
            return shell_redirect(request, base)
        return await proxy.handle(request, request.scope["cj_user"]["id"])

    async def to_app(request: Request):
        return RedirectResponse(app_prefix + "/", status_code=307)

    return [Route(base + "/", shell, methods=["GET"]),
            Route(app_prefix, to_app, methods=["GET"]),
            Route(app_prefix + "/{path:path}", tool, methods=["GET", "HEAD", "PUT", "POST", "DELETE"])]


def pred_package(root: Path | None, pkg_id: str, prefixes=MRS.PREFIX):
    """(package folder, review_package.json) for a review package id, else None. The id must match PRED_ID_RE; the
    folder is found with the multi server's own check (well-formed id with one of `prefixes`, complete package,
    reached under exactly that name: annotation/multi_review_server.package_dir); access (owner / reviewers) is read
    from review_package.json."""
    if root is None or not isinstance(pkg_id, str) or not PRED_ID_RE.match(pkg_id):
        return None
    try:
        pkg = MRS.package_dir(Path(root), pkg_id, prefixes)
    except OSError:
        return None
    if pkg is None:
        return None
    rec = read_json(pkg / MRS.COMPLETE)
    return (pkg, rec) if isinstance(rec, dict) else None


GUEST_PATHS = frozenset({"/", "/cj/modules.json", "/cj/me.json"} | {f"/cj/{n}" for n in STATIC})
# round 17: what a guest may do in the review tool (pred_mount.tool), on tool_api_path; everything else 403
GUEST_TOOL_READS = frozenset({"", "index.html", "data.js", "api/ping", "api/meta", "api/edits"})
GUEST_TOOL_DENIED = {"error": "Guests can only answer the questions in this set."}


def guest_tool_read_ok(sub: str) -> bool:
    """A GET / HEAD a guest may make in the tool: GUEST_TOOL_READS or one images/<file>."""
    if sub in GUEST_TOOL_READS:
        return True
    return sub.startswith("images/") and "/" not in sub[7:] and ".." not in sub and len(sub) > 7


def guest_edit_body(raw: bytes):
    """A guest's PUT api/edits body -> the bytes to send upstream, or None (refused). The tool sends its whole
    record for the image (review_tool/index.html sync), including saved copies of other people's keys, so the body is
    rebuilt: t + ONLY the attribute decisions (a: / i:a:; review_server re-keys them to the guest and drops echoes).
    Refused: not a JSON object, no dict dec, any PENDING non-attribute decision (a real write a guest may not make),
    or a body with no attribute decision at all."""
    from annotation import review_server as RS
    try:
        edit = json.loads(raw, parse_constant=RS._no_constant)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(edit, dict) or not isinstance(edit.get("dec"), dict):
        return None
    dec = edit["dec"]
    if any(not RS.is_attr_key(k) and isinstance(d, dict) and d.get("pending") is True for k, d in dec.items()):
        return None
    if any(not RS.is_attr_key(k) and isinstance(d, str) for k, d in dec.items()):    # bare string = a new decision
        return None
    attrs = {k: d for k, d in dec.items() if RS.is_attr_key(k)}
    if not attrs:
        return None
    return json.dumps({"t": 0, "dec": attrs}).encode("utf-8")   # t 0: the guest's t never reaches the record


def guest_path_ok(path: str, method: str, access_door: bool) -> bool:
    """Round 17: the ONLY routes a guest reaches (portal/guests.py), through the Cloudflare door only: GUEST_PATHS
    (GET / HEAD) and /review/<pkg id>/... (owner_checked: pred_mount lets a guest open only open_to "guests"
    packages). Everything else is the Gate's usual 403."""
    if not access_door:
        return False
    if path in GUEST_PATHS:
        return method in ("GET", "HEAD")
    return owner_checked(path)


def owner_checked(path: str) -> bool:
    """/review/<pkg id>/... (any segment but app): the Gate's role rule for /review (the real package) doesn't
    apply; pred_mount checks the id and the owner, and anything else under /review/ is the 404 catch-all, so every
    role gets the same 404 for an id that isn't theirs or isn't an id. Never for a path with dot segments."""
    return bool(OWNER_PATH_RE.match(path)) and not any(s in (".", "..") for s in path.split("/"))


def audit_owner(user, meta, pkg=None) -> bool:
    """`user` owns this package and it is blind (titles.is_blind(meta, pkg), the one rule: a compare package unless
    purpose "revise" AND no _work_<name> folder beside pkg): a blind audit's owner, who must not decide its cards.
    Owner by identity, whatever the role."""
    from portal import titles as TT
    if not isinstance(meta, dict) or not TT.is_blind(meta, pkg):
        return False
    owner, uid = meta.get("owner"), (user or {}).get("id")
    return isinstance(owner, str) and bool(owner) and owner == uid


def tool_api_path(request: Request) -> str:
    """The tool path as the review server routes it: the path parameter fully percent-decoded (as proxy.clean_subpath
    does), then urlparse's path (it drops ";params", as review_server.py does), slashes trimmed, case folded."""
    p = str(request.path_params.get("path") or "")
    for _ in range(4):
        q = unquote(p)
        if q == p:
            break
        p = q
    return urlparse("/" + p).path.strip("/").lower()


def audit_owner_refused(request: Request) -> bool:
    """A write the audit owner may not make: every unsafe method (PUT / POST / DELETE / PATCH) on the tool except the
    AUDIT_OWNER_WRITES allowlist (POST api/claim). Reads (GET / HEAD) are never refused."""
    if request.method not in UNSAFE:
        return False
    return (request.method, tool_api_path(request)) not in AUDIT_OWNER_WRITES


def pred_mount(proxy: P.ReviewProxy, root: Path | None, title: str = "Review", review_package: Path | None = None,
               strip=None) -> list:
    """Prediction review packages in the shell, one URL space per package:
         /review/<pkg_id>/          the shell page (as /review/)
         /review/<pkg_id>/app       -> /review/<pkg_id>/app/
         /review/<pkg_id>/app/...   the multi-package review server at <upstream>/<pkg_id>/..., with that package's
                                    own .review_key as X-Review-Key; every proxy rule applies (portal/proxy.py)
    Who: portal.modules.reviews.may_open: the owner (ctx.can_see: admins all, others their own) or a listed reviewer.
    Only what the multi server serves (portal.modules.reviews.serving: its prefixes and excluded packages, plus this
    portal's real-review package). Unknown, malformed, not yours, not served or excluded: one 404 page.
    A blind audit's owner (audit_owner) gets 403 JSON on every write but POST api/claim (audit_owner_refused, an
    allowlist); every read goes on. `strip`: an async (request, pkg id) -> the switcher strip's HTML, or None."""

    def lookup(request: Request):
        from portal.modules.reviews import may_open, serving
        prefixes, excluded = serving(review_package=review_package)
        pid = request.path_params.get("pkg_id", "")
        hit = pred_package(root, pid, prefixes)
        if hit is None or not may_open(request.scope.get("cj_user"), hit[1], M.Ctx.can_see) \
                or not MRS.package_key(hit[0]) or hit[0].name.lower() in excluded:
            return None, None, None                     # unknown, not yours, no key or excluded: one answer
        return pid, hit[0], hit[1]

    def missing():
        return page(404, "Not found", "No such review package, or it isn't yours.")

    join_failed: dict = {}                              # (pkg name, guest id) -> monotonic time of a failed join

    async def guest_join(request: Request, pkg, meta) -> None:
        """Round 17: a guest who opens the shell page of an open_to "guests" package becomes one of its reviewers
        (reviews.join_guest, under the meta lock), so the review server takes their object-set answers. Only on the
        shell GET; a failure is logged and not retried for GUEST_JOIN_RETRY_S (the server then refuses their answers
        with its own 403)."""
        user = request.scope.get("cj_user") or {}
        if user.get("role") != A.GUEST_ROLE:
            return
        revs = meta.get("reviewers") if isinstance(meta.get("reviewers"), list) else []
        if user.get("id") in revs:
            return
        k, now = (pkg.name, user.get("id")), time.monotonic()
        if now - join_failed.get(k, -1e18) < GUEST_JOIN_RETRY_S:
            return
        from portal.modules.reviews import ReviewersError, join_guest
        try:
            await asyncio.to_thread(join_guest, root, pkg, user["id"])
        except ReviewersError as e:
            if len(join_failed) >= GUEST_WARN_MAX:
                join_failed.clear()
            join_failed[k] = now
            log.warning("guest %s not added as a reviewer of %s (%s)", user.get("id"), pkg.name, e)

    async def guest_tool(request: Request):
        """-> None (go on, body unchanged), bytes (go on with this body) or the 403 JSON answer for a guest."""
        sub = tool_api_path(request)
        if request.method in ("GET", "HEAD"):
            return None if guest_tool_read_ok(sub) else M.no_store(JSONResponse(GUEST_TOOL_DENIED, status_code=403))
        if request.method == "PUT" and sub == "api/edits":
            raw = bytearray()
            async for chunk in request.stream():
                raw += chunk
                if len(raw) > GUEST_EDIT_MAX:
                    return M.no_store(JSONResponse({"error": "body too large"}, status_code=413))
            body = await asyncio.to_thread(guest_edit_body, bytes(raw))
            if body is not None:
                return body
        return M.no_store(JSONResponse(GUEST_TOOL_DENIED, status_code=403))

    async def shell(request: Request):
        pid, pkg, meta = lookup(request)
        if pid is None:
            return missing()
        await guest_join(request, pkg, meta)
        if meta.get("app") == EVH_APP:              # r17g: eVHarmony is its own app (same URL, no CryoEV chrome)
            return bare_shell_response(request, f"{REVIEW_BASE}/{pid}")
        return shell_response(request, f"{REVIEW_BASE}/{pid}", title,
                              strip=(await strip(request, pid)) if strip else "")

    async def to_app(request: Request):
        pid, _, _ = lookup(request)
        return missing() if pid is None else RedirectResponse(f"{REVIEW_BASE}/{pid}/app/", status_code=307)

    async def tool(request: Request):
        pid, pkg, meta = lookup(request)
        if pid is None:
            return missing()
        body = None
        if (request.scope.get("cj_user") or {}).get("role") == A.GUEST_ROLE:
            res = await guest_tool(request)
            if isinstance(res, Response):
                return res
            body = res
        if audit_owner_refused(request) and audit_owner(request.scope.get("cj_user"), meta, pkg):
            return M.no_store(JSONResponse({"error": AUDIT_OWNER_REFUSED}, status_code=403))
        base = f"{REVIEW_BASE}/{pid}"
        if wants_shell(request, base):
            return shell_redirect(request, base)
        key = MRS.package_key(pkg)
        if not key:                                     # the key went away since lookup
            return missing()
        return await proxy.handle(request, request.scope["cj_user"]["id"], key=key, prefix=base + "/app",
                                  up_path="/" + pid, body=body)

    return [Route(REVIEW_BASE + "/{pkg_id}/", shell, methods=["GET"]),
            Route(REVIEW_BASE + "/{pkg_id}/app", to_app, methods=["GET"]),
            Route(REVIEW_BASE + "/{pkg_id}/app/{path:path}", tool, methods=["GET", "HEAD", "PUT", "POST", "DELETE"])]


VERSION_UNKNOWN = "version unknown"


def version_stamp(repo: Path = REPO) -> str:
    """"Updated <date time> . <short commit>" of the repo the portal runs from; computed once at startup. Never shows
    a path. git missing / slow / not a repo -> "version unknown"."""
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%h|%cI"], capture_output=True, text=True,
                           timeout=3, check=True)
        sha, _, iso = r.stdout.strip().partition("|")
        when = datetime.fromisoformat(iso.strip()).strftime("%Y-%m-%d %H:%M")
        if not re.fullmatch(r"[0-9a-f]{4,40}", sha):
            return VERSION_UNKNOWN
        return f"Updated {when} · {sha}"
    except Exception:                                   # noqa: BLE001  any failure: a quiet fallback
        return VERSION_UNKNOWN


def create_app(cfg: Config) -> Gate:
    """Raises ValueError when modules.json can't be read (the Gate's rules come from it), or for an access mode
    without its config: refuse to start."""
    if cfg.auth not in AUTH_MODES:
        raise ValueError(f"unknown auth mode {cfg.auth!r}")
    access = cfg.auth == "access"
    verifier, origins, access_admin = None, tuple(cfg.origins), False
    if access:
        if cfg.access is None:
            raise ValueError("access mode needs the Cloudflare access config (team, aud, host)")
        from portal import access as AX                 # PyJWT: imported in access mode only
        verifier = AX.Verifier(cfg.access)
        origins += (cfg.access.origin,)
        access_admin = cfg.access_admin if cfg.access_admin is not None else AX.admin_allowed()
    auth = A.Auth(cfg.roster, cfg.state_dir)
    version = version_stamp()
    rules_box: list = []                            # the Gate's rules, filled below; home asks them, not the file
    proxy = P.ReviewProxy(cfg.review_upstream, cfg.review_key, cfg.review_timeout, cfg.max_body,
                          prefix=REVIEW_BASE + "/app")
    pred_proxy = P.ReviewProxy(cfg.pred_upstream, None, cfg.review_timeout, cfg.max_body)   # key + prefix per call

    def no_store(r: Response) -> Response:
        r.headers["Cache-Control"] = "no-store"
        return r

    async def home(request: Request):
        brand = read_json(HERE / "static" / "brand.json") or {}
        if request.scope["cj_user"].get("role") == A.GUEST_ROLE:     # round 17: only the sets open to guests
            sets = await asyncio.to_thread(guest_sets, cfg, request.scope["cj_user"])
            if len(sets) == 1:
                return no_store(RedirectResponse(f"{REVIEW_BASE}/{sets[0][0]}/", status_code=303))
            return M.Ctx.page(request, str(brand.get("name") or "CryoEV"), render_guest_home(sets), active="home")
        body = render_home(request, cfg, request.scope["cj_user"], rules_box)
        return M.Ctx.page(request, str(brand.get("name") or "CryoEV"), body, active="home")

    async def login(request: Request):
        if access:                                      # key links are off on the Cloudflare port
            return page(404, "Not found", "Key links don't work on this address. Sign in through Cloudflare.")
        key = request.query_params.get("k")
        if not key:
            state, _ = auth.check(request.cookies.get(A.COOKIE))
            if state == "ok":
                return no_store(RedirectResponse("/", status_code=303))
            return page(401, "Sign in", "Open your key link (the address ending in /login?k=...) to sign in.")
        res = auth.login(key)
        if res is None:
            return page(403, "Key not valid", "That key link is not valid, or it was replaced or revoked.")
        token, person = res
        request.scope["cj_login"] = person["id"]
        r = no_store(RedirectResponse("/", status_code=303))
        r.raw_headers.append((b"set-cookie", A.cookie_header(token).encode("latin-1")))
        return r

    async def healthz(request: Request):
        return no_store(JSONResponse({"ok": True}))

    def static(name):
        async def serve(request: Request):
            r = Response((HERE / "static" / name).read_bytes(), media_type=STATIC[name])
            r.headers["Cache-Control"] = "no-cache"
            return r
        return serve

    async def modules(request: Request):
        role = request.scope["cj_user"].get("role")                 # only the modules this role can see
        mods = [m for m in manifest(cfg.manifest) if role in (m.get("roles") or [])
                and not (access and m.get("external"))]            # no host:port links through the tunnel
        return no_store(JSONResponse({"schema": "cj_modules/1", "modules": mods}))

    def version_json(request: Request):                 # sync: a stat (and a read when a page changed)
        pkg_page = (Path(cfg.review_package) / "index.html") if cfg.review_package else None
        return no_store(JSONResponse({"version": version, "review_page": page_version(pkg_page),
                                      "review_tool": page_version(MRS.TOOL_PAGE)}))

    async def me(request: Request):
        u = request.scope["cj_user"]
        out = {"id": u["id"], "role": u["role"]}
        if request.scope.get("cj_auth") == "bearer":                  # an agent: its name, and that it's capped
            out["via"] = request.scope.get("cj_via")
            out["auth"] = "bearer"
            out["scope"] = request.scope.get("cj_scope")              # read | write (round 11 #65)
        if access:
            out["signout"] = "/cdn-cgi/access/logout"                 # Cloudflare's own sign-out (header.js)
        return no_store(JSONResponse(out))

    async def client_py(request: Request):          # the one-file agent client (docs/API.md), for signed-in people
        r = Response(CLIENT_FILE.read_bytes(), media_type="text/x-python; charset=utf-8")
        r.headers["Cache-Control"] = "no-cache"
        r.headers["Content-Disposition"] = 'attachment; filename="cryoev_client.py"'
        return r

    def registry_file(rel) -> Path | None:
        return (cfg.registry / rel) if cfg.registry else None

    async def history_html(request: Request):
        p = registry_file("history.html")
        try:
            body = p.read_bytes()
        except (OSError, AttributeError):
            return page(404, "History not built", "No history.html in the registry folder yet "
                                                  "(python registry/history_page.py).")
        i = body.lower().find(b"</head>")
        if i >= 0:                                      # the served copy only; the file on disk is untouched
            body = body[:i] + INCLUDES + body[i:]
        return no_store(Response(body, media_type="text/html; charset=utf-8"))

    async def live_json(request: Request):
        p = registry_file("live/live.json")
        try:
            body = p.read_bytes()
        except (OSError, AttributeError):
            return no_store(page(404, "No live snapshot", "live/live.json not found: is jobs/monitor.py running?"))
        return no_store(Response(body, media_type="application/json"))

    async def history_other(request: Request):
        return page(404, "Not found", "Only history.html and live/live.json are served here.")

    def redirect(to):
        async def go(request: Request):
            return RedirectResponse(to, status_code=307)
        return go

    core_id = cfg.review_package.name if cfg.review_package else None

    async def core_strip(request: Request) -> str:   # /review/: only with $CJ_REVIEW_STRIP_CORE on (the live audit)
        return await review_strip(cfg, request, core_id) if strip_core_on() else ""

    async def pkg_strip(request: Request, pid: str) -> str:     # /review/<pkg>/: always
        return await review_strip(cfg, request, pid)

    async def review_free(request: Request):
        return page(404, "Not found", "Nothing here yet. The review is at /review/.")

    def about(request: Request):                    # sync: Starlette runs it in the threadpool (a file read)
        doc = read_json(about_path())
        return M.Ctx.page(request, "About CryoEV", render_about(doc, version), active="about")

    def changes(request: Request):                  # sync: a file read
        try:
            md = changelog_path().read_text(encoding="utf-8")
        except OSError:
            md = ""
        body = render_changelog(md) or '<p class="cj-mut">No changelog yet.</p>'
        return M.Ctx.page(request, "What changed", '<div class="cj-about cj-changes"><h1>What changed</h1>'
                          f'<p class="cj-mut">Portal: {html.escape(version)}</p>{body}</div>', active="about")

    routes = [
        Route("/", home, methods=["GET"]),
        Route("/about", about, methods=["GET"]),
        Route("/changes", changes, methods=["GET"]),
        Route("/login", login, methods=["GET"]),
        Route("/healthz", healthz, methods=["GET"]),
        *[Route(f"/cj/{n}", static(n), methods=["GET"]) for n in STATIC],
        Route("/cj/modules.json", modules, methods=["GET"]),
        Route("/cj/me.json", me, methods=["GET"]),
        Route("/cj/version.json", version_json, methods=["GET"]),
        Route("/cj/cryoev_client.py", client_py, methods=["GET"]),
        Route("/history", redirect("/history/"), methods=["GET"]),
        Route("/history/", redirect("history.html"), methods=["GET"]),
        Route("/history/history.html", history_html, methods=["GET"]),
        Route("/history/live/live.json", live_json, methods=["GET"]),
        Route("/history/{rest:path}", history_other, methods=["GET"]),
        Route(REVIEW_BASE, redirect(REVIEW_BASE + "/"), methods=["GET"]),
        *review_mount(REVIEW_BASE, proxy, strip=core_strip),
        *pred_mount(pred_proxy, cfg.review_root, review_package=cfg.review_package, strip=pkg_strip),
        # anything else under /review/: 404 (the same answer as an unknown or not-yours package)
        Route(REVIEW_BASE + "/{rest:path}", review_free, methods=["GET", "HEAD", "PUT", "POST", "DELETE"]),
    ]
    mod_routes, rules = M.load(M.Ctx(cfg))          # portal/modules/<id>.py plug-ins (BUILD_CONTRACTS.md section 1)
    routes.extend(mod_routes)
    # core pages (review, history): built-in defaults, replaced only by valid modules.json entries; a plug-in's own
    # ROLES win for its PREFIX. Read ONCE here: a role change in modules.json needs a restart.
    core = manifest_rules(load_manifest(cfg.manifest), {pr for pr, _ in rules})      # ValueError: refuse to start
    rules = sorted(rules + core, key=lambda pr: -len(pr[0]))
    rules_box[:] = rules

    writer = PA.Writer(cfg.state_dir)               # the Gate's audit catch-all (one worker thread)
    tokens = A.TokenStore(A.tokens_path(cfg))       # agent tokens: read on the first bearer request, never before
    missing = sorted(t for m, t in BEARER_ROUTES if not any(getattr(r, "path", None) == t for r in routes))
    if missing:                                     # a renamed route: that API call answers 401 until fixed
        log.warning("agent API: allowlisted routes that don't exist: %s", ", ".join(missing))

    async def sweeper():
        while True:
            await asyncio.sleep(SWEEP_S)
            try:
                writer.sweep()                       # memory only: due windows -> queued counter lines
            except Exception as e:                  # noqa: BLE001
                log.error("audit sweep failed (%s)", type(e).__name__)
            try:
                await asyncio.to_thread(tokens.flush)   # last_used, at most every LAST_USED_FLUSH_S (a merge)
            except Exception as e:                  # noqa: BLE001
                log.error("token last_used flush failed (%s)", type(e).__name__)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        await proxy.start()
        await pred_proxy.start()
        sweep = asyncio.create_task(sweeper())
        try:
            yield
        finally:
            sweep.cancel()
            await proxy.close()
            await pred_proxy.close()
            await asyncio.get_running_loop().run_in_executor(None, writer.close)   # open windows -> counter lines
            await asyncio.get_running_loop().run_in_executor(None, lambda: tokens.flush(force=True))

    star = Starlette(routes=routes, lifespan=lifespan)
    star.router.redirect_slashes = False
    pkg_name = cfg.review_package.name if cfg.review_package else None
    gate = Gate(star, auth, origins, rules, mode=cfg.auth, verifier=verifier, access_admin=access_admin,
                writer=writer, review_target=pkg_name if pkg_name and SAFE_ID_RE.match(pkg_name) else None,
                tokens=tokens)
    gate.proxy = proxy
    gate.pred_proxy = pred_proxy
    gate.auth = auth
    return gate


def default_review_root() -> Path | None:
    root = repo_config.laptop_root(required=False)
    return Path(root) / "review" if root else None


def check_review_package(pkg, environ=None) -> str | None:
    """At start: a WARNING (logged, and returned) when the core package (/review/) isn't the package of the
    review_server.py service on port REVIEW_PORT in the services config, or when that can't be checked. None = fine.
    An explicit --review-package still wins; this only says so."""
    svc, readable = services_review_package(REVIEW_PORT, environ)
    if not readable:
        msg = (f"/review/ package: the services config can't be read, so it can't be checked against the port "
               f"{REVIEW_PORT} review server (using {pkg or 'no package'})")
    elif svc is None:
        msg = (f"/review/ package: no review server on port {REVIEW_PORT} in the services config "
               f"(using {pkg or 'no package'})")
    elif not same_package(pkg, svc):
        msg = (f"/review/ package {pkg or '(none)'} is NOT the port {REVIEW_PORT} review server's package "
               f"({MRS._name(str(svc))}): /review/ shows a different package than that server")
    else:
        return None
    log.warning(msg)
    return msg


def build_config(args) -> Config:
    """Raises ValueError (access.ConfigError, or PyJWT missing) when access mode can't get its config."""
    registry = args.registry if args.registry else repo_config.registry_root(required=False)
    pkg = args.review_package or registry_review_package(registry)
    check_review_package(pkg)
    key = read_review_key(pkg)
    mode = getattr(args, "auth", None) or "key"
    access = None
    if mode == "access":
        try:
            from portal import access as AX
        except ImportError as e:
            raise ValueError(f"access mode needs PyJWT + cryptography (pip install -r requirements-portal.txt): "
                             f"{e}") from None
        access = AX.load_config(getattr(args, "access_config", None))
    return Config(registry=Path(registry) if registry else None, roster=args.roster or A.default_roster(),
                  state_dir=args.state_dir or A.default_state_dir(), review_upstream=args.review_upstream,
                  review_key=key, review_package=pkg, origins=tuple(args.origin or ()),
                  manifest=getattr(args, "modules", None) or MANIFEST,
                  pred_upstream=getattr(args, "pred_upstream", None) or f"http://127.0.0.1:{PRED_PORT}",
                  review_root=getattr(args, "review_root", None) or default_review_root(),
                  auth=mode, access=access)


def startup_lines(cfg: Config, host: str, port: int) -> list:
    """What runs, printed at start (no secrets)."""
    n = len(A.Roster(cfg.roster).people())
    access = cfg.auth == "access"
    if access:
        from portal import access as AX
        admin = cfg.access_admin if cfg.access_admin is not None else AX.admin_allowed()
        head = [
            f"[cj] CryoEV portal, Cloudflare ACCESS mode, on http://127.0.0.1:{port} and http://[::1]:{port} "
            f"(cloudflared in front; public origin {cfg.access.origin})",
            "[cj] sign-in: ONLY a verified Cf-Access-Jwt-Assertion JWT (RS256, aud, iss "
            f"{cfg.access.issuer}, exp/nbf leeway {AX.LEEWAY_S} s); key links (/login) 404, session cookies ignored",
            f"[cj] keys: {cfg.access.certs_url} (worker thread, {AX.FETCH_TIMEOUT_S:g} s timeout, refetch at most "
            f"once per {AX.REFETCH_S:g} s); no keys = everyone refused",
            "[cj] who: the JWT email must be the email of exactly one active roster person; admins "
            + ("ALLOWED (CJ_ACCESS_ADMIN=on)" if admin else "refused (CJ_ACCESS_ADMIN off: Admin is Tailscale only)"),
            ("[cj] guests: ON for %s (guest_email_domains; new emails there become role guest, open_to "
             "\"guests\" review sets only)" % ("ANY verified email (*)" if tuple(cfg.access.guest_domains) == ("*",)
                                                else "%d domain(s)" % len(cfg.access.guest_domains))
             if getattr(cfg.access, "guest_domains", ()) else "[cj] guests: off (no guest_email_domains)"),
            f"[cj] gate: deny by default; open without sign-in: {', '.join(sorted(OPEN))}; Origin on "
            f"{', '.join(sorted(UNSAFE))} must be {cfg.access.origin}"
            + (f" or {', '.join(cfg.origins)}" if cfg.origins else ""),
        ]
    else:
        head = [
            f"[cj] CryoEV portal on http://{host}:{port} (put tailscale serve :8446 in front)",
            f"[cj] gate: deny by default; open without a session: {', '.join(sorted(OPEN))}; "
            f"Origin check on {', '.join(sorted(UNSAFE))}",
        ]
    return head + [
        f"[cj] roster: {cfg.roster} ({n} people){'' if cfg.roster.is_file() else ' MISSING: nobody can sign in'}",
        (f"[cj] sessions: {cfg.state_dir / 'sessions.json'} (sha256 of session ids only)" if not access else
         "[cj] sessions: none (every request carries its own JWT)"),
        f"[cj] history: {cfg.registry or 'registry NOT FOUND'} (history.html + live/live.json only)",
        f"[cj] feedback: {FEEDBACK.feedback_path(cfg.state_dir)}",
        f"[cj] review: /review/ = shell, /review/app/ -> {cfg.review_upstream}; key from "
        + (f"{cfg.review_package}" if cfg.review_key else
           f"NOWHERE ({cfg.review_package or 'no package'}: no .review_key), so review answers 403"),
        "[cj] roles (read once, from built-in defaults + modules.json): "
        + "; ".join(f"{p} {'/'.join(r)}" for p, r in manifest_rules(manifest(cfg.manifest)))
        + "; plug-in modules: their own ROLES. Restart the portal after changing roles in modules.json",
        f"[cj] prediction packages: /review/<pred_ps_...>/ = shell, /review/<id>/app/ -> {cfg.pred_upstream}/<id>/; "
        f"keys from {cfg.review_root or 'NOWHERE (no review root): every package answers 404'}; owner or admin only",
        "[cj] sandbox: not proxied (link out to :8443)" if not access else
        "[cj] sandbox: hidden (its host:port links don't exist through the tunnel)",
        "[cj] logs: uvicorn access log off, proxy headers off; own access log with k= redacted"
        + ("; refusals logged with reason + Cf-Connecting-IP, never the token" if access else ""),
        f"[cj] audit: {PA.audit_path(cfg.state_dir)}: every {'/'.join(sorted(UNSAFE))} (done or refused; route "
        f"name + safe ids only), frequent saves counted per {PA.WINDOW_S // 60:g} min, the first sign-in per person "
        "per day; written off the event loop",
        ("[cj] agent API: OFF (CJ_API=off): every bearer request refused" if not api_enabled() else
         "[cj] agent API: refused on this door (tailnet-only for now)" if access else
         f"[cj] agent API: bearer tokens from {A.tokens_path(cfg)}; read-only allowlist of {len(BEARER_ROUTES)} "
         "routes, role capped at advanced, no cookie fallback (docs/API.md)"),
        f"[cj] about: /about (signed in) from {about_path()}"
        + ("" if about_path().is_file() else " (missing: placeholders shown)"),
        f"[cj] changes: /changes (signed in) from {changelog_path()}"
        + ("" if changelog_path().is_file() else " (missing: empty page)"),
    ]


def loopback_sockets(port: int) -> list:
    """Listening sockets on 127.0.0.1 AND [::1] (never a wildcard address), for access mode: cloudflared may resolve
    localhost either way. No IPv6 loopback on this machine = a warning and 127.0.0.1 only; any other bind error
    (e.g. the port is taken) raises OSError after closing what was opened."""
    out = []
    no_v6 = {errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT, 10047, 10049}       # + the Windows WSAE* numbers
    for fam, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        s = None
        try:
            if fam == socket.AF_INET6 and not socket.has_ipv6:
                raise OSError(errno.EAFNOSUPPORT, "no IPv6")
            s = socket.socket(fam, socket.SOCK_STREAM)
            if fam == socket.AF_INET6:
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            if os.name == "nt":                     # Windows SO_REUSEADDR would let another process share the port
                s.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
            else:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((addr, port))
            s.setblocking(False)
        except OSError as e:
            if s is not None:
                s.close()
            if fam == socket.AF_INET6 and e.errno in no_v6:
                print(f"[WARN] no IPv6 loopback here ({e}); listening on 127.0.0.1:{port} only", flush=True)
                continue
            for o in out:
                o.close()
            raise
        out.append(s)
    return out


def serve_sockets(server, sockets) -> None:
    """Run uvicorn on sockets we bound ourselves (a seam for the tests)."""
    server.run(sockets=sockets)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auth", choices=AUTH_MODES, default="key",
                    help="key = key links (tailnet, default); access = Cloudflare Access JWT only (portal/access.py)")
    ap.add_argument("--access-config", type=Path, default=None,
                    help="access mode config (default ~/.cryoev/cloudflare_access.json; env CJ_ACCESS_* override it)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address in key mode (default 127.0.0.1; tailscale serve fronts it). Access mode always "
                         "binds 127.0.0.1 and [::1]")
    ap.add_argument("--port", type=int, default=None, help=f"default {KEY_PORT} (key) / {ACCESS_PORT} (access)")
    ap.add_argument("--registry", type=Path, default=None, help="registry folder (default: data_utils.config)")
    ap.add_argument("--review-upstream", default=f"http://127.0.0.1:{REVIEW_PORT}")
    ap.add_argument("--review-package", type=Path, default=None,
                    help="the real review package (its .review_key is sent upstream); default: from the registry")
    ap.add_argument("--roster", type=Path, default=None, help=f"default {A.default_roster()}")
    ap.add_argument("--state-dir", type=Path, default=None, help=f"default {A.default_state_dir()}")
    ap.add_argument("--pred-upstream", default=f"http://127.0.0.1:{PRED_PORT}",
                    help="the multi-package review server (prediction packages)")
    ap.add_argument("--review-root", type=Path, default=None,
                    help="folder of the prediction review packages (default <CryoAI-laptop>/review)")
    ap.add_argument("--modules", type=Path, default=None,
                    help="the module manifest (default portal/modules.json); read once for the roles; unreadable = no start")
    ap.add_argument("--origin", action="append", default=None,
                    help="extra allowed Origin for PUT/POST/DELETE, e.g. https://<name>:8446 (repeatable)")
    args = ap.parse_args(argv)
    access = args.auth == "access"
    port = args.port or (ACCESS_PORT if access else KEY_PORT)
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout)
    gone = PA.actor_module().strip_env()             # here, never at import: the CLI imports portal modules.
    if gone:                                         # A server never credits people's actions to an agent, and
                                                     # the children it spawns inherit the clean env
        print(f"[cj] removed {', '.join(gone)} from this server's environment (agent attribution is for CLI runs "
              "only)", flush=True)
    try:
        cfg = build_config(args)
    except ValueError as e:                          # access mode without its config: no start
        print(f"[ERROR] refusing to start: {e}", flush=True)
        return 2
    if not access and args.host in ("0.0.0.0", "::"):
        print("[WARN] listening on every interface; P1 expects 127.0.0.1 behind tailscale serve", flush=True)
    if access and args.host != "127.0.0.1":
        print(f"[WARN] --host {args.host} ignored: access mode binds 127.0.0.1 and [::1] only", flush=True)
    try:
        app = create_app(cfg)
    except ValueError as e:                          # e.g. modules.json unreadable: no guessed roles, no start
        print(f"[ERROR] refusing to start: {e}", flush=True)
        return 2
    for line in startup_lines(cfg, args.host, port):
        print(line, flush=True)
    if not access:
        uvicorn.run(app, host=args.host, port=port, access_log=False, proxy_headers=False,
                    server_header=False, log_level="info")
        return 0
    try:
        socks = loopback_sockets(port)
    except OSError as e:
        print(f"[ERROR] refusing to start: can't listen on loopback port {port}: {e}", flush=True)
        return 2
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False,
                                           server_header=False, log_level="info"))
    serve_sockets(server, socks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
