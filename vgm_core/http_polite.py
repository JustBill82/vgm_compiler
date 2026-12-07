"""vgm_core/http_polite.py — Subject-Agnostic Rate-Limit-Proof HTTP, Provenance & Bundle Helper.

Enforces strict datacenter / Colab-safe network invariants so shared GCP egress IPs
never trigger 403, 429, or 503 bans when querying public geospatial APIs or media archives:
  1. Policy-compliant User-Agent & Api-User-Agent headers (never default python-requests or spoofed UA).
  2. Concurrency = 1 serial token bucket on a single persistent requests.Session (pool_maxsize=2).
  3. Batched MediaWiki/Wikimedia Commons metadata queries (50 titles/call, maxlag=5, iiurlwidth=4096).
  4. Varnish edge-cache preferral (4096px thumburl when native width > 4096px, instant 429 fallback).
  5. Retry-After header + exponential backoff (8s, 20s, 45s) on HTTP 429/503.
  6. Resumable SHA-256 disk cache + HTTP Range streaming (1 MB chunks) + atomic provenance ledger.
  7. Zero-network offline .tar.zst bundle pack/unpack for Colab L4 NVMe workflows.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests
from requests.adapters import HTTPAdapter

DEFAULT_USER_AGENT = (
    "VGMCompilerResearch/1.0 "
    "(https://github.com/wftucker/vgm_compiler; archaeological-lidar-research) "
    "python-requests/2.x"
)

BACKOFF_SCHEDULE_S: tuple[float, ...] = (8.0, 20.0, 45.0)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_env_paths(
    env: str,
    *,
    project_slug: str,
    local_project_dir: str | Path,
    local_bulk_dir: str | Path,
    colab_work_root: str | Path = "/content",
    colab_drive_bundles: str | Path = "/content/drive/MyDrive/vgm_bundles",
) -> dict[str, Path]:
    """Resolve working, output, bulk cache, and bundle paths for `--env {local,colab}`."""
    env_l = env.strip().lower()
    if env_l not in ("local", "colab"):
        raise ValueError(f"Unsupported --env {env!r}; expected 'local' or 'colab'")
    if env_l == "local":
        proj_dir = Path(local_project_dir).resolve()
        bulk_dir = Path(local_bulk_dir)
        out_dir = proj_dir / "out"
        bundle_path = bulk_dir / f"{project_slug}_bundle.tar.zst"
    else:
        base = Path(colab_work_root) / project_slug
        proj_dir = base
        bulk_dir = base / "bulk"
        out_dir = base / "out"
        bundle_path = Path(colab_drive_bundles) / f"{project_slug}_bundle.tar.zst"
    proj_dir.mkdir(parents=True, exist_ok=True)
    bulk_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "env": Path(env_l),
        "project_dir": proj_dir,
        "bulk_dir": bulk_dir,
        "out_dir": out_dir,
        "bundle_path": bundle_path,
        "provenance_path": out_dir / "provenance_manifest.json",
    }


class ProvenanceLedger:
    """Persistent SHA-256 & HTTP audit ledger (`provenance_manifest.json`)."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.path = Path(manifest_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self._by_path: dict[str, dict[str, Any]] = {}
        self._by_url: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                recs = data.get("fetches", data) if isinstance(data, dict) else data
                if isinstance(recs, list):
                    self.records = recs
                    for rec in recs:
                        if rec.get("local_path") and rec.get("sha256"):
                            self._by_path[str(rec["local_path"])] = rec
                        if rec.get("url") and rec.get("sha256"):
                            self._by_url[str(rec["url"])] = rec
            except Exception:
                self.records = []

    def lookup_cached(self, dest_path: str | Path) -> dict[str, Any] | None:
        p = Path(dest_path)
        if not p.is_file() or p.stat().st_size <= 0:
            return None
        key = str(p)
        rec = self._by_path.get(key)
        if rec is None:
            # Also match by basename in case bundle was unpacked to a different mount (e.g. /content)
            name = p.name
            for r in reversed(self.records):
                lp = r.get("local_path")
                if lp and Path(lp).name == name and r.get("sha256"):
                    rec = r
                    break
        if rec is None:
            return None
        if int(rec.get("bytes", -1)) == p.stat().st_size:
            actual_sha = sha256_file(p)
            if actual_sha == rec.get("sha256"):
                return rec
        return None

    def record(
        self,
        *,
        url: str,
        http_status: int,
        sha256: str,
        n_bytes: int,
        license_str: str = "",
        attribution: str = "",
        elapsed_s: float = 0.0,
        local_path: str | Path | None = None,
        cached_hit: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "url": str(url),
            "http_status": int(http_status),
            "sha256": str(sha256),
            "bytes": int(n_bytes),
            "license": str(license_str),
            "attribution": str(attribution),
            "elapsed_s": round(float(elapsed_s), 4),
            "local_path": str(local_path) if local_path is not None else None,
            "cached_hit": bool(cached_hit),
            "timestamp_utc": _utc_now_iso(),
        }
        if note:
            entry["note"] = str(note)
        self.records.append(entry)
        if local_path is not None and sha256:
            self._by_path[str(local_path)] = entry
        if url and sha256:
            self._by_url[str(url)] = entry
        self.save()
        return entry

    def save(self) -> None:
        payload = {
            "schema_version": "1.0",
            "updated_utc": _utc_now_iso(),
            "total_records": len(self.records),
            "fetches": self.records,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


@dataclass
class FetchResult:
    ok: bool
    url: str
    http_status: int
    local_path: Path | None
    sha256: str
    n_bytes: int
    elapsed_s: float
    cached_hit: bool
    error: str = ""


class PoliteHttpClient:
    """Strict concurrency=1 rate-limit-proof HTTP client with provenance logging."""

    def __init__(
        self,
        ledger: ProvenanceLedger,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        min_binary_interval_s: float = 1.25,
        min_tile_interval_s: float = 0.80,
        jitter_s: float = 0.25,
        offline: bool = False,
        seed: int = 2026,
    ) -> None:
        self.ledger = ledger
        self.min_binary_interval_s = float(min_binary_interval_s)
        self.min_tile_interval_s = float(min_tile_interval_s)
        self.jitter_s = float(jitter_s)
        self.offline = bool(offline)
        self._rng = random.Random(seed)
        self._last_req_ts: float = 0.0

        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Api-User-Agent": user_agent,
                "Accept-Encoding": "gzip",
            }
        )

    def _pace(self, min_interval_s: float) -> None:
        if min_interval_s <= 0.0:
            return
        now = time.monotonic()
        wait = (self._last_req_ts + min_interval_s + self._rng.uniform(0.0, self.jitter_s)) - now
        if wait > 0.0:
            time.sleep(wait)

    def _retry_delay(self, resp: requests.Response | None, attempt: int) -> float:
        base = BACKOFF_SCHEDULE_S[min(attempt, len(BACKOFF_SCHEDULE_S) - 1)]
        if resp is not None:
            ra = resp.headers.get("Retry-After")
            if ra:
                try:
                    return max(float(int(ra)), base)
                except ValueError:
                    pass
        return base + self._rng.uniform(0.5, 2.0)

    def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        timeout: tuple[float, float] = (15.0, 45.0),
        license_str: str = "",
        attribution: str = "",
        pace_s: float = 0.35,
        record_provenance: bool = True,
    ) -> tuple[int, dict[str, Any] | None, str]:
        """Polite serial JSON GET honoring Retry-After and exponential backoff."""
        if self.offline:
            return 0, None, "offline_mode"
        last_err = ""
        last_status = 0
        for attempt in range(len(BACKOFF_SCHEDULE_S) + 1):
            self._pace(pace_s)
            t0 = time.monotonic()
            try:
                resp = self.session.get(url, params=params, timeout=timeout)
                self._last_req_ts = time.monotonic()
                elapsed = self._last_req_ts - t0
                last_status = resp.status_code
                if resp.status_code in (429, 503):
                    if attempt < len(BACKOFF_SCHEDULE_S):
                        time.sleep(self._retry_delay(resp, attempt))
                        continue
                    last_err = f"HTTP {resp.status_code} after retries"
                    break
                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    break
                raw = resp.content
                data = resp.json()
                if record_provenance:
                    self.ledger.record(
                        url=resp.url,
                        http_status=resp.status_code,
                        sha256=hashlib.sha256(raw).hexdigest(),
                        n_bytes=len(raw),
                        license_str=license_str,
                        attribution=attribution,
                        elapsed_s=elapsed,
                    )
                return resp.status_code, data, ""
            except Exception as exc:
                self._last_req_ts = time.monotonic()
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < len(BACKOFF_SCHEDULE_S):
                    time.sleep(self._retry_delay(None, attempt))
                    continue
                break
        if record_provenance:
            self.ledger.record(
                url=url,
                http_status=last_status,
                sha256="",
                n_bytes=0,
                license_str=license_str,
                attribution=attribution,
                elapsed_s=0.0,
                note=last_err[:300],
            )
        return last_status, None, last_err

    def download_file(
        self,
        url: str,
        dest_path: str | Path,
        *,
        params: Mapping[str, Any] | None = None,
        timeout: tuple[float, float] = (15.0, 90.0),
        pace_s: float | None = None,
        resumable_range: bool = True,
        chunk_bytes: int = 1 << 20,
        license_str: str = "",
        attribution: str = "",
        note: str = "",
        fallback_url_on_429: str | None = None,
        min_valid_bytes: int = 64,
        verify_content_type_not_html: bool = True,
    ) -> FetchResult:
        """Download binary file with SHA-256 disk-cache short-circuit, Range resume, and 429/503 backoff."""
        dst = Path(dest_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        # 1. Zero-network SHA-256 disk cache hit check
        cached = self.ledger.lookup_cached(dst)
        if cached is not None:
            return FetchResult(
                ok=True,
                url=str(cached.get("url", url)),
                http_status=int(cached.get("http_status", 200)),
                local_path=dst,
                sha256=str(cached["sha256"]),
                n_bytes=int(cached["bytes"]),
                elapsed_s=0.0,
                cached_hit=True,
            )
        # Also allow reusing an already-unpacked non-empty file in offline mode
        if self.offline:
            if dst.is_file() and dst.stat().st_size >= min_valid_bytes:
                digest = sha256_file(dst)
                sz = dst.stat().st_size
                self.ledger.record(
                    url=url,
                    http_status=200,
                    sha256=digest,
                    n_bytes=sz,
                    license_str=license_str,
                    attribution=attribution,
                    elapsed_s=0.0,
                    local_path=dst,
                    cached_hit=True,
                    note="offline_bundle_cache",
                )
                return FetchResult(True, url, 200, dst, digest, sz, 0.0, True)
            return FetchResult(False, url, 0, None, "", 0, 0.0, False, "offline_missing_file")

        interval = self.min_binary_interval_s if pace_s is None else float(pace_s)
        cur_url = url
        part_path = dst.with_suffix(dst.suffix + ".part")
        last_status = 0
        last_err = ""

        for attempt in range(len(BACKOFF_SCHEDULE_S) + 1):
            self._pace(interval)
            headers: dict[str, str] = {}
            existing_part = part_path.stat().st_size if (resumable_range and part_path.is_file()) else 0
            if existing_part > 0:
                headers["Range"] = f"bytes={existing_part}-"
            t0 = time.monotonic()
            try:
                with self.session.get(
                    cur_url, params=params, headers=headers, stream=True, timeout=timeout
                ) as resp:
                    self._last_req_ts = time.monotonic()
                    last_status = resp.status_code

                    if resp.status_code == 429 and fallback_url_on_429 and cur_url != fallback_url_on_429:
                        # Immediately drop to 4096px Varnish edge-cache URL on 429
                        cur_url = fallback_url_on_429
                        params = None
                        if part_path.is_file():
                            part_path.unlink(missing_ok=True)
                        time.sleep(self._retry_delay(resp, 0))
                        continue

                    if resp.status_code in (429, 503):
                        if attempt < len(BACKOFF_SCHEDULE_S):
                            time.sleep(self._retry_delay(resp, attempt))
                            continue
                        last_err = f"HTTP {resp.status_code} after retries"
                        break

                    if resp.status_code not in (200, 206):
                        last_err = f"HTTP {resp.status_code}"
                        break

                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if verify_content_type_not_html and ("text/html" in ctype or "application/xml" in ctype or "text/xml" in ctype):
                        snippet = resp.text[:240].replace("\n", " ")
                        last_err = f"Unexpected {ctype}: {snippet}"
                        break

                    mode = "ab" if (resp.status_code == 206 and existing_part > 0) else "wb"
                    with open(part_path, mode) as out_f:
                        for chunk in resp.iter_content(chunk_size=chunk_bytes):
                            if chunk:
                                out_f.write(chunk)
                    elapsed = time.monotonic() - t0
                    sz = part_path.stat().st_size
                    if sz < min_valid_bytes:
                        last_err = f"Downloaded file too small ({sz} bytes)"
                        part_path.unlink(missing_ok=True)
                        break

                    os.replace(part_path, dst)
                    digest = sha256_file(dst)
                    self.ledger.record(
                        url=resp.url,
                        http_status=resp.status_code,
                        sha256=digest,
                        n_bytes=sz,
                        license_str=license_str,
                        attribution=attribution,
                        elapsed_s=elapsed,
                        local_path=dst,
                        cached_hit=False,
                        note=note,
                    )
                    return FetchResult(True, resp.url, resp.status_code, dst, digest, sz, elapsed, False)
            except Exception as exc:
                self._last_req_ts = time.monotonic()
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < len(BACKOFF_SCHEDULE_S):
                    time.sleep(self._retry_delay(None, attempt))
                    continue
                break

        self.ledger.record(
            url=cur_url,
            http_status=last_status,
            sha256="",
            n_bytes=0,
            license_str=license_str,
            attribution=attribution,
            elapsed_s=0.0,
            local_path=None,
            cached_hit=False,
            note=last_err[:300],
        )
        return FetchResult(False, cur_url, last_status, None, "", 0, 0.0, False, last_err)

    # ------------------------------------------------------------------
    # Wikimedia Commons Batched API Helpers
    # ------------------------------------------------------------------
    def commons_query_category_files(
        self,
        category_title: str,
        *,
        gcmlimit: int = 50,
        max_pages: int = 3,
        iiurlwidth: int = 4096,
        maxlag: int = 5,
    ) -> list[dict[str, Any]]:
        """Batch-query up to `gcmlimit * max_pages` files in a Wikimedia Commons category (50/call)."""
        if not category_title.startswith("Category:"):
            category_title = f"Category:{category_title}"
        api_url = "https://commons.wikimedia.org/w/api.php"
        items: list[dict[str, Any]] = []
        cont: dict[str, str] = {}

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "generator": "categorymembers",
                "gcmtitle": category_title,
                "gcmtype": "file",
                "gcmlimit": str(min(50, max(1, int(gcmlimit)))),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata|metadata",
                "iiurlwidth": str(int(iiurlwidth)),
                "maxlag": str(int(maxlag)),
            }
            params.update(cont)
            status, data, err = self.get_json(
                api_url,
                params=params,
                license_str="Wikimedia Commons API metadata (CC0)",
                attribution="Wikimedia Commons contributors",
                pace_s=0.45,
            )
            if status != 200 or not data:
                break
            pages = data.get("query", {}).get("pages", [])
            for pg in pages:
                ii_list = pg.get("imageinfo") or []
                if not ii_list:
                    continue
                ii = ii_list[0]
                ext = ii.get("extmetadata") or {}
                meta_raw = ii.get("metadata") or []
                meta_map: dict[str, Any] = {}
                for entry in meta_raw:
                    if isinstance(entry, dict) and "name" in entry:
                        meta_map[str(entry["name"])] = entry.get("value")
                items.append(
                    {
                        "pageid": pg.get("pageid"),
                        "title": pg.get("title", ""),
                        "category": category_title,
                        "url": ii.get("url", ""),
                        "thumburl": ii.get("thumburl", ""),
                        "width": int(ii.get("width") or 0),
                        "height": int(ii.get("height") or 0),
                        "size": int(ii.get("size") or 0),
                        "mime": str(ii.get("mime") or ""),
                        "extmetadata": {
                            k: (v.get("value") if isinstance(v, dict) else v)
                            for k, v in ext.items()
                        },
                        "exif": meta_map,
                    }
                )
            if "continue" in data and isinstance(data["continue"], dict):
                cont = {k: str(v) for k, v in data["continue"].items()}
            else:
                break
        return items

    def commons_download_image(
        self,
        item: Mapping[str, Any],
        dest_path: str | Path,
        *,
        edge_cache_width: int = 4096,
    ) -> FetchResult:
        """Polite serial Wikimedia image fetch with Varnish 4096px edge-cache preferral & 429 fallback."""
        native_w = int(item.get("width") or 0)
        native_url = str(item.get("url") or "")
        thumb_url = str(item.get("thumburl") or "")
        if native_w > edge_cache_width and thumb_url:
            primary = thumb_url
            fallback = None
        else:
            primary = native_url or thumb_url
            fallback = thumb_url if (thumb_url and thumb_url != primary) else None

        ext = item.get("extmetadata") or {}
        lic = str(ext.get("LicenseShortName") or ext.get("License") or "unknown")
        artist = str(ext.get("Artist") or ext.get("Credit") or "Wikimedia Commons contributor")
        # Strip simple HTML tags from artist string
        import re
        artist_clean = re.sub(r"<[^>]+>", "", artist).strip()[:200]
        return self.download_file(
            primary,
            dest_path,
            pace_s=self.min_binary_interval_s,
            resumable_range=False,
            license_str=lic,
            attribution=artist_clean,
            note=f"commons_file={item.get('title','')}",
            fallback_url_on_429=fallback,
            min_valid_bytes=4096,
        )


# ---------------------------------------------------------------------------
# Portable .tar.zst Colab Handoff Bundle Helpers
# ---------------------------------------------------------------------------
def pack_zstd_bundle(
    bundle_path: str | Path,
    base_dir: str | Path,
    rel_paths: Sequence[str | Path],
    *,
    zstd_level: int = 10,
) -> dict[str, Any]:
    """Create a reproducible zstd-compressed tar archive of curated research inputs."""
    bp = Path(bundle_path)
    bp.parent.mkdir(parents=True, exist_ok=True)
    bd = Path(base_dir).resolve()
    valid_rels: list[str] = []
    for rp in rel_paths:
        p = bd / rp
        if p.exists():
            valid_rels.append(str(rp))
    if not valid_rels:
        raise ValueError(f"No existing paths under {bd} to pack into {bp}")

    tar_bin = shutil.which("tar") or "tar"
    zstd_bin = shutil.which("zstd")
    t0 = time.monotonic()
    if zstd_bin:
        # Use explicit zstd pipe for portable level/threads across GNU tar versions
        p_tar = subprocess.Popen(
            [tar_bin, "-cf", "-", "-C", str(bd), *valid_rels],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        p_zst = subprocess.Popen(
            [zstd_bin, f"-{int(zstd_level)}", "-T0", "-f", "-o", str(bp)],
            stdin=p_tar.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert p_tar.stdout is not None
        p_tar.stdout.close()
        _, zerr = p_zst.communicate()
        _, terr = p_tar.communicate()
        if p_tar.returncode != 0 or p_zst.returncode != 0:
            raise RuntimeError(f"Bundle pack failed: tar={terr.decode()} zstd={zerr.decode()}")
    else:
        raise RuntimeError("zstd binary required to pack .tar.zst bundle")

    elapsed = time.monotonic() - t0
    sz = bp.stat().st_size
    return {
        "bundle_path": str(bp),
        "bytes": sz,
        "mb": round(sz / (1024 * 1024), 2),
        "sha256": sha256_file(bp),
        "entries": valid_rels,
        "elapsed_s": round(elapsed, 2),
    }


def unpack_zstd_bundle_if_present(
    bundle_path: str | Path,
    dest_dir: str | Path,
) -> bool:
    """If a pre-packed .tar.zst bundle exists (e.g. on Colab Drive), unpack straight to local NVMe."""
    bp = Path(bundle_path)
    if not bp.is_file() or bp.stat().st_size <= 0:
        return False
    dd = Path(dest_dir)
    dd.mkdir(parents=True, exist_ok=True)
    tar_bin = shutil.which("tar") or "tar"
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        p_zst = subprocess.Popen(
            [zstd_bin, "-dc", str(bp)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        p_tar = subprocess.Popen(
            [tar_bin, "-xf", "-", "-C", str(dd)],
            stdin=p_zst.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert p_zst.stdout is not None
        p_zst.stdout.close()
        _, terr = p_tar.communicate()
        _, zerr = p_zst.communicate()
        if p_zst.returncode != 0 or p_tar.returncode != 0:
            raise RuntimeError(f"Bundle unpack failed: zstd={zerr.decode()} tar={terr.decode()}")
    else:
        subprocess.run([tar_bin, "--zstd", "-xf", str(bp), "-C", str(dd)], check=True)
    return True
