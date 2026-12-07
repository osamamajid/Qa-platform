"""Background jobs (train / evaluate) with status kept in Redis so failures are visible in the admin UI."""
import json
import logging
import threading
import time
import traceback
import uuid

log = logging.getLogger("jobs")
KEY = "qa:jobs"          # Redis hash: job_id → JSON
KEEP = 50


def _put(r, job: dict) -> None:
    try:
        r.hset(KEY, job["id"], json.dumps(job, ensure_ascii=False))
        ids = sorted(r.hkeys(KEY), key=lambda k: json.loads(r.hget(KEY, k))["started_at"])
        for old in ids[:-KEEP]:
            r.hdel(KEY, old)
    except Exception:
        log.warning("could not store job status for %s", job["id"])


def run_job(redis, kind: str, target: str | None, fn, background: bool = True) -> str:
    job = {"id": uuid.uuid4().hex[:12], "kind": kind, "target": target, "status": "running",
           "started_at": time.time(), "finished_at": None, "error": None, "result": None}
    _put(redis, job)

    def work():
        try:
            res = fn()
            job.update(status="done", result=res if isinstance(res, (dict, str, int, float, type(None))) else str(res))
        except Exception as e:
            log.exception("job %s (%s) failed", job["id"], kind)
            job.update(status="failed", error=f"{type(e).__name__}: {e}"[:500],
                       result={"trace": traceback.format_exc()[-1500:]})
        job["finished_at"] = time.time()
        _put(redis, job)

    if background:
        threading.Thread(target=work, daemon=True).start()
    else:
        work()
    return job["id"]


def list_jobs(redis) -> list[dict]:
    try:
        jobs = [json.loads(v) for v in redis.hvals(KEY)]
    except Exception:
        return []
    return sorted(jobs, key=lambda j: -j["started_at"])
