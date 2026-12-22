"""Runs the sync every day at 00:00 (Asia/Kolkata by default) with APScheduler."""
import logging
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from . import config, db, sync

log = logging.getLogger("scheduler")
_sched = None

def start(after):
    global _sched
    if not config.SYNC_ENABLED:
        log.info("daily sync disabled (SYNC_ENABLED=0)")
        return
    _sched = BackgroundScheduler(timezone=config.TZ_NAME)
    _sched.add_job(lambda: sync.run_sync("schedule", after=after),
                   CronTrigger(hour=config.SYNC_HOUR, minute=config.SYNC_MINUTE, timezone=config.TZ_NAME),
                   id="daily_sync", max_instances=1, coalesce=True, misfire_grace_time=6 * 3600,
                   replace_existing=True)
    _sched.start()
    log.info("daily sync scheduled at %02d:%02d %s", config.SYNC_HOUR, config.SYNC_MINUTE, config.TZ_NAME)
    if config.SYNC_CATCH_UP and _missed_todays_run():
        log.info("today's scheduled sync was missed (machine was off?) - running it now")
        threading.Thread(target=lambda: sync.run_sync("catch-up", after=after), daemon=True).start()

def _missed_todays_run() -> bool:
    tz = ZoneInfo(config.TZ_NAME)
    today_run = datetime.now(tz).replace(hour=config.SYNC_HOUR, minute=config.SYNC_MINUTE, second=0, microsecond=0)
    last = db.last_success()
    if not last:
        return True
    done = datetime.fromisoformat(last["finished_at"] or last["started_at"]).astimezone(tz)
    return done < today_run

def next_run():
    if _sched:
        j = _sched.get_job("daily_sync")
        if j and j.next_run_time:
            return j.next_run_time.isoformat()
    return None

def stop():
    if _sched:
        _sched.shutdown(wait=False)
