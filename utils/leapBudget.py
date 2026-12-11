import os
import redis

DEFAULT_BUDGET_US = 180_000_000

BUDGET_KEY = "leap:qpu_budget_us"
CONSUMED_KEY = "leap:qpu_consumed_us"
INIT_KEY = "leap:budget_initialized"

def _client():
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "redis"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        db=0,
        decode_responses=True,
    )

def init_budget_once():
    r = _client()
    if r.set(INIT_KEY, "1", nx=True):  #solo se non esiste
        pipe = r.pipeline()
        pipe.set(BUDGET_KEY, DEFAULT_BUDGET_US)
        pipe.set(CONSUMED_KEY, 0)
        pipe.execute()
    return get_status()

def reset_budget():
    r = _client()

    pipe = r.pipeline()
    pipe.set(INIT_KEY, "1")
    pipe.set(BUDGET_KEY,DEFAULT_BUDGET_US)
    pipe.set(CONSUMED_KEY, 0)
    pipe.execute()
    return get_status()

def can_afford(estimated_us: int) -> bool:
    r = _client()
    left = int(r.get(BUDGET_KEY) or 0)
    return left >= int(estimated_us)

def charge(actual_us: int):
    if actual_us is None:
        return
    actual_us = int(actual_us)
    r = _client()
    pipe = r.pipeline()
    pipe.incrby(CONSUMED_KEY, actual_us)
    pipe.decrby(BUDGET_KEY, actual_us)
    pipe.execute()

def get_status():
    r = _client()
    return {
        "remaining_us": int(r.get(BUDGET_KEY) or 0),
        "consumed_us": int(r.get(CONSUMED_KEY) or 0),
    }