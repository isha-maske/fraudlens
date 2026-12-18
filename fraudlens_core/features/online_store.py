"""Click-level features - ONLINE version (Redis), used by the real-time scorer.

One Lua script per click does everything in ONE round trip and ATOMICALLY:
counters (INCR), distinct counts (HyperLogLog PFADD/PFCOUNT), last-click time,
and running gap statistics (n, sum, sum of squares).

Atomicity note: Kafka partitions clicks by IP, so one scorer instance owns each IP.
The Lua script still makes each update atomic, so it stays correct even if that
assumption breaks (e.g. during a consumer-group rebalance).

Single-node note: the script touches keys it builds itself, which is fine on one Redis
node. On Redis Cluster you would wrap the IP in a hash tag, e.g. {ip}, so all keys of
one IP land in the same slot.
"""
from .click_features import BUCKET_SECONDS, PREV_GAP_MAX, gap_stats

LUA_FEATURES = """
local ip, app, dev, os_, ch = ARGV[1], ARGV[2], ARGV[3], ARGV[4], ARGV[5]
local ts = tonumber(ARGV[6])
local b = ARGV[7]
local ttl = 7200
local maxgap = tonumber(ARGV[8])
local eid = ARGV[9]

-- Idempotency: Kafka delivers at-least-once, so the same event can arrive twice
-- after a crash. Remember event ids for 1 hour and skip duplicates, otherwise the
-- counters would be inflated.
if eid and eid ~= '' then
  if not redis.call('SET', 'seen:'..eid, '1', 'NX', 'EX', 3600) then
    return false
  end
end

local function inc(k)
  local v = redis.call('INCR', k)
  redis.call('EXPIRE', k, ttl)
  return v
end
local function hll(k, v)
  redis.call('PFADD', k, v)
  redis.call('EXPIRE', k, ttl)
  return redis.call('PFCOUNT', k)
end

local c1 = inc('c:ip:'..b..':'..ip)
local c2 = inc('c:ipapp:'..b..':'..ip..':'..app)
local c3 = inc('c:ipappos:'..b..':'..ip..':'..app..':'..os_)
local c4 = inc('c:ipdevos:'..b..':'..ip..':'..dev..':'..os_)
local u1 = hll('u:app:'..b..':'..ip, app)
local u2 = hll('u:ch:'..b..':'..ip, ch)
local u3 = hll('u:dev:'..b..':'..ip, dev)

local lk = 'last:'..ip..':'..app..':'..dev..':'..os_
local last = redis.call('GET', lk)
redis.call('SET', lk, ts, 'EX', maxgap)
local gap = -1
if last then
  gap = ts - tonumber(last)
  if gap < 0 then gap = 0 end
  if gap > maxgap then gap = -1 end
end

local gk = 'g:'..ip..':'..app..':'..dev..':'..os_
local glast = redis.call('HGET', gk, 'last')
local n, s, ss = 0, '0', '0'
if glast then
  local g = ts - tonumber(glast)
  if g < 0 then g = 0 end
  n = redis.call('HINCRBY', gk, 'n', 1)
  s = redis.call('HINCRBYFLOAT', gk, 's', g)
  ss = redis.call('HINCRBYFLOAT', gk, 'ss', g * g)
else
  local cur = redis.call('HMGET', gk, 'n', 's', 'ss')
  n = tonumber(cur[1] or '0')
  s = cur[2] or '0'
  ss = cur[3] or '0'
end
redis.call('HSET', gk, 'last', ts)
redis.call('EXPIRE', gk, maxgap)
return {c1, c2, c3, c4, u1, u2, u3, tostring(gap), n, tostring(s), tostring(ss)}
"""


class OnlineFeatureStore:
    def __init__(self, redis_client):
        self.r = redis_client
        self.script = self.r.register_script(LUA_FEATURES)

    def update_and_get(self, ip, app, device, os_, channel, ts: int, event_id: str = ""):
        """Returns the feature dict, or None if this event_id was already processed."""
        bucket = ts // BUCKET_SECONDS
        res = self.script(args=[ip, app, device, os_, channel, ts, bucket, PREV_GAP_MAX, event_id])
        if res is None:
            return None
        c1, c2, c3, c4, u1, u2, u3, gap, n, s, ss = res
        dec = lambda x: x.decode() if isinstance(x, bytes) else x
        n = int(n)
        mean, std, cv = gap_stats([n], [float(dec(s))], [float(dec(ss))])
        return {
            "ip_cnt": int(c1), "ip_app_cnt": int(c2), "ip_app_os_cnt": int(c3),
            "ip_dev_os_cnt": int(c4), "ip_nu_app": int(u1), "ip_nu_channel": int(u2),
            "ip_nu_device": int(u3), "prev_gap": float(dec(gap)), "gap_n": n,
            "gap_mean": float(mean[0]), "gap_std": float(std[0]), "gap_cv": float(cv[0]),
            "hour": int((ts // 3600) % 24),
        }
