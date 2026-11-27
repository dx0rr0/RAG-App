"""Usage limits for the public demo: a few questions per visitor and a daily ceiling for everyone.

The counters live in memory, so a restart resets them. The real backstop is the credit limit on
the demo's OpenRouter key; these limits only keep one visitor from spending it for everyone.
"""

import threading
import time
from collections import defaultdict, deque


class DemoLimiter:
    def __init__(self, per_ip_per_hour, questions_per_day, usd_per_day, clock=time.time):
        self.per_ip_per_hour = per_ip_per_hour
        self.questions_per_day = questions_per_day
        self.usd_per_day = usd_per_day
        self.clock = clock
        self._lock = threading.Lock()
        self._by_ip = defaultdict(deque)
        self._day = None
        self._questions = 0
        self._spent = 0.0

    def _roll_day(self, now):
        day = int(now // 86400)
        if day != self._day:
            self._day, self._questions, self._spent = day, 0, 0.0

    def check(self, ip):
        """Count a question from `ip`, or return why it is refused."""
        now = self.clock()
        with self._lock:
            self._roll_day(now)
            if self._questions >= self.questions_per_day or self._spent >= self.usd_per_day:
                return "The demo has reached its daily limit. Please come back tomorrow."
            recent = self._by_ip[ip]
            while recent and now - recent[0] > 3600:
                recent.popleft()
            if len(recent) >= self.per_ip_per_hour:
                return f"Demo limit: {self.per_ip_per_hour} questions per hour. Please try again later."
            recent.append(now)
            self._questions += 1
            return None

    def record_cost(self, cost_usd):
        with self._lock:
            self._roll_day(self.clock())
            self._spent += float(cost_usd or 0.0)


def client_ip(request):
    # Behind the hosting proxy the visitor is the first address in X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
