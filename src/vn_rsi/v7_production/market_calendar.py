"""Vietnamese Equity Market Calendar (`Asia/Ho_Chi_Minh`, UTC+7) & T+2.5 Settlement Clock.

Detects:
- Intraday sessions: Morning (09:00-11:30), Lunch (11:30-13:00), Afternoon/ATC (13:00-14:45).
- Weekends (Saturday, Sunday) & Vietnamese Exchange Holidays (2019-2027: New Year, Tet, Hung Kings, 30/4-1/5, 2/9).
- Automatic no-new-bar exchange holiday detection from live feeds.
- Circadian operating mode: `MODE_TRADING_DAY` vs `MODE_MARKET_CLOSED_WEEKLY_RSI`.
- Exact holiday-skipping T+2.5 settlement date computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

MODE_TRADING_DAY = "MODE_TRADING_DAY"
MODE_MARKET_CLOSED_WEEKLY_RSI = "MODE_MARKET_CLOSED_WEEKLY_RSI"


def _vn_tz() -> ZoneInfo | timezone:
    try:
        return ZoneInfo("Asia/Ho_Chi_Minh")
    except Exception:
        return timezone(timedelta(hours=7))


VN_TZ = _vn_tz()


def _date_range(start_str: str, end_str: str) -> set[date]:
    s = date.fromisoformat(start_str)
    e = date.fromisoformat(end_str)
    out: set[date] = set()
    cur = s
    while cur <= e:
        out.add(cur)
        cur += timedelta(days=1)
    return out


# Official HOSE / HNX Exchange Holiday Closures (2019-2027)
VN_EXCHANGE_HOLIDAYS: frozenset[date] = frozenset(
    set().union(
        # 2019
        _date_range("2019-01-01", "2019-01-01"),
        _date_range("2019-02-04", "2019-02-08"),
        _date_range("2019-04-15", "2019-04-15"),
        _date_range("2019-04-29", "2019-05-01"),
        _date_range("2019-09-02", "2019-09-02"),
        # 2020
        _date_range("2020-01-01", "2020-01-01"),
        _date_range("2020-01-23", "2020-01-29"),
        _date_range("2020-04-02", "2020-04-02"),
        _date_range("2020-04-30", "2020-05-01"),
        _date_range("2020-09-02", "2020-09-02"),
        # 2021
        _date_range("2021-01-01", "2021-01-01"),
        _date_range("2021-02-10", "2021-02-16"),
        _date_range("2021-04-21", "2021-04-21"),
        _date_range("2021-04-30", "2021-05-03"),
        _date_range("2021-09-02", "2021-09-03"),
        # 2022
        _date_range("2022-01-03", "2022-01-03"),
        _date_range("2022-01-31", "2022-02-04"),
        _date_range("2022-04-11", "2022-04-11"),
        _date_range("2022-05-02", "2022-05-03"),
        _date_range("2022-09-01", "2022-09-02"),
        # 2023
        _date_range("2023-01-02", "2023-01-02"),
        _date_range("2023-01-20", "2023-01-26"),
        _date_range("2023-05-01", "2023-05-03"),
        _date_range("2023-09-01", "2023-09-04"),
        # 2024
        _date_range("2024-01-01", "2024-01-01"),
        _date_range("2024-02-08", "2024-02-14"),
        _date_range("2024-04-18", "2024-04-18"),
        _date_range("2024-04-29", "2024-05-01"),
        _date_range("2024-09-02", "2024-09-03"),
        # 2025
        _date_range("2025-01-01", "2025-01-01"),
        _date_range("2025-01-27", "2025-01-31"),
        _date_range("2025-04-07", "2025-04-07"),
        _date_range("2025-04-30", "2025-05-02"),
        _date_range("2025-09-01", "2025-09-02"),
        # 2026
        _date_range("2026-01-01", "2026-01-02"),
        _date_range("2026-02-16", "2026-02-20"),
        _date_range("2026-04-27", "2026-04-27"),
        _date_range("2026-04-30", "2026-05-01"),
        _date_range("2026-09-01", "2026-09-02"),
        # 2027
        _date_range("2027-01-01", "2027-01-01"),
        _date_range("2027-02-05", "2027-02-11"),
        _date_range("2027-04-16", "2027-04-16"),
        _date_range("2027-04-30", "2027-05-03"),
        _date_range("2027-09-02", "2027-09-03"),
    )
)


@dataclass(frozen=True)
class CalendarStatus:
    local_datetime_iso: str
    local_date: date
    weekday_name: str
    is_weekend: bool
    is_vn_holiday: bool
    is_trading_day: bool
    session_phase: str
    operating_mode: str
    reason: str


class VNMarketCalendar:
    """Vietnamese Stock Exchange Calendar (HOSE/HNX/UPCoM, Asia/Ho_Chi_Minh UTC+7)."""

    MORNING_OPEN = time(9, 0)
    MORNING_CLOSE = time(11, 30)
    AFTERNOON_OPEN = time(13, 0)
    AFTERNOON_CLOSE = time(14, 45)

    def __init__(self, extra_holidays: set[date] | None = None) -> None:
        self.holidays: set[date] = set(VN_EXCHANGE_HOLIDAYS)
        if extra_holidays:
            self.holidays.update(extra_holidays)

    @staticmethod
    def to_vn_datetime(dt: datetime | date | None = None) -> datetime:
        if dt is None:
            return datetime.now(VN_TZ)
        if isinstance(dt, datetime):
            if dt.tzinfo is None:
                return dt.replace(tzinfo=VN_TZ)
            return dt.astimezone(VN_TZ)
        return datetime(dt.year, dt.month, dt.day, 15, 0, tzinfo=VN_TZ)

    def is_weekend(self, d: date) -> bool:
        return d.weekday() >= 5

    def is_holiday(self, d: date) -> bool:
        return d in self.holidays

    def is_trading_day(self, d: date) -> bool:
        return (not self.is_weekend(d)) and (not self.is_holiday(d))

    def get_session_phase(self, dt: datetime | None = None) -> str:
        vn_dt = self.to_vn_datetime(dt)
        d = vn_dt.date()
        if not self.is_trading_day(d):
            return "CLOSED_WEEKEND_OR_HOLIDAY"
        t = vn_dt.time()
        if t < self.MORNING_OPEN:
            return "PRE_MARKET"
        if self.MORNING_OPEN <= t <= self.MORNING_CLOSE:
            return "MORNING_SESSION"
        if self.MORNING_CLOSE < t < self.AFTERNOON_OPEN:
            return "LUNCH_BREAK"
        if self.AFTERNOON_OPEN <= t < self.AFTERNOON_CLOSE:
            return "AFTERNOON_SESSION"
        return "POST_CLOSE_ATC"

    def detect_exchange_holiday_from_bars(
        self,
        latest_bar_date: date | None,
        target_dt: datetime | None = None,
    ) -> bool:
        """Auto-detect unexpected exchange closure if post-ATC (after 15:05 ICT) has no new candle for today."""
        if latest_bar_date is None:
            return False
        vn_dt = self.to_vn_datetime(target_dt)
        if not self.is_trading_day(vn_dt.date()):
            return True
        if vn_dt.time() >= time(15, 5) and latest_bar_date < vn_dt.date():
            return True
        return False

    def get_status(
        self,
        dt: datetime | date | None = None,
        latest_bar_date: date | None = None,
    ) -> CalendarStatus:
        vn_dt = self.to_vn_datetime(dt)
        d = vn_dt.date()
        wknd = self.is_weekend(d)
        hol = self.is_holiday(d)
        no_bar_holiday = False
        if (not wknd) and (not hol) and latest_bar_date is not None:
            no_bar_holiday = self.detect_exchange_holiday_from_bars(latest_bar_date, vn_dt)

        is_open_day = (not wknd) and (not hol) and (not no_bar_holiday)
        mode = MODE_TRADING_DAY if is_open_day else MODE_MARKET_CLOSED_WEEKLY_RSI
        phase = self.get_session_phase(vn_dt) if is_open_day else "CLOSED_WEEKEND_OR_HOLIDAY"

        if wknd:
            reason = f"Weekend ({vn_dt.strftime('%A')}) -> Weekly Self-Improvement & CPCV Consolidation."
        elif hol:
            reason = f"Vietnamese Exchange Holiday ({d.isoformat()}) -> Weekly Self-Improvement & Consolidation."
        elif no_bar_holiday:
            reason = f"No new exchange candle past 15:05 ICT (latest={latest_bar_date}) -> Holiday Self-Improvement."
        else:
            reason = f"Active VN Trading Day ({d.isoformat()}, phase={phase})."

        return CalendarStatus(
            local_datetime_iso=vn_dt.isoformat(),
            local_date=d,
            weekday_name=vn_dt.strftime("%A"),
            is_weekend=wknd,
            is_vn_holiday=hol or no_bar_holiday,
            is_trading_day=is_open_day,
            session_phase=phase,
            operating_mode=mode,
            reason=reason,
        )

    def add_trading_days(self, start_date: date, n_days: int) -> date:
        """Advance `n_days` VN trading sessions forward (skipping weekends & holidays)."""
        cur = start_date
        remaining = max(0, int(n_days))
        while remaining > 0:
            cur += timedelta(days=1)
            if self.is_trading_day(cur):
                remaining -= 1
        return cur

    def trading_days_between(self, start_date: date, end_date: date) -> int:
        """Count trading sessions elapsed strictly after `start_date` up to `end_date`."""
        if end_date <= start_date:
            return 0
        cnt = 0
        cur = start_date + timedelta(days=1)
        while cur <= end_date:
            if self.is_trading_day(cur):
                cnt += 1
            cur += timedelta(days=1)
        return cnt

    def compute_t25_settlement_afternoon_date(self, buy_date: date) -> date:
        """Date shares bought on `buy_date` settle in VSDC afternoon clearing (T+2 afternoon)."""
        return self.add_trading_days(buy_date, 2)

    def compute_t25_available_eod_date(self, buy_date: date) -> date:
        """Conservative EOD sellable date matching VSDC T+2.5 & `min_holding_bars_eod=3`."""
        return self.add_trading_days(buy_date, 3)

    def get_settlement_stage(self, buy_date: date, current_date: date) -> str:
        elapsed = self.trading_days_between(buy_date, current_date)
        if elapsed <= 0:
            return "PENDING_T0"
        if elapsed == 1:
            return "PENDING_T1"
        if elapsed == 2:
            return "PENDING_T2"
        return "AVAILABLE_T25"
