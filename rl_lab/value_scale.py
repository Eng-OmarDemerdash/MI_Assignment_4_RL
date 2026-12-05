"""The shared color scale for signed maze values."""

STOPS = (0.02, 0.12, 0.32, 0.60)
NEGATIVE = ("#f8dbd4", "#e99785", "#b53c35", "#8f221f")
POSITIVE = ("#d8efe2", "#91cdb1", "#2c7a58", "#14563d")
NEUTRAL = "#f0ede4"
DELIVERY_LIMIT = 25


def value_color(value: float, limit: float) -> tuple[str, str]:
    strength = abs(value) / limit
    band = sum(strength >= stop for stop in STOPS)
    if band == 0:
        return NEUTRAL, "#162a35"
    ramp = NEGATIVE if value < 0 else POSITIVE
    return ramp[band - 1], "#ffffff" if band >= 3 else "#162a35"
