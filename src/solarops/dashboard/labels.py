"""Plain-language words for the dashboard: what a client sees instead of model jargon.

No Streamlit here, so every rule is a small pure function that is easy to test.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    """How one alert kind is shown to a client."""

    label: str
    icon: str  # Material Symbols name, used as ":material/<icon>:"
    meaning: str
    action: str


PROBLEMS: dict[str, Problem] = {
    "dead_inverter": Problem(
        "Inverter stopped",
        "power_off",
        "Production fell to almost zero: the inverter or a breaker is off.",
        "Send a technician today to restart or repair the inverter.",
    ),
    "partial_loss": Problem(
        "Partial loss",
        "trending_down",
        "Output dropped suddenly and stayed low: often a string of panels "
        "disconnected, a blown fuse or a damaged module.",
        "Check the strings, fuses and connectors on the next visit.",
    ),
    "soiling": Problem(
        "Dirty panels",
        "cleaning_services",
        "Output slid down slowly over several weeks: dust or dirt is building up.",
        "Plan a cleaning (see the Cleaning plan page).",
    ),
    "shading": Problem(
        "Shading",
        "park",
        "Only some hours of the day are low: something now casts a shadow, such as "
        "a tree or a new building.",
        "Inspect the surroundings; trim the tree or move the affected panels.",
    ),
    "snow": Problem(
        "Snow",
        "ac_unit",
        "The loss started just after snowfall.",
        "Usually clears by itself; act only if it lasts.",
    ),
    "over_performance": Problem(
        "Data check",
        "sensors",
        "Measured more than physically expected: almost always a meter or data problem, "
        "not real extra energy.",
        "Check the meter and the data logger.",
    ),
}

CLEANING_ACTIONS = {
    "clean_now": ("Clean now", "cleaning_services", "red"),
    "wait_for_rain": ("Wait for the rain", "rainy", "blue"),
    "not_yet": ("Not needed yet", "check_circle", "green"),
}

DEMO_PREFIX = "Demo · "


def problem(kind: str) -> Problem:
    """The client wording of an alert kind (unknown kinds keep their code)."""
    return PROBLEMS.get(kind, Problem(kind, "warning", "", ""))


def site_label(name: str, measured: bool) -> str:
    """Measured sites are public US systems used as demos: say so."""
    return f"{DEMO_PREFIX}{name}" if measured else name


def health_band(score_pct: float) -> str:
    """Display band of a health score (production as % of expected)."""
    if score_pct >= 95:
        return "Healthy"
    if score_pct >= 85:
        return "Watch"
    return "Needs attention"


def weather_word(cloud_cover_pct: float, rain_mm: float) -> tuple[str, str]:
    """(word, Material icon) for one day, from daytime cloud cover and rain."""
    if rain_mm >= 1:
        return "Rain", "rainy"
    if cloud_cover_pct < 30:
        return "Sunny", "sunny"
    if cloud_cover_pct < 70:
        return "Partly cloudy", "partly_cloudy_day"
    return "Cloudy", "cloud"


def cumulative_savings(net_price: float, yearly_saving: list[float]) -> list[float]:
    """Money balance at the end of each year (year 0 = the purchase, then each saving)."""
    balance, out = -net_price, [-net_price]
    for saving in yearly_saving:
        balance += saving
        out.append(balance)
    return out


def money(tnd: float) -> str:
    return f"{tnd:,.0f} TND"


def energy(kwh: float) -> str:
    return f"{kwh / 1000:,.1f} MWh" if abs(kwh) >= 10_000 else f"{kwh:,.0f} kWh"
