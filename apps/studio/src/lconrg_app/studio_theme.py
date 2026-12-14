"""Validated palettes for the native Studio workspace."""

from collections.abc import Mapping
from dataclasses import dataclass
from re import compile as compile_regex

import streamlit as st

_HEX = compile_regex(r"#[0-9a-fA-F]{6}")
_PRESETS = {
    "Chalk & Pine": ("#f5f3eb", "#13654f", "#547469"),
    "Slate & Ocean": ("#eef3f6", "#15547b", "#595b87"),
    "Parchment & Plum": ("#f6efe9", "#713750", "#5d667f"),
}
_CORPORATE = "Corporate"
_INK = "#152c26"
_WHITE = "#ffffff"


def _hex(value: str) -> str:
    if not isinstance(value, str) or _HEX.fullmatch(value) is None:
        raise ValueError("Theme colours must use six-digit hex, for example #13654F.")
    return value.lower()


def _rgb(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _luminance(colour: str) -> float:
    channels = [channel / 255 for channel in _rgb(colour)]
    linear = [
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels
    ]
    return sum(
        v * weight for v, weight in zip(linear, (0.2126, 0.7152, 0.0722), strict=True)
    )


def contrast_ratio(foreground: str, background: str) -> float:
    """Return the WCAG relative luminance contrast ratio for two hex colours."""
    low, high = sorted((_luminance(_hex(foreground)), _luminance(_hex(background))))
    return (high + 0.05) / (low + 0.05)


def _mix(first: str, second: str, amount: float) -> str:
    return "#" + "".join(
        f"{round(x * (1 - amount) + y * amount):02x}"
        for x, y in zip(_rgb(first), _rgb(second), strict=True)
    )


def _readable(colour: str, canvas: str) -> str:
    for step in range(101):
        candidate = _mix(colour, "#000000", step / 100)
        surfaces = (canvas, _WHITE, _mix(candidate, _WHITE, 0.9))
        if min(contrast_ratio(candidate, surface) for surface in surfaces) >= 4.5:
            return candidate
    return "#000000"


@dataclass(frozen=True)
class StudioTheme:
    """Store a named preset and two validated, unadjusted corporate colours."""

    preset: str = "Chalk & Pine"
    brand_primary: str = "#13654f"
    chart_secondary: str = "#547469"

    def __post_init__(self) -> None:
        """Reject invalid palettes or unsafe CSS values."""
        if self.preset not in (*_PRESETS, _CORPORATE):
            raise ValueError("Unknown Studio palette.")
        object.__setattr__(self, "brand_primary", _hex(self.brand_primary))
        object.__setattr__(self, "chart_secondary", _hex(self.chart_secondary))

    def to_dict(self) -> dict[str, str]:
        """Return the small, version-independent draft payload."""
        return {
            "preset": self.preset,
            "brand_primary": self.brand_primary,
            "chart_secondary": self.chart_secondary,
        }

    @classmethod
    def from_dict(cls, raw: object) -> "StudioTheme":
        """Restore a theme safely; absent or malformed settings use the default."""
        if isinstance(raw, Mapping):
            try:
                return cls(raw["preset"], raw["brand_primary"], raw["chart_secondary"])
            except (KeyError, ValueError, TypeError):
                pass
        return cls()

    def tokens(self) -> dict[str, str]:
        """Resolve all visual tokens and protect emphasis and line contrasts."""
        canvas, brand, chart = _PRESETS.get(
            self.preset,
            (_PRESETS["Chalk & Pine"][0], self.brand_primary, self.chart_secondary),
        )
        brand = _readable(brand, canvas)
        chart = _readable(chart, canvas)
        return {
            "canvas_bg": canvas,
            "card_bg": _WHITE,
            "border_color": _mix(brand, _WHITE, 0.76),
            "text_primary": _INK,
            "text_muted": "#4f635b",
            "brand_primary": brand,
            "chart_secondary": chart,
            "pill_bg": _mix(brand, _WHITE, 0.9),
            "delta_increase_bg": "#fbe9e2",
            "delta_increase_text": "#873b25",
            "delta_decrease_bg": "#dceee3",
            "delta_decrease_text": "#285439",
            "warning_bg": "#f1e9d2",
            "warning_text": "#674b17",
        }


DEFAULT_THEME = StudioTheme()

_CSS_ALIAS = {
    "chalk": "canvas_bg",
    "sheet": "card_bg",
    "ink": "text_primary",
    "pine": "brand_primary",
    "muted": "text_muted",
    "rule": "border_color",
    "pill": "pill_bg",
    "baseline": "chart_secondary",
    "warm": "delta_increase_text",
    "amber": "warning_text",
    "amber-bg": "warning_bg",
}


def theme_css(theme: StudioTheme) -> str:
    """Create a scoped stylesheet from checked hex tokens only."""
    tokens = theme.tokens()
    lines = [
        f"--studio-{name.replace('_', '-')}: {value};" for name, value in tokens.items()
    ]
    lines.extend(
        f"--studio-{name}: {tokens[original]};" for name, original in _CSS_ALIAS.items()
    )
    return (
        "body:has(.st-key-studio_shell), .st-key-studio_shell {\n"
        + "\n".join(lines)
        + "\n}"
    )


def theme_controls(theme: StudioTheme) -> StudioTheme:
    """Render native theme controls and return the current palette choice."""
    options = (*_PRESETS, _CORPORATE)
    # Changing the stored draft theme intentionally reconstructs the controls.
    scope = f"studio_theme_{theme.preset}_{theme.brand_primary}_{theme.chart_secondary}"
    preset = st.selectbox(
        "Theme", options, index=options.index(theme.preset), key=scope
    )
    if preset != _CORPORATE:
        return StudioTheme(preset, theme.brand_primary, theme.chart_secondary)
    brand = st.color_picker(
        "Corporate accent", theme.brand_primary, key=f"{scope}_brand"
    )
    chart = st.color_picker(
        "Comparison curve", theme.chart_secondary, key=f"{scope}_chart"
    )
    chosen = StudioTheme(_CORPORATE, brand, chart)
    tokens = chosen.tokens()
    if tokens["brand_primary"] != brand or tokens["chart_secondary"] != chart:
        st.caption(
            "Very light colours are darkened in Studio to keep text and lines readable."
        )
    return chosen
