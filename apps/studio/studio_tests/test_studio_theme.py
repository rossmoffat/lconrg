"""Test safe Studio palettes and draft settings without a browser."""

import pytest

from lconrg_app.studio_theme import (
    DEFAULT_THEME,
    StudioTheme,
    contrast_ratio,
    theme_css,
)


@pytest.mark.parametrize(
    "theme",
    [
        DEFAULT_THEME,
        StudioTheme("Slate & Ocean"),
        StudioTheme("Parchment & Plum"),
        StudioTheme("Corporate", "#ffffff", "#ffff00"),
        StudioTheme("Corporate", "#000000", "#eeeaff"),
    ],
)
def test_token_contrast_and_round_trip(theme):
    tokens = theme.tokens()
    for token in ("text_primary", "text_muted", "brand_primary", "chart_secondary"):
        for surface in ("card_bg", "canvas_bg"):
            assert contrast_ratio(tokens[token], tokens[surface]) >= 4.5
    for direction in ("increase", "decrease"):
        assert (
            contrast_ratio(
                tokens[f"delta_{direction}_text"], tokens[f"delta_{direction}_bg"]
            )
            >= 4.5
        )
    assert contrast_ratio(tokens["brand_primary"], tokens["pill_bg"]) >= 4.5
    assert StudioTheme.from_dict(theme.to_dict()) == theme
    assert f"--studio-pine: {tokens['brand_primary']};" in theme_css(theme)


def test_unknown_or_unsafe_draft_theme_uses_default():
    assert StudioTheme.from_dict(None) == DEFAULT_THEME
    assert StudioTheme.from_dict({"preset": "unsupported"}) == DEFAULT_THEME
    raw = DEFAULT_THEME.to_dict() | {"brand_primary": "not a colour"}
    assert StudioTheme.from_dict(raw) == DEFAULT_THEME
    with pytest.raises(ValueError, match="six-digit hex"):
        StudioTheme("Corporate", "red")
