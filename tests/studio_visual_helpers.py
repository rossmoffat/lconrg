"""Read the actual quote and comparison markup from Streamlit AppTest."""

import re
from html import unescape


def studio_html(app):
    return "\n".join(node.value for node in app.get("html"))


def studio_quotes(app):
    return [
        (unescape(label), unescape(value))
        for label, value in re.findall(
            r'class="studio-quote-label">([^<]+)</h2>'
            r'<div class="studio-quote-number" data-value="([^"]+)"',
            studio_html(app),
        )
    ]


def quote_values(app):
    return [value for _, value in studio_quotes(app)]
