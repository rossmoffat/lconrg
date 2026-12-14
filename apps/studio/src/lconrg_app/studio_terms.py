"""Consistent revision and comparison terms for Studio surfaces."""


def revision_label(number: int) -> str:
    """Format a workspace revision for display without changing its identity."""
    return f"R{number:02d}"
