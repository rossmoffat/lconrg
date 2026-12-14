"""Optional development checks using dependencies from uv.lock."""

import tempfile
from pathlib import Path

import nox
from nox.sessions import Session

nox.options.default_venv_backend = "uv"
nox.options.sessions = ("lint", "mypy", "tests")
locations = (
    "src",
    "apps/studio",
    "tests",
    "noxfile.py",
    "docs/conf.py",
    "streamlit_app.py",
)
# Tests are left out: they pass deliberately invalid inputs to the legacy API.
typed_locations = (
    "src",
    "apps/studio/src",
    "noxfile.py",
    "docs/conf.py",
    "streamlit_app.py",
)


def install_locked(session: Session, *groups: str) -> None:
    """Install the selected groups and the local project into the session."""
    with tempfile.TemporaryDirectory() as directory:
        requirements = str(Path(directory) / "requirements.txt")
        session.run(
            "uv",
            "export",
            "--locked",
            "--no-default-groups",
            *(arg for group in groups or ("dev",) for arg in ("--group", group)),
            "--no-emit-workspace",
            "--no-hashes",
            "--output-file",
            requirements,
            external=True,
            silent=True,
        )
        session.install("-r", requirements)
    session.install("--no-deps", "-e", ".")
    if "app" in groups:
        session.install("--no-deps", "-e", "apps/studio")


@nox.session(python=["3.11", "3.12", "3.13"])
def tests(session: Session) -> None:
    """Run the test suite."""
    install_locked(session)
    session.run("pytest", *(session.posargs or ["--cov", "-m", "not e2e"]))


@nox.session(python="3.12")
def lint(session: Session) -> None:
    """Lint and check formatting using ruff."""
    install_locked(session, "lint")
    args = session.posargs or locations
    session.run("ruff", "check", *args)
    session.run("ruff", "format", "--check", *args)


@nox.session(python="3.12", name="format")
def format_(session: Session) -> None:
    """Format code using ruff."""
    install_locked(session, "lint")
    session.run("ruff", "format", *(session.posargs or locations))


@nox.session(python="3.12")
def safety(session: Session) -> None:
    """Audit the locked library and development tools for vulnerabilities."""
    install_locked(session, "quality")
    session.run("pip-audit", "--local", *session.posargs)


@nox.session(python="3.12")
def mypy(session: Session) -> None:
    """Type-check using mypy."""
    install_locked(session, "quality", "app")
    session.run("mypy", *(session.posargs or typed_locations))


@nox.session(python="3.12")
def xdoctest(session: Session) -> None:
    """Run examples with xdoctest."""
    install_locked(session, "quality")
    session.run("python", "-m", "xdoctest", "lconrg", *(session.posargs or ["all"]))


@nox.session(python="3.12")
def docs(session: Session) -> None:
    """Build the Sphinx documentation."""
    install_locked(session, "docs")
    session.run(
        "sphinx-build", "-W", "--keep-going", "docs", "docs/_build", *session.posargs
    )


@nox.session(python="3.12")
def coverage(session: Session) -> None:
    """Write coverage.xml from the test coverage data."""
    install_locked(session)
    session.run("coverage", "xml", "--fail-under=0", *session.posargs)
