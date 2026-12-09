"""Optional development checks using dependencies from uv.lock."""

import tempfile
from pathlib import Path

import nox
from nox.sessions import Session

nox.options.default_venv_backend = "uv"
nox.options.sessions = ("lint", "safety", "mypy", "pytype", "tests")
locations = ("src", "tests", "noxfile.py", "docs/conf.py", "streamlit_app.py")


def install_locked(session: Session, group: str = "dev") -> None:
    """Install the selected group and the local project into the session."""
    with tempfile.TemporaryDirectory() as directory:
        requirements = str(Path(directory) / "requirements.txt")
        session.run(
            "uv",
            "export",
            "--locked",
            "--no-default-groups",
            "--group",
            group,
            "--no-emit-project",
            "--no-hashes",
            "--output-file",
            requirements,
            external=True,
            silent=True,
        )
        session.install("-r", requirements)
    session.install("--no-deps", "-e", ".")


@nox.session(python=["3.9", "3.10"])
def tests(session: Session) -> None:
    """Run the test suite."""
    install_locked(session)
    session.run("pytest", *(session.posargs or ["--cov", "-m", "not e2e"]))


@nox.session(python="3.9")
def lint(session: Session) -> None:
    """Lint and check formatting using ruff."""
    install_locked(session, "lint")
    args = session.posargs or locations
    session.run("ruff", "check", *args)
    session.run("ruff", "format", "--check", *args)


@nox.session(python="3.9", name="format")
def format_(session: Session) -> None:
    """Format code using ruff."""
    install_locked(session, "lint")
    session.run("ruff", "format", *(session.posargs or locations))


@nox.session(python="3.9")
def safety(session: Session) -> None:
    """Audit the locked library and development tools for vulnerabilities."""
    install_locked(session, "quality")
    session.run("pip-audit", "--local", *session.posargs)


@nox.session(python="3.9")
def mypy(session: Session) -> None:
    """Type-check using mypy."""
    install_locked(session, "quality")
    session.run("mypy", *(session.posargs or locations))


@nox.session(python="3.9")
def pytype(session: Session) -> None:
    """Run the pytype static type checker."""
    install_locked(session, "quality")
    session.run("pytype", *(session.posargs or ["--disable=import-error", *locations]))


@nox.session(python="3.9")
def xdoctest(session: Session) -> None:
    """Run examples with xdoctest."""
    install_locked(session, "quality")
    session.run("python", "-m", "xdoctest", "lconrg", *(session.posargs or ["all"]))


@nox.session(python="3.9")
def docs(session: Session) -> None:
    """Build the Sphinx documentation."""
    install_locked(session, "docs")
    session.run("sphinx-build", "docs", "docs/_build", *session.posargs)


@nox.session(python="3.9")
def coverage(session: Session) -> None:
    """Write coverage.xml from the test coverage data."""
    install_locked(session)
    session.run("coverage", "xml", "--fail-under=0", *session.posargs)
