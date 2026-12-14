"""Compatibility entry point for the Studio and Classic Streamlit app."""

from runpy import run_module

run_module("lconrg_app.classic", run_name="__main__")
