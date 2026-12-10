"""Policy benchmarks: versioned JSON configurations, a scenario suite and result summaries.

Command line: ``airlift-benchmark`` (see ``airlift.benchmark.cli``).
Python: ``load_config`` + ``run_benchmark``; ``render_markdown`` for a report.
"""
from airlift.benchmark.config import ConfigError, bundled_config_names, load_config, parse_config, validate_config
from airlift.benchmark.core import deterministic_view, run_benchmark
from airlift.benchmark.report import render_markdown

__all__ = ["ConfigError", "bundled_config_names", "load_config", "parse_config", "validate_config",
           "deterministic_view", "run_benchmark", "render_markdown"]
