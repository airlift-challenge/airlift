"""``airlift-benchmark``: compare policies on a scenario suite."""
import json
import os
import pathlib
import sys
import tempfile

import click

from airlift.benchmark.config import ConfigError, bundled_config_names, load_config
from airlift.benchmark.core import ERROR, plan_episodes, run_benchmark
from airlift.benchmark.report import render_markdown

# Exit codes beyond click's own (0 success, 1 error, 2 usage error).
EXIT_EPISODE_ERRORS = 4
EXIT_INTERRUPTED = 130


def _write_atomically(path, text, overwrite=False):
    """Write text to path via a temporary file in the same directory, then rename."""
    path = pathlib.Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        if overwrite:
            os.replace(tmp, path)
        else:
            # Publish without replacing a file another run created after our
            # preflight check. The temporary file is on the same filesystem.
            os.link(tmp, path)
            os.unlink(tmp)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _check_destination(path, overwrite, label):
    path = pathlib.Path(path)
    if path.exists() and path.is_dir():
        raise click.UsageError(f"{label} {path} is a directory")
    if path.exists() and not overwrite:
        raise click.UsageError(f"{label} {path} already exists; choose another path or pass --overwrite")
    if not path.parent.exists():
        raise click.UsageError(f"{label} directory {path.parent} does not exist")


def _progress(quiet):
    def show(index, total, record):
        if quiet and record["status"] != ERROR:
            return
        cargo = record["cargo"]
        if record["status"] == ERROR:
            detail = "ERROR {}: {}".format(record["error"]["type"], record["error"]["message"])
        elif cargo is None:
            detail = record["status"]
        else:
            detail = "{} steps={} on-time={}/{} late={} missed={} pending={} score={:.3f}".format(
                record["status"], record["steps"], cargo["delivered_on_time"], cargo["total"],
                cargo["delivered_late"], cargo["missed"], cargo["pending"], record["metrics"]["score"])
        click.echo("[{}/{}] {} env-seed={} {}: {}".format(
            index, total, record["scenario"], record["env_seed"], record["policy"], detail), err=True)
    return show


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--config", "config_name", default="smoke", show_default=True,
              help="Bundled configuration name (see --list) or path to a .json configuration.")
@click.option("--output", type=click.Path(dir_okay=False), default=None,
              help="Results JSON path. Default: airlift-benchmark-<config name>.json in the current directory.")
@click.option("--report", type=click.Path(dir_okay=False), default=None,
              help="Markdown report path. Default: the results path with a .md suffix.")
@click.option("--overwrite", is_flag=True, default=False, help="Replace existing output files.")
@click.option("--scenario", "scenarios", multiple=True, help="Run only this scenario (repeatable).")
@click.option("--policy", "policies", multiple=True, help="Run only this policy (repeatable).")
@click.option("--env-seed", "env_seeds", type=int, multiple=True,
              help="Run only the configured seed pair with this environment seed (repeatable).")
@click.option("--allow-heldout", is_flag=True, default=False,
              help="Required to run a configuration whose seed_set is 'heldout'.")
@click.option("--list", "list_configs", is_flag=True, default=False,
              help="List the bundled configurations and exit.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Validate the configuration, print the episode plan and exit.")
@click.option("--quiet", is_flag=True, default=False, help="Only report failed episodes while running.")
def benchmark(config_name, output, report, overwrite, scenarios, policies, env_seeds, allow_heldout,
              list_configs, dry_run, quiet):
    """Run RandomAgent, ShortestPath and DeadlineAware on a scenario suite.

    Every episode uses a new environment and a new policy, seeded from the
    configuration's (env, policy) seed pairs, so all policies face identical
    scenarios. Progress goes to stderr; results go to a JSON file and a Markdown
    report.

    Exit status: 0 when every episode ran, 4 when any episode raised an error (the
    results are still written, with status "failed"), 130 when interrupted, 1 for
    configuration or output errors, 2 for usage errors.
    """
    if list_configs:
        for name in bundled_config_names():
            config, _, _ = load_config(name)
            click.echo(f"{name:12} seed set {config['seed_set']:11} {len(config['scenarios'])} scenarios x "
                       f"{len(config['seeds'])} seeds x {len(config['policies'])} policies  "
                       f"{config['description']}")
        return

    try:
        config, _, source = load_config(config_name)
    except ConfigError as exc:
        raise click.ClickException(f"invalid configuration: {exc}")

    if config["seed_set"] == "heldout" and not allow_heldout:
        raise click.ClickException(
            f"configuration {config['name']!r} uses the held-out seed set. Held-out seeds are for final "
            "evaluation only; pass --allow-heldout to run them deliberately.")

    try:
        plan = plan_episodes(config, set(scenarios), set(policies), set(env_seeds))
    except ValueError as exc:
        raise click.UsageError(str(exc))
    if not plan:
        raise click.UsageError("the selection matches no episodes")

    if dry_run:
        click.echo(f"{source}: valid ({len(plan)} episodes)")
        for item in plan:
            click.echo(f"  {item['scenario']['name']} env-seed={item['env_seed']} "
                       f"policy-seed={item['policy_seed']} {item['policy']}")
        return

    output = output or f"airlift-benchmark-{config['name']}.json"
    report = report or str(pathlib.Path(output).with_suffix(".md"))
    if pathlib.Path(output).resolve() == pathlib.Path(report).resolve():
        raise click.UsageError("--output and --report must be different files")
    _check_destination(output, overwrite, "Output file")
    _check_destination(report, overwrite, "Report file")

    click.echo(f"Running {len(plan)} episodes from {source} (seed set {config['seed_set']})", err=True)
    results = run_benchmark(config, source, set(scenarios), set(policies), set(env_seeds),
                            progress=_progress(quiet), command=" ".join(["airlift-benchmark", *sys.argv[1:]]))

    try:
        _write_atomically(output, json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", overwrite)
        _write_atomically(report, render_markdown(results), overwrite)
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"could not write results: {exc}")

    summary = results["summary"]
    click.echo("{}: {} episodes, {} completed, {} truncated, {} step-limited, {} errors{}. "
               "Results: {}  Report: {}".format(
                   results["status"].upper(), summary["episodes_planned"], summary["completed"],
                   summary["truncated"], summary["step_limit"], summary["error"],
                   f", {summary['not_run']} not run" if summary["not_run"] else "", output, report), err=True)

    if results["status"] == "interrupted":
        sys.exit(EXIT_INTERRUPTED)
    if results["status"] == "failed":
        sys.exit(EXIT_EPISODE_ERRORS)


if __name__ == "__main__":
    benchmark()
