"""Render benchmark results as a Markdown report."""
from airlift.benchmark.core import EPISODE_STATUSES


def _fmt(value, digits=2):
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _mean_sd(stats, digits=2, scale=1.0):
    if stats["n"] == 0:
        return "–"
    mean = stats["mean"] * scale
    if stats["sd"] is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {stats['sd'] * scale:.{digits}f}"


def _status_counts(statuses):
    parts = [f"{n} {s.replace('_', '-')}" for s, n in statuses.items() if n and s in EPISODE_STATUSES]
    return ", ".join(parts) or "–"


def render_markdown(results):
    config = results["config"]
    versions = results["versions"]
    lines = [
        f"# Airlift benchmark: {config['name']}",
        "",
        f"* Status: **{results['status']}**  ({_summary(results['summary'])})",
        f"* Configuration: `{results['config_source']}`, seed set `{config['seed_set']}`, "
        f"sha256 `{results['config_sha256'][:16]}…`",
        f"* Seed pairs (env/policy): " + ", ".join(f"{p['env']}/{p['policy']}" for p in config["seeds"]),
        f"* Step budget: {config['max_steps'] if config['max_steps'] is not None else 'none (run to the end)'}",
        f"* airlift {versions['airlift']}, Python {versions['python']} ({versions['platform']}), "
        f"numpy {versions['numpy']}, networkx {versions['networkx']}, gym {versions['gym']}, "
        f"pettingzoo {versions['pettingzoo']}",
    ]
    if any(results["selection"].values()):
        lines.append(f"* Selection: {results['selection']}")
    lines += [
        "",
        "Values are mean ± sample standard deviation (n−1) across seed pairs, with n the",
        "number of episodes that produced metrics. No confidence intervals are claimed:",
        "with few seeds, treat differences smaller than the spread as unresolved.",
        "Scenarios are reported separately and never averaged together. Lower score, cost,",
        "lateness and missed counts are better. Policy time is wall-clock milliseconds per",
        "step, measured on this machine, and is not reproducible.",
        "",
    ]
    if results["status"] != "succeeded":
        lines += [f"> **Warning:** this run {results['status']}. Statistics cover only the episodes "
                  "that produced metrics; see the failure list below.", ""]

    descriptions = {s["name"]: s["description"] for s in config["scenarios"]}
    for scenario in [s["name"] for s in config["scenarios"]]:
        rows = [a for a in results["aggregates"] if a["scenario"] == scenario]
        if not rows:
            continue
        lines += [f"## {scenario}", "", descriptions[scenario], "",
                  "| Policy | Episodes | On time (%) | Late | Missed | Pending | Flight cost | Lateness | Score "
                  "| Policy ms/step |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            m = row["metrics"]
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["policy"], _status_counts(row["statuses"]), _mean_sd(m["on_time_fraction"], 1, 100),
                _mean_sd(m["delivered_late"], 1), _mean_sd(m["missed"], 1), _mean_sd(m["pending"], 1),
                _mean_sd(m["total_cost"], 1), _mean_sd(m["total_lateness"], 1), _mean_sd(m["score"], 3),
                _mean_sd(row["timing"]["policy_ms_per_step"], 3)))
        comparisons = [c for c in results["comparisons"] if c["scenario"] == scenario]
        if comparisons:
            lines += ["", "Paired by seed (A better / B better / ties; mean difference A − B ± sd):", "",
                      "| A vs B | Pairs | Score (lower better) | Missed (lower better) | On time (higher better) |",
                      "|---|---|---|---|---|"]
            for c in comparisons:
                cells = []
                for key in ("score", "missed", "delivered_on_time"):
                    entry = c["metrics"][key]
                    cells.append("{}/{}/{}; {}".format(entry["a_better"], entry["b_better"], entry["ties"],
                                                       _mean_sd(entry["difference_a_minus_b"],
                                                                3 if key == "score" else 2)))
                pairs = str(c["paired_seeds"]) + (f" ({c['unpaired_seeds']} unpaired)" if c["unpaired_seeds"] else "")
                lines.append(f"| {c['a']} vs {c['b']} | {pairs} | " + " | ".join(cells) + " |")
        lines.append("")

    problems = [e for e in results["episodes"] if e["status"] not in ("completed",)]
    if problems:
        lines += ["## Episodes that did not complete", "",
                  "| Scenario | Policy | Env seed | Status | Steps | Detail |", "|---|---|---|---|---|---|"]
        for e in problems:
            if e["error"]:
                detail = f"{e['error']['type']}: {e['error']['message']}".replace("|", "\\|")[:200]
            elif e["cargo"]:
                detail = f"{e['cargo']['pending']} cargo pending"
            else:
                detail = ""
            lines.append(f"| {e['scenario']} | {e['policy']} | {e['env_seed']} | {e['status']} | {e['steps']} "
                         f"| {detail} |")
        lines += ["", "Rerun one episode with the command in its `reproduce` field in the JSON results.", ""]
    return "\n".join(lines) + "\n"


def _summary(summary):
    parts = [f"{summary['episodes_planned']} planned"]
    parts += [f"{summary[s]} {s.replace('_', '-')}" for s in EPISODE_STATUSES if summary.get(s)]
    return ", ".join(parts)
