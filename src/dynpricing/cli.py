"""Command line entry point.

Argparse rather than a CLI framework: four subcommands do not justify a dependency.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dynpricing import config
from dynpricing.config import EnvConfig, ExperimentConfig


def main(argv: list[str] | None = None) -> int:
    """Dispatch a subcommand. Returns a process exit code."""
    parser = argparse.ArgumentParser(prog="dynpricing", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("experiment", help="train and evaluate every agent in a comparison")
    run.add_argument("--config", default="default", help="name under configs/experiment")
    run.add_argument("--no-plots", action="store_true", help="skip figure generation")

    plots = sub.add_parser("plots", help="redraw figures from a saved results.json")
    plots.add_argument("results_dir", type=Path)

    export = sub.add_parser("export", help="write a policy table for the serving layer")
    export.add_argument("--env", default="seasonal", help="name under configs/env")
    export.add_argument("--agent", default="dp", help="name under configs/agent")
    export.add_argument("--out", type=Path, default=Path("results/policy.json"))

    calibrate = sub.add_parser("calibrate", help="fit demand parameters to a price/sales CSV")
    calibrate.add_argument("csv", type=Path)
    calibrate.add_argument("--price-col", default="price")
    calibrate.add_argument("--quantity-col", default="quantity")

    serve = sub.add_parser("serve", help="run the pricing API over an exported policy table")
    serve.add_argument("--policy", type=Path, default=Path("results/policy.json"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "experiment":
        return _experiment(args)
    if args.command == "plots":
        return _plots(args)
    if args.command == "export":
        return _export(args)
    if args.command == "calibrate":
        return _calibrate(args)
    return _serve(args)


def _experiment(args) -> int:
    from dynpricing.evaluation import plots as plotting
    from dynpricing.training import experiment

    exp = config.load_named(ExperimentConfig, "experiment", args.config)
    experiment.run(exp)
    out_dir = Path(exp.output_dir) / exp.name
    if not args.no_plots:
        for path in plotting.generate_all(out_dir):
            print(f"wrote {path}")
    _print_report(out_dir)
    return 0


def _plots(args) -> int:
    from dynpricing.evaluation import plots as plotting

    for path in plotting.generate_all(args.results_dir):
        print(f"wrote {path}")
    _print_report(args.results_dir)
    return 0


def _export(args) -> int:
    from dynpricing.agents import registry
    from dynpricing.agents.base import build_table

    env_cfg = config.load_named(EnvConfig, "env", args.env)
    params = config.load_raw("agent", args.agent)
    kind = params.pop("kind", args.agent)
    if kind in registry.LEARNERS:
        raise SystemExit(
            f"{args.agent!r} must be trained before export; run the experiment and export "
            "an oracle, or extend this command to load a trained checkpoint"
        )
    policy = registry.build(kind, env_cfg, seed=0, params=params)
    table = build_table(policy, env_cfg, metadata={"agent": args.agent, "env": args.env})
    print(f"wrote {table.save(args.out)}")
    return 0


def _calibrate(args) -> int:
    from dynpricing.env import calibration

    fitted = calibration.fit_csv(
        args.csv, price_col=args.price_col, quantity_col=args.quantity_col
    )
    print(f"observations   {fitted.n_observations}")
    print(f"elasticity     {fitted.elasticity:.3f}")
    print(f"base_demand    {fitted.base_demand:.2f} at ref_price {fitted.ref_price:.2f}")
    print(f"noise_scale    {fitted.noise_scale:.3f}")
    print(f"r_squared      {fitted.r_squared:.3f}")
    if fitted.elasticity <= 1:
        print("\nwarning: an elasticity at or below 1 leaves the optimal price unbounded; "
              "the simulator will reject it")
    return 0


def _serve(args) -> int:
    import uvicorn

    from dynpricing.serving.app import create_app

    uvicorn.run(create_app(args.policy), host=args.host, port=args.port, log_level="info")
    return 0


def _print_report(results_dir: Path) -> None:
    """Print the comparison table and pairwise tests for a finished experiment."""
    from dynpricing.evaluation import plots as plotting
    from dynpricing.evaluation.stats import compare, summarise

    doc = plotting.load(results_dir)
    optimal = doc["optimal_value"]
    print(f"\noptimal expected margin: {optimal:.1f}\n")
    print(f"{'method':22} {'exact margin':>22} {'% of optimal':>13} {'regret':>9}")
    for name, rec in sorted(
        doc["agents"].items(), key=lambda kv: -kv[1]["curve"][-1]["value_mean"]
    ):
        point = rec["curve"][-1]
        summary = summarise(point["values"])
        share = 100 * point["value_mean"] / optimal
        print(f"{name:22} {str(summary):>22} {share:12.1f}% {optimal - summary.mean:9.1f}")

    learners = [n for n, r in doc["agents"].items() if r["kind"] == "learner"]
    if len(learners) >= 2:
        print(f"\n{'comparison':34} {'difference':>11} {'p':>9} {'Cohen d':>9}")
        for i, left in enumerate(learners):
            for right in learners[i + 1 :]:
                result = compare(
                    left,
                    right,
                    doc["agents"][left]["final_values"],
                    doc["agents"][right]["final_values"],
                )
                flag = "*" if result.significant else ""
                print(
                    f"{left + ' vs ' + right:34} {result.difference:11.1f} "
                    f"{result.p_value:9.4f} {result.cohens_d:8.2f}{flag}"
                )


if __name__ == "__main__":
    raise SystemExit(main())
