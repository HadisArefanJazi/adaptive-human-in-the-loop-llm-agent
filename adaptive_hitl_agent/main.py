import argparse
from .evaluate import experiment_config, format_metrics, run_experiment

def build_parser():
    parser = argparse.ArgumentParser(prog="adaptive-hitl")
    parser.add_argument("command", choices=["experiment"])
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="artifacts/latest")
    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    config = experiment_config(training_episodes=args.episodes, seed=args.seed)
    metrics = run_experiment(config, args.output_dir)
    print(format_metrics(metrics))
    print(f"metrics written to {args.output_dir}")
