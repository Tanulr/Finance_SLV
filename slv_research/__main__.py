"""Command-line entry point; downloads are separate from offline experiments."""
import argparse

from .data import download, load_config


def main():
    parser = argparse.ArgumentParser(description="SLV return-prediction research")
    parser.add_argument("command", choices=["download", "prepare", "run", "hardware"])
    parser.add_argument("--config", default="config/experiment.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.models:
        config["models"] = args.models
    if args.device:
        config["device"] = args.device
    if args.command == "download":
        download(config)
    elif args.command == "prepare":
        from .prepare import export_features
        export_features(config, args.output)
    elif args.command == "hardware":
        import json
        from .models import device_info
        print(json.dumps(device_info(config["device"]), indent=2))
    else:
        from .experiment import run
        run(config, args.output)


if __name__ == "__main__":
    main()
