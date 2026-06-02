from __future__ import annotations

import argparse
from pathlib import Path

from .io import load_any, supported_suffixes
from .ml3d_adapter import infer as run_infer
from .ml3d_adapter import train as run_train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="u3dml", description="Universal Open3D/Open3D-ML command line")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect a 3D input file or directory")
    inspect_parser.add_argument("input")

    scan_parser = subparsers.add_parser("scan", help="Scan supported files without loading point data")
    scan_parser.add_argument("input")
    scan_parser.add_argument("--glob", default="**/*", help="File pattern, for example '*_gt.ply'")

    convert_parser = subparsers.add_parser("convert", help="Convert input to a normalized .npz point cloud")
    convert_parser.add_argument("input")
    convert_parser.add_argument("output")

    batch_convert_parser = subparsers.add_parser("batch-convert", help="Convert many files to normalized .npz files")
    batch_convert_parser.add_argument("input_dir")
    batch_convert_parser.add_argument("output_dir")
    batch_convert_parser.add_argument("--glob", default="*.ply", help="File pattern, for example '*_gt.ply'")

    infer_parser = subparsers.add_parser("infer", help="Run Open3D-ML inference")
    infer_parser.add_argument("--config", required=True)
    infer_parser.add_argument("--input", required=True)
    infer_parser.add_argument("--output", help="Optional .npz/.npy prediction output path")

    train_parser = subparsers.add_parser("train", help="Run Open3D-ML training")
    train_parser.add_argument("--config", required=True)

    view_parser = subparsers.add_parser("view", help="View .ply point clouds with Open3D")
    view_parser.add_argument("paths", nargs="+", help=".ply file(s) or a directory containing *_gt.ply / *_pred.ply")
    view_parser.add_argument("--name", help="Stem name in directory mode, for example 0_0")
    view_parser.add_argument("--error-map", action="store_true", help="Show GT, Pred, and error map for paired files")
    view_parser.add_argument("--percentile", type=float, default=95.0, help="Error map saturation percentile")

    app_parser = subparsers.add_parser("app", help="Open the interactive dataset viewer app")
    app_parser.add_argument("directory", nargs="?", help="Optional folder of .ply files (paired *_gt/*_pred or any .ply)")

    suffix_parser = subparsers.add_parser("formats", help="List supported built-in input formats")

    args = parser.parse_args(argv)
    if args.command == "inspect":
        sample = load_any(args.input)
        print(f"name: {sample.name}")
        print(f"source: {sample.source}")
        print(f"points: {sample.points.shape}")
        print(f"features: {None if sample.features is None else sample.features.shape}")
        print(f"labels: {None if sample.labels is None else sample.labels.shape}")
        return 0
    if args.command == "scan":
        files = _matching_files(Path(args.input), args.glob)
        suffix_counts: dict[str, int] = {}
        gt_count = 0
        pred_count = 0
        for file in files:
            suffix_counts[file.suffix.lower()] = suffix_counts.get(file.suffix.lower(), 0) + 1
            gt_count += int(file.stem.endswith("_gt"))
            pred_count += int(file.stem.endswith("_pred"))
        print(f"files: {len(files)}")
        print(f"gt_files: {gt_count}")
        print(f"pred_files: {pred_count}")
        for suffix, count in sorted(suffix_counts.items()):
            print(f"{suffix}: {count}")
        return 0
    if args.command == "convert":
        sample = load_any(args.input)
        sample.save_npz(Path(args.output))
        print(f"saved: {args.output}")
        return 0
    if args.command == "batch-convert":
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        files = _matching_files(input_dir, args.glob)
        for index, file in enumerate(files, start=1):
            relative = file.relative_to(input_dir)
            output = output_dir / relative.with_suffix(".npz")
            sample = load_any(file)
            sample.save_npz(output)
            print(f"[{index}/{len(files)}] saved: {output}")
        return 0
    if args.command == "infer":
        result = run_infer(args.config, args.input, args.output)
        print(result)
        return 0
    if args.command == "train":
        run_train(args.config)
        return 0
    if args.command == "view":
        from .visualization import view_directory, view_pair, view_single, view_triple

        paths = [Path(path) for path in args.paths]
        if len(paths) == 1 and paths[0].is_dir():
            view_directory(paths[0], name=args.name, error_map=args.error_map, percentile=args.percentile)
        elif len(paths) == 1:
            view_single(paths[0])
        elif len(paths) == 2 and args.error_map:
            view_triple(paths[0], paths[1], percentile=args.percentile)
        elif len(paths) == 2:
            view_pair(paths[0], paths[1])
        else:
            for path in paths:
                view_single(path)
        return 0
    if args.command == "app":
        from .app import run_app

        run_app(args.directory)
        return 0
    if args.command == "formats":
        print("\n".join(supported_suffixes()))
        return 0
    return 1


def _matching_files(path: Path, pattern: str) -> list[Path]:
    if path.is_file():
        return [path]
    suffixes = set(supported_suffixes())
    return sorted(file for file in path.glob(pattern) if file.is_file() and file.suffix.lower() in suffixes)


if __name__ == "__main__":
    raise SystemExit(main())
