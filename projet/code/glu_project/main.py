from pathlib import Path
from typing import Dict, List

from .cli import parse_args
from .config import GLUConfig, OperatorConfig
from .io_utils import list_images
from .reporting import process_image, save_metrics_csv, summarize_metrics


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        raise NotADirectoryError(f"Invalid input directory: {input_dir}")

    image_paths = list_images(input_dir)
    
    glu_cfg = GLUConfig(
        scale=args.scale,
        window_size=args.window_size,
        optimize_downsampling=args.optimize_downsampling,
        error_threshold=args.error_threshold,
        max_downsample_iterations=args.max_downsample_iterations,
        verbose=not args.quiet,
    )

    op_cfg = OperatorConfig(
        mode=args.operator,
        unsharp_sigma=args.unsharp_sigma,
        unsharp_amount=args.unsharp_amount,
        l0_lambda=args.l0_lambda,
        l0_kappa=args.l0_kappa,
        l0_beta_max=args.l0_beta_max,
    )

    print("=" * 72)
    print("Guided Linear Upsampling Project")
    print("=" * 72)
    print(f"Input directory           : {input_dir}")
    print(f"Output directory          : {output_dir}")
    print(f"Operator                  : {op_cfg.mode}")
    print(f"Scale                     : x{glu_cfg.scale}")
    print(f"Window size               : {glu_cfg.window_size}x{glu_cfg.window_size}")
    print(f"Downsample optimization   : {glu_cfg.optimize_downsampling}")
    print("=" * 72)

    all_rows: List[Dict[str, object]] = []
    for image_path in image_paths:
        rows = process_image(image_path, output_dir, glu_cfg, op_cfg)
        all_rows.extend(rows)

    save_metrics_csv(all_rows, output_dir / "metrics.csv")
    summary = summarize_metrics(all_rows)

    print("\nAverage metrics across all images")
    print("-" * 72)
    for method, metric in summary.items():
        print(f"{method:8s} | mean PSNR = {metric.psnr:.3f} | mean SSIM = {metric.ssim:.4f}")

    print(f"\nSaved metrics to: {output_dir / 'metrics.csv'}")
    print("Done.")


if __name__ == "__main__":
    main()
