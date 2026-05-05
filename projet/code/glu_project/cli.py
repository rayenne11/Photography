import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guided Linear Upsampling project implementation.")
    parser.add_argument("--input_dir", type=str, required=True, help="Folder containing at least 3 high-resolution images.")
    parser.add_argument("--output_dir", type=str, default="results_glu_project", help="Folder to save results.")

    parser.add_argument("--scale", type=int, default=8, help="Downsampling factor (e.g. 4, 8, 16).")
    parser.add_argument("--window_size", type=int, default=3, help="GLU neighborhood size (paper default: 3).")
    parser.add_argument("--optimize_downsampling", action="store_true", help="Enable joint downsampling optimization.")
    parser.add_argument("--error_threshold", type=float, default=30.0 / 255.0, help="Threshold for downsampling optimization.")
    parser.add_argument("--max_downsample_iterations", type=int, default=3, help="Maximum number of downsampling optimization iterations.")

    parser.add_argument("--operator", type=str, default="unsharp", choices=["unsharp", "l0"], help="Low-resolution operator.")
    parser.add_argument("--unsharp_sigma", type=float, default=1.2, help="Sigma for unsharp mask.")
    parser.add_argument("--unsharp_amount", type=float, default=1.5, help="Amount for unsharp mask.")
    parser.add_argument("--l0_lambda", type=float, default=0.02, help="Lambda for L0 smoothing.")
    parser.add_argument("--l0_kappa", type=float, default=2.0, help="Kappa for L0 smoothing.")
    parser.add_argument("--l0_beta_max", type=float, default=1e5, help="Maximum beta for L0 smoothing.")

    parser.add_argument("--quiet", action="store_true", help="Reduce console output.")
    return parser.parse_args()
