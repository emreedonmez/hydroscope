import argparse
import math

from hydroscope.models import Preprocessing, train

parser = argparse.ArgumentParser(
    description="Fit all four component classifiers and sensor masks"
)
parser.add_argument("--imputation", choices=("median", "mean"), default="median")
parser.add_argument("--variance-threshold", type=float, default=1e-12)
parser.add_argument("--no-standardize", action="store_true")
args = parser.parse_args()
if not math.isfinite(args.variance_threshold) or args.variance_threshold < 0:
    parser.error("--variance-threshold must be finite and nonnegative")
train(Preprocessing(args.imputation, args.variance_threshold, not args.no_standardize))
