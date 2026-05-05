import os
import argparse
import pandas as pd
from skimage.io import imread

from Tools.compare_features import compare_feature_methods


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img1", required=True)
    parser.add_argument("--img2", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    img1 = imread(args.img1)
    img2 = imread(args.img2)

    results = compare_feature_methods(img1, img2)
    df = pd.DataFrame(results)

    csv_path = os.path.join(args.output, "feature_comparison.csv")
    txt_path = os.path.join(args.output, "feature_comparison.txt")

    df.to_csv(csv_path, index=False)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(df.to_string(index=False))

    print(df)
    print(f"\nRésultats sauvegardés :")
    print(csv_path)
    print(txt_path)


if __name__ == "__main__":
    main()