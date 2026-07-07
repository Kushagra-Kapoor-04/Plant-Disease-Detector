import argparse

import requests


def main():
    parser = argparse.ArgumentParser(description="Test the plant disease detector API.")
    parser.add_argument("image_path", help="Path to a leaf image")
    parser.add_argument("--url", default="http://localhost:8000/predict", help="Prediction endpoint URL")
    args = parser.parse_args()

    with open(args.image_path, "rb") as file_handle:
        response = requests.post(args.url, files={"file": file_handle}, timeout=60)

    response.raise_for_status()
    print(response.json())


if __name__ == "__main__":
    main()
