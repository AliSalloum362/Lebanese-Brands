\
import os
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "posts.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "data", "images")

os.makedirs(IMAGE_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

if "displayUrl" not in df.columns:
    raise ValueError("displayUrl column not found!")

count = 0

for url in df["displayUrl"].dropna():

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")

        if "image" not in content_type:
            continue

        count += 1

        image_path = os.path.join(
            IMAGE_DIR,
            f"extra_{count}.jpg"
        )

        with open(image_path, "wb") as file:
            file.write(response.content)

        print(f"Downloaded extra image {count}")

        if count == 30:
            break

    except Exception as error:
        print(f"Skipped image: {error}")

print(f"\nFinished! {count} extra images downloaded.")
print(f"Folder: {IMAGE_DIR}")