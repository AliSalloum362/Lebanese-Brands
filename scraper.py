import os
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient

# Load API token
load_dotenv()
api_token = os.getenv("APIFY_TOKEN")

if not api_token:
    raise ValueError("APIFY_TOKEN not found in .env file")

# Connect to Apify
client = ApifyClient(api_token)

# Existing dataset ID
dataset_id = "3Vsf2hUNElahb50zJ"

print("Downloading existing Instagram data...")

# Download existing dataset (no new actor run)
dataset = client.dataset(dataset_id)
items = dataset.list_items().items

if not items:
    raise ValueError("No data found in this dataset.")

# Save CSV
base_dir = os.path.dirname(os.path.abspath(__file__))
data_folder = os.path.join(base_dir, "data")
os.makedirs(data_folder, exist_ok=True)

df = pd.DataFrame(items)
output_path = os.path.join(data_folder, "posts.csv")

df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"SUCCESS: {len(df)} posts saved!")
print(f"File: {output_path}")