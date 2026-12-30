import os
import re
import json
import logging
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline

# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "data", "comments.csv")
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

SENTIMENT_MODEL = (
    "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
)

NER_MODEL = (
    "CAMeL-Lab/bert-base-arabic-camelbert-msa-ner"
)

MODEL_REVISION = "refs/pr/1"
BATCH_SIZE = 16

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# =====================================
# TEXT CLEANING
# =====================================

def clean_text(text: str) -> str:
    """Clean and normalize Arabic comments."""

    text = str(text)

    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)

    text = re.sub(r"[\u064B-\u065F\u0670ـ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =====================================
# LOAD DATA
# =====================================

def load_data() -> pd.DataFrame:
    """Load and clean the comments dataset."""

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Comments file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    for column in ["comment_id", "text"]:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    df["text"] = (
        df["text"].fillna("").apply(clean_text)
    )

    df = df[
        df["text"].str.contains(
            r"[A-Za-z0-9\u0600-\u06FF]",
            regex=True
        )
    ]

    df = df.drop_duplicates(subset=["comment_id"])
    df = df.drop_duplicates(subset=["text"])

    df.to_csv(
        os.path.join(DATA_DIR, "comments_cleaned.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    logging.info("Cleaned dataset: %d comments", len(df))

    return df.reset_index(drop=True)


# =====================================
# LOAD MODELS
# =====================================

def load_models():
    """Load Arabic sentiment and NER models."""

    logging.info("Loading sentiment model...")

    sentiment_model = pipeline(
        "text-classification",
        model=SENTIMENT_MODEL,
        revision=MODEL_REVISION
    )

    logging.info("Loading Arabic NER model...")

    ner_model = pipeline(
        "token-classification",
        model=NER_MODEL,
        revision=MODEL_REVISION,
        aggregation_strategy="simple"
    )

    logging.info("Both models loaded successfully.")

    return sentiment_model, ner_model


# =====================================
# ENTITY EXTRACTION
# =====================================

def normalize_entity_type(label: str):
    """Map entity labels to PER, LOC, or ORG."""

    label = label.upper()
    label = label.replace("B-", "").replace("I-", "")

    if label in ["PER", "PERS", "PERSON"]:
        return "PER"

    if label in ["LOC", "LOCATION"]:
        return "LOC"

    if label in ["ORG", "ORGANIZATION"]:
        return "ORG"

    return None


def clean_entity_word(word: str) -> str:
    """Remove WordPiece markers from entity text."""

    word = word.replace("##", "")
    word = word.replace("▁", " ")
    return word.strip()


def extract_entities(ner_results):
    """Extract and clean named entities."""

    merged_entities = []

    for item in ner_results:

        label = item.get(
            "entity_group",
            item.get("entity", "")
        )

        entity_type = normalize_entity_type(label)

        if not entity_type:
            continue

        word = item["word"].strip()

        # Merge WordPiece fragments
        if word.startswith("##") and merged_entities:
            previous = merged_entities[-1]

            if previous["type"] == entity_type:
                previous["text"] += word[2:]
                previous["score"] = min(
                    previous["score"],
                    float(item["score"])
                )
                continue

        merged_entities.append({
            "text": clean_entity_word(word),
            "type": entity_type,
            "score": float(item["score"])
        })

    entities = []

    for item in merged_entities:

        entity_text = item["text"].strip()

        # Remove very short predictions
        if len(entity_text) < 2:
            continue

        # Remove fragments and punctuation-only results
        if "##" in entity_text:
            continue

        if not re.search(
            r"[A-Za-z\u0600-\u06FF]",
            entity_text
        ):
            continue

        entities.append({
            "text": entity_text,
            "type": item["type"],
            "score": round(item["score"], 4)
        })

    return entities


# =====================================
# ANALYZE COMMENTS
# =====================================

def analyze_comments(
    df,
    sentiment_model,
    ner_model
):
    """Run sentiment analysis and NER in batches."""

    results = []
    texts = df["text"].tolist()

    for start in range(0, len(texts), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(texts))

        batch_texts = texts[start:end]
        batch_df = df.iloc[start:end]

        logging.info(
            "Processing comments %d to %d",
            start + 1,
            end
        )

        sentiments = sentiment_model(
            batch_texts,
            batch_size=BATCH_SIZE,
            truncation=True
        )

        # Do not pass truncation to the NER pipeline
        ner_outputs = ner_model(
            batch_texts,
            batch_size=BATCH_SIZE
        )

        for i, comment_text in enumerate(batch_texts):

            sentiment = sentiments[i]

            entities = extract_entities(
                ner_outputs[i]
            )

            results.append({
                "comment_id": batch_df.iloc[i]["comment_id"],
                "text": comment_text,
                "sentiment": sentiment["label"].lower(),
                "sentiment_score": round(
                    float(sentiment["score"]),
                    4
                ),
                "entities": json.dumps(
                    entities,
                    ensure_ascii=False
                )
            })

    return pd.DataFrame(results)


# =====================================
# VISUALIZATIONS
# =====================================

def create_plots(results):
    """Create sentiment and entity distribution charts."""

    # Sentiment distribution
    sentiment_counts = results["sentiment"].value_counts()

    plt.figure(figsize=(8, 5))
    sentiment_counts.plot(kind="bar")

    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Comments")

    plt.tight_layout()
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "sentiment_distribution.png"
        )
    )
    plt.close()

    # Entity distribution
    entity_data = {
        "PER": [],
        "LOC": [],
        "ORG": []
    }

    for entities_json in results["entities"]:

        for entity in json.loads(entities_json):

            entity_data[entity["type"]].append(
                entity["text"]
            )

    for entity_type, names in entity_data.items():

        if not names:
            logging.warning(
                "No %s entities found.",
                entity_type
            )
            continue

        top_entities = (
            pd.Series(names)
            .value_counts()
            .head(10)
        )

        plt.figure(figsize=(9, 5))

        top_entities.sort_values().plot(
            kind="barh"
        )

        plt.title(f"Top 10 {entity_type} Entities")
        plt.xlabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"top_10_{entity_type.lower()}.png"
            )
        )

        plt.close()


# =====================================
# MAIN
# =====================================

def main():

    logging.info("Starting text analysis...")

    df = load_data()

    sentiment_model, ner_model = load_models()

    results = analyze_comments(
        df,
        sentiment_model,
        ner_model
    )

    output_file = os.path.join(
        OUTPUT_DIR,
        "text_results.csv"
    )

    results.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    create_plots(results)

    logging.info("SUCCESS: Text analysis completed.")
    logging.info(
        "Results saved in: %s",
        output_file
    )


if __name__ == "__main__":
    main()