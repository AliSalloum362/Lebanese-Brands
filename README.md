# Lebanese Brands – Specialised Models Pipeline

## Project Overview
This project analyses public Instagram content from five Lebanese Food & Beverage brands using specialised AI models for text, image, and speech analysis.

## Brands
- Patchi
- Roadster Diner
- Malak Al Tawouk
- Zaatar w Zeit
- Al Rifai

## Project Structure
```text
Lebanese Brands/
├── data/
│   ├── comments.csv
│   ├── comments_cleaned.csv
│   ├── images/
│   ├── audio/
│   └── videos/
├── outputs/
│   ├── text_results.csv
│   ├── image_objects.json
│   ├── transcripts.csv
│   ├── transcripts/
│   └── annotated_images/
├── scraper.py
├── text_analysis.py
├── download_images.py
├── yolo_analysis.py
├── download_audio.py
├── speech-analysis.py
├── requirements.txt
└── README.md
```

## Technologies
- Python
- Apify
- Hugging Face Transformers
- CAMeL-BERT
- YOLOv8
- OpenAI Whisper
- Pandas
- Matplotlib
- FFmpeg

## Analysis Tasks

### 1. Text Analysis
- Clean and preprocess Instagram comments.
- Perform Arabic sentiment analysis (positive, negative, neutral).
- Extract named entities (PER, LOC, ORG).
- Export results and visualisations.

### 2. Image Analysis
- Detect objects in Instagram images using YOLOv8.
- Extract object attributes.
- Save detections as JSON and annotated images.

### 3. Speech Analysis
- Extract audio from Instagram videos.
- Transcribe Arabic speech using Whisper.
- Save transcripts and processing information.

## Installation

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root and add your Apify API token:

```text
APIFY_TOKEN=your_apify_token
```

## Running the Pipeline

Run the scripts from the project root:

```bash
py scraper.py
py text_analysis.py
py download_images.py
py yolo_analysis.py
py download_audio.py
py speech-analysis.py
```

## Output
All generated analysis results are stored in the `outputs/` directory.

## Notes
- The project uses publicly available Instagram content.
- Model predictions may contain errors, particularly when processing Lebanese dialect and Arabizi.
- API credentials are stored in `.env` and should not be committed to Git.