import os
import time
import wave
import csv
import whisper

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE_DIR, "data", "audio")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
TRANSCRIPTS_DIR = os.path.join(OUTPUT_DIR, "transcripts")

MODEL_SIZE = "base"


def get_duration(audio_path):
    with wave.open(audio_path, "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def main():
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)

    print("Loading Whisper model...")
    model = whisper.load_model(MODEL_SIZE)

    results = []

    for filename in sorted(os.listdir(AUDIO_DIR)):
        if not filename.endswith(".wav"):
            continue

        audio_path = os.path.join(AUDIO_DIR, filename)
        track_id = os.path.splitext(filename)[0]

        print(f"Transcribing {track_id}...")
        start_time = time.perf_counter()

        transcription = model.transcribe(audio_path, language="ar")

        processing_time = time.perf_counter() - start_time
        duration = get_duration(audio_path)

        transcript = transcription["text"].strip()
        detected_language = transcription.get("language", "unknown")

        output_path = os.path.join(
            TRANSCRIPTS_DIR, f"{track_id}.txt"
        )

        with open(output_path, "w", encoding="utf-8") as file:
            file.write(transcript)

        results.append({
            "track_id": track_id,
            "duration_s": round(duration, 2),
            "detected_language": detected_language,
            "model_size": MODEL_SIZE,
            "processing_time_s": round(processing_time, 2)
        })

        print(f"Saved {track_id}.txt")

    csv_path = os.path.join(OUTPUT_DIR, "transcripts.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "track_id",
                "duration_s",
                "detected_language",
                "model_size",
                "processing_time_s"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSUCCESS: {len(results)} tracks transcribed.")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()