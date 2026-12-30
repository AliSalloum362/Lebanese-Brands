import os
import subprocess
import json
import yt_dlp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE_DIR, "data", "audio")
VIDEO_DIR = os.path.join(BASE_DIR, "data", "videos")

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

URLS = [
    "https://www.instagram.com/share/NO2Fgtyld",
    "https://www.instagram.com/reel/Dd_I4vlsdqb/?bqrl=MXNndGxzZzd2aHhsdg==",
    "https://www.instagram.com/reel/DhIGISeJ-JM/?fqnt=MWlvN3JjNG11eDI3Ng==",
    "https://www.instagram.com/share/FcnnnLUDf",
    "https://www.instagram.com/reel/DbK7noXKmi6/?knvt=ajZ0ZXlreDlndmQ1"
]

for index, url in enumerate(URLS, start=1):
    print(f"\nProcessing video {index}...")

    video_path = os.path.join(VIDEO_DIR, f"track_{index}.%(ext)s")
    audio_path = os.path.join(AUDIO_DIR, f"track_{index}.wav")

    options = {
        "outtmpl": video_path,
        "format": "best",
        "noplaylist": True,
        "quiet": True
    }

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)

        duration = info.get("duration", 0)

        if not 30 <= duration <= 300:
            print(f"Skipped: duration is {duration} seconds.")
            continue

        downloaded_video = ydl.prepare_filename(info)

        command = [
            "ffmpeg", "-y",
            "-i", downloaded_video,
            "-vn", "-ac", "1",
            "-ar", "16000",
            audio_path
        ]

        subprocess.run(command, check=True, capture_output=True)

        print(f"SUCCESS: track_{index}.wav ({duration} seconds)")

    except Exception as error:
        print(f"FAILED video {index}: {error}")

print("\nDownload and extraction process finished.")