import csv
import os
from datetime import datetime

import gradio as gr
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from transformers import pipeline

print("Loading the custom trained AI model...")
classifier = pipeline(
    "audio-classification",
    model="./models/urban-noise-ast-v1",
    local_files_only=True,
)

LOG_FILE = "noise_logs.csv"
TRIMMED_FILE = "temp_5s_clip.wav"

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Timestamp",
                "Zone",
                "Weather",
                "Urban Category",
                "Detected Sound",
                "dB(A)",
                "Alert Status",
            ]
        )


def map_to_urban_category(label):
    label_lower = label.lower()
    if any(
        word in label_lower
        for word in [
            "car",
            "vehicle",
            "truck",
            "bus",
            "engine",
            "traffic",
            "horn",
            "motorcycle",
            "train",
            "brake",
        ]
    ):
        return "Traffic & Vehicles"
    elif any(
        word in label_lower
        for word in [
            "siren",
            "alarm",
            "ambulance",
            "police",
            "fire engine",
            "civil defense",
        ]
    ):
        return "Emergency Siren / Alarm"

    elif any(
        word in label_lower
        for word in [
            "drill",
            "hammer",
            "saw",
            "jackhammer",
            "construction",
            "machinery",
            "tools",
            "grinding",
            "whoosh",
            "roar",
            "jet",
        ]
    ):
        return "Construction / Heavy Machinery"

    elif any(
        word in label_lower
        for word in [
            "speech",
            "talk",
            "crowd",
            "shout",
            "scream",
            "chatter",
            "music",
            "singing",
        ]
    ):
        return "Human Activity / Crowd"

    elif any(
        word in label_lower
        for word in ["dog", "bark", "bird", "animal", "chirp", "howl"]
    ):
        return "Animal & Nature"
    else:
        return "General Ambient Noise"


def get_noise_status(db_val, zone_type, urban_category):
    # Set zone-specific
    zone_limits = {
        "School Zone": 55,
        "Residential": 55,
        "Market / CBD": 65,
        "Highway / Traffic": 75,
        "Industrial Area": 87,
    }

    limit = zone_limits.get(zone_type, 65)

    # Flag heavy machinery/sirens immediately in safety zones
    if zone_type in ["School Zone", "Residential"] and urban_category in [
        "Construction / Heavy Machinery",
        "Emergency Siren / Alarm",
    ]:
        return (
            f"🔴 NOISE POLLUTION ({urban_category} strictly restricted in {zone_type})"
        )

    # compare the dB(A) value against the threshold
    if db_val >= limit + 10:
        return (
            f"🔴 SEVERE NOISE POLLUTION ({db_val} dB exceeds {limit} dB {zone_type}"
            " limit)"
        )
    elif db_val >= limit:
        return f"🟡 NOISE POLLUTION ({db_val} dB exceeds {limit} dB {zone_type} limit)"
    else:
        return f"🟢 ACCEPTABLE ({db_val} dB is within {limit} dB {zone_type} limit)"


def load_logs():
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        return df.tail(10).iloc[::-1]
    return pd.DataFrame()


def analyse_audio(audio_path, zone_type):
    if audio_path is None:
        return "Please upload or record and audio clip first.", load_logs()

    # 1. Check original duration and slice ONLY the first 5.0 seconds at 16kHz mono
    full_duration = librosa.get_duration(path=audio_path)
    y, sr = librosa.load(audio_path, sr=16000, mono=True, duration=5.0)
    used_duration = round(len(y) / sr, 1)

    # 2. Save the trimmed 5s audio clip so the AI only listens to max 5s
    sf.write(TRIMMED_FILE, y, int(sr))

    # 3. Estimate LAeq in dB(A) using RMS energy + calibrated offset
    rms = np.sqrt(np.mean(y**2))  # Root Mean Square of the amplitude
    dbfs = 20 * np.log10(rms + 1e-6)
    estimated_db = round(float(np.clip(dbfs + 92.8, 30, 120)), 1)

    # 4. Predict the noise source on the 5s clip
    predictions = classifier({"raw": y, "sampling_rate": sr}, top_k=3)
    top_source = predictions[0]["label"]
    confidence = round(predictions[0]["score"] * 100, 1)

    # 5. Apply urban categorization & zone-specific pollution rules
    print("Top source", top_source)
    urban_category = map_to_urban_category(top_source)
    status = get_noise_status(estimated_db, zone_type, urban_category)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 6. Append reading to CSV log
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                timestamp,
                zone_type,
                "Clear",
                urban_category,
                top_source,
                estimated_db,
                status,
            ]
        )

    trim_note = (
        f" *(Auto-trimmed from {round(full_duration, 1)}s to 5.0s)*"
        if full_duration > 5.0
        else ""
    )

    report = (
        f"## {urban_category}\n"
        f"**Specific AI Match:** {top_source} ({confidence}% confidence)\n"
        f"**Clip Analyzed:** {used_duration}s{trim_note}\n\n"
        f"### Loudness: {estimated_db} dB(A) — {status}\n"
        f"**Context:** {zone_type} | Clear | {timestamp}\n\n"
        "---\n"
        "**Runner-up AI matches:**\n"
        f"* {predictions[1]['label']} ({round(predictions[1]['score'] * 100, 1)}%)\n"
        f"* {predictions[2]['label']} ({round(predictions[2]['score'] * 100, 1)}%)"
    )

    return report, load_logs()


with gr.Blocks(title="Smart Urban Noise Monitor") as demo:
    gr.Markdown("# Smart Urban Noise Monitor")
    gr.Markdown(
        "Upload or record an audio clip(automatically capped at **5 seconds**)"
        " to classify urban noise and check zone-specific pollution limits."
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="1. Upload or Record Audio (Max 5s)",
            )
            zone_input = gr.Dropdown(
                [
                    "School Zone",
                    "Residential",
                    "Market / CBD",
                    "Highway / Traffic",
                    "Industrial Area",
                ],
                value="School Zone",
                label="2. Location Zone",
            )

            analyse_btn = gr.Button("Analyse Noise", variant="primary")

        with gr.Column(scale=1):
            output_report = gr.Markdown("Upload or record audio clip to begin...")

    gr.Markdown("### Recent Noise Monitoring Logs")
    log_table = gr.DataFrame(value=load_logs(), interactive=False)

    analyse_btn.click(
        fn=analyse_audio,
        inputs=[audio_input, zone_input],
        outputs=[output_report, log_table],
    )

demo.launch()
