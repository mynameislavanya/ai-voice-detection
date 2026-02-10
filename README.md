# 🎙️ Multilingual Voice Authenticator: AI vs Human Detection

A Deep Learning-based web application that identifies whether an audio clip is a **Real Human Voice** or **AI-Generated (Deepfake)**.

## 🛠️ How the dataset was built

The strength of this model lies in its custom-curated dataset. Instead of using a pre-made "Human vs AI" set, we engineered a balanced dataset from diverse sources:

### 1. Human Baseline: Google Fleurs Dataset

* **Source:** Direct integration with the **Google Fleurs English Parquet** files via direct link.
* **Processing:** Extracted raw audio data and metadata to establish a "Gold Standard" for natural human speech, including variations in accent and tone.

### 2. AI Generation: Synthetic Speech Synthesis

To train the model to recognize "Robotic" signatures, we generated a matching synthetic dataset using:

* **gTTS (Google Text-to-Speech):** To capture cloud-based, high-quality neural AI voices.
* **pyttsx3:** To capture offline, rule-based synthesized voices.
* **Automation:** Used `tqdm` for progress tracking and `io/requests` for memory-efficient data handling during the synthesis of thousands of samples.

### 3. Audio Standardization

* **Format:** All samples (Human and AI) were converted from raw formats/Parquet data into **.wav** files using `librosa` and `soundfile (sf)`.
* **Consistency:** Standardized to **22050Hz**, Mono channel, and fixed **3-second** durations.

---

## 🚀 Key Features

* **AI Detection:** Deep CNN analysis of 40 MFCC features to detect synthetic spectral artifacts.
* **Language Identification:** Uses **OpenAI Whisper** to detect the spoken language (e.g., Hindi, English, Telugu).
* **Code-to-Name Mapping:** Automatically converts technical language codes (e.g., `HI`) to readable names (e.g., `Hindi`).
* **FFmpeg-Free Pipeline:** Optimized backend that uses `librosa` to pass raw arrays to Whisper, eliminating system-level dependencies.

---

## 📊 The Workflow

1. **Ingest:** User uploads a `.wav` file.
2. **Whisper Path:** Librosa reads the file as a raw array; Whisper identifies the language from the 16kHz resampled data.
3. **CNN Path:** The file is converted into an **MFCC Spectrogram**, creating a visual representation of the audio's texture.
4. **Classification:** The CNN model (trained on the Fleurs/TTS dataset) determines if the spectral patterns match human or synthetic signatures.

---

## ⚙️ Tech Stack

* **Dataset Management:** Pandas, Requests, IO, Parquet
* **AI Synthesis:** gTTS, pyttsx3
* **Audio Processing:** Librosa, Soundfile
* **Deep Learning:** TensorFlow, Keras (CNN), OpenAI Whisper
* **Backend:** Flask

---

## Supported Languages

* **English**
* **Hindi**
* **Tamil**
* **Telugu**
* **Malayalam**

---

## ⚙️ Installation

1. **Install Dependencies**
```bash
pip install flask librosa tensorflow numpy openai-whisper soundfile pandas requests tqdm

```

2. **Run the Server**
```bash
python app.py

```

Access the app at `http://127.0.0.1:5000`.

---
