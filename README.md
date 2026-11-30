# BrainRotLM: Document-to-Reel Pipeline

BrainRotLM is a sophisticated pipeline designed to transform documents (PDFs, PPTXs) or raw text into "BrainRot" style short-form videos (Reels/TikToks). It combines Retrieval-Augmented Generation (RAG), high-quality Voice Cloning (TTS), and automated video editing to create engaging content with background gameplay and karaoke-style subtitles.

## 🚀 Overview

The project is structured as a modular framework, allowing for flexible implementations of LLMs, Vector Stores, and Embedding models. The core objective is to take a source document, process its content, and generate a video featuring a cloned voice narrating the content over popular background footage (e.g., Minecraft, Subway Surfers).

## 📁 Project Structure

```text
BrainRotLM/
├── config/             # Configuration and static data
│   ├── settings.py     # Pydantic-based environment settings & validation
│   └── voice_data.py   # Reference texts and audio mappings for voices
├── contracts/          # Abstract Base Classes (Interfaces)
│   ├── llm_contract.py
│   ├── vector_store_contract.py
│   └── embedding_contract.py
├── core/               # Business logic / RAG Pipeline (Placeholder)
├── providers/          # Concrete implementations of contracts
│   ├── llm/            # Groq, Ollama
│   ├── vector store/   # Pinecone, ChromaDB
│   └── embedding/      # Gemini, HuggingFace
├── services/           # Core processing services
│   ├── document_processor.py # PDF/PPTX ingestion and chunking
│   ├── image_fetcher.py      # Keyword extraction, image search & preprocessing
│   ├── qwen_tts_generator.py # Qwen3-TTS voice cloning logic
│   └── video_generator.py    # MoviePy & FFmpeg video assembly + image overlays
├── public/             # Static media assets
│   └── media/
│       ├── avatars/    # Character avatar images (michael, dwight, jim, creed)
│       ├── images/     # Cached content images fetched from the internet
│       ├── videos/     # Background footage (minecraft.mp4, subway_surfers.mp4)
│       └── voices/     # Reference audio for voice cloning
├── clones/             # Output directory for generated audio clones
├── requirements.txt    # Python dependencies
└── voice_cloning_tester.py # Utility to test TTS capabilities
```

## 🛠️ Key Components

### 1. Document Processing (`services/document_processor.py`)
Uses LangChain to load and split documents. Supported formats include:
- **PDF**: via `PyPDFLoader`
- **PPTX**: via `UnstructuredPowerPointLoader`
- **Chunking**: Implements `RecursiveCharacterTextSplitter` for optimal context retention.

### 2. Voice Generation (`services/qwen_tts_generator.py`)
Utilizes the **Qwen3-TTS-12Hz-1.7B-Base** model for state-of-the-art voice cloning.
- **Reference-Based**: Clones voices based on a short sample audio and corresponding reference text.
- **Pre-configured Voices**: Includes profiles for "Michael", "Jim", "Dwight", and "Creed" from *The Office*.

### 3. Image Overlay (`services/image_fetcher.py`)
Adds visual context to the video by overlaying relevant images alongside karaoke subtitles.
- **Keyword Extraction**: Uses **YAKE** (Yet Another Keyword Extractor) to identify key phrases from the narration text.
- **Image Search**: Fetches relevant images from the internet via **DuckDuckGo** (no API key required).
- **Card Preprocessing**: Uses **Pillow** to style images into white rounded-corner cards with drop shadows.
- **Character Avatars**: Pre-generated cartoon avatars for each Office character (Michael, Dwight, Jim, Creed).

### 4. Video Assembly (`services/video_generator.py`)
The engine behind the visual output, using `MoviePy` and `FFmpeg`.
- **Dynamic Backgrounds**: Randomly selects segments from background videos to match audio duration.
- **Subtitles**: 
    - Generates standard **SRT** files.
    - Generates **ASS** files for **Karaoke-style** word-by-word highlighting (bright yellow on white).
- **Image Compositing**: Overlays content images (top-center) and character avatars (bottom-left) using FFmpeg filter graphs.
- **Hardcoding Subtitles**: Uses FFmpeg filters to burn subtitles directly into the video stream.

### 4. Modular Providers (`providers/`)
The system is designed to be provider-agnostic:
- **LLM**: Support for Groq (Cloud) and Ollama (Local).
- **Vector Store**: Support for Pinecone (Cloud) and ChromaDB (Local).
- **Embedding**: Support for Google Gemini and HuggingFace models.

## ⚙️ Setup & Configuration

1. **Environment Variables**: Create a `.env` file based on the validation logic in `config/settings.py`.
   ```env
   ENV=LOCAL # or CLOUD
   GROQ_API_KEY=your_key
   PINECONE_API_KEY=your_key
   PINECONE_INDEX_NAME=your_index
   IMAGE_OVERLAY_ENABLED=true
   IMAGE_CACHE_DIR="public/media/images"
   # ... see settings.py for all options
   ```

2. **Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: Requires FFmpeg installed on the system PATH for video/subtitle processing.*

3. **Media Assets**:
   Place background videos in `public/media/videos/` and voice samples in `public/media/voices/`.

## 🔄 Workflow Summary

1. **Ingest**: `DocumentProcessor` breaks down a file into searchable chunks.
2. **Retrieve/Generate**: (Planned in `core`) LLM identifies key points or summarizes content.
3. **Narrate**: `VoiceGenerator` produces a `.wav` file using a selected voice clone.
4. **Fetch Visuals**: `ImageFetcher` extracts keywords, fetches a relevant image, and preprocesses it into a styled card.
5. **Render**: `VideoGenerator` cuts a background clip, generates karaoke subtitles, burns them onto the video, composites the content image and character avatar, and merges the audio.

## 🎬 Dialogue Reels (default mode)

Give it a topic; the LLM decides everything else. Two Office characters talk
through the topic: the **first** cast member asks / gets it wrong, the rest explain.

```bash
python main.py --topic "Two Sum LeetCode problem"                       # michael asks, dwight explains
python main.py --topic "Sliding window technique" --cast jim,dwight --theme subway_surfers
python main.py --topic "Binary search" --dry-run                        # just write + print the script
python main.py --script-file outputs/binary_search_script.json          # re-render an edited script
python main.py --mode monologue --topic "Backpropagation" --voice dwight # old single-narrator mode
```

Pipeline (`core/dialogue_pipeline.py`):

1. **Write** — `core/dialogue_writer.py`: one LLM call returns speaker- and emotion-tagged
   `<LINE>`s plus `<VISUAL>` cues (image search queries or code snippets) placed at the line
   where they should appear. Saved to `outputs/<topic>_script.json` so you can edit and re-render.
2. **Voice** — `VoiceGenerator.generate_dialogue`: each line is cloned in its speaker's voice.
   Qwen3-TTS Base takes no style instructions, so emotion comes from the words the LLM writes,
   per-emotion sampling (`EMOTION_PROFILES`) and pauses. Every take is transcribed by Whisper and
   regenerated (up to 3x) if words are missing or the speaking rate is implausible.
3. **Visuals** — `services/visual_cards.py`: code becomes a syntax-highlighted editor card;
   images are fetched from DuckDuckGo and fitted (not cropped) into a card.
4. **Render** — `services/dialogue_video.py`: a single FFmpeg pass composes gameplay, cards
   (drop-in), the active speaker's avatar (alternating sides, slide-up + talking bob) and
   word-pop karaoke subtitles in the speaker's colour.

Tips:
- Script quality depends heavily on the LLM. `openai/gpt-oss-120b` on Groq works well; set
  `LLM_PROVIDER=groq` in `.env` to use it even with `ENV=LOCAL`.
- If Hugging Face downloads fail with an expired token, run `hf auth login` (cached models load
  from the local snapshot regardless).

## 📝 Usage Example (TTS + Image Overlay)

```python
from services.qwen_tts_generator import VoiceGenerator
from services.image_fetcher import ImageFetcher
from services.video_generator import VideoGenerator

# 1. Generate audio
vg = VoiceGenerator()
vg.generate_audio("Identity theft is not a joke, Jim!", "dwight")

# 2. Fetch and preprocess a content image
fetcher = ImageFetcher()
content_image = fetcher.get_content_image("Identity theft is not a joke, Jim!")

# 3. Generate video with image overlay and character avatar
video_gen = VideoGenerator('minecraft', 'temp_files/audio.wav',
                           'Identity theft is not a joke, Jim!', voice='dwight')
video_gen.generate_video(content_image_path=content_image)
```

---
*Created for BrainRotLM - Automating the future of short-form content.*
