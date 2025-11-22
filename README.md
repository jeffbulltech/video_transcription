# Video and Audio Transcription Application

A Python-based application that transcribes video files and audio recordings using OpenAI's Whisper model. This tool can extract audio from video files and generate transcripts in multiple formats (plain text, SRT subtitles, WebVTT, or Markdown). The default Markdown format organizes transcripts by timestamps and optionally by speaker.

## Features

- 🎥 **Video Support**: Automatically extracts audio from video files (MP4, AVI, MOV, MKV, etc.)
- 🎤 **Audio Support**: Works with common audio formats (WAV, MP3, M4A, etc.)
- 🌍 **Multi-language**: Auto-detects language or specify a language code
- 📝 **Multiple Formats**: Export transcripts as plain text, SRT subtitles, WebVTT, or Markdown
- 📅 **Timestamp Organization**: Markdown format organizes transcripts by timestamps
- 👥 **Speaker Diarization**: Optional speaker identification (requires pyannote.audio)
- 🚀 **Offline**: Works completely offline after initial model download
- ⚡ **Flexible Models**: Choose from different model sizes (tiny to large) based on accuracy/speed needs

## Requirements

- Python 3.8 or higher
- FFmpeg (required for video processing)

### Installing FFmpeg

**macOS:**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install ffmpeg
```

**Windows:**
Download from [FFmpeg website](https://ffmpeg.org/download.html) or use:
```bash
choco install ffmpeg
```

## Installation

1. Clone or download this repository

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

**Note:** The first time you run the application, Whisper will download the model you specify. This may take a few minutes depending on your internet connection.

## Usage

### Basic Usage

Transcribe a video file:
```bash
python transcriber.py video.mp4
```

Transcribe an audio file:
```bash
python transcriber.py audio.wav
```

### Advanced Options

**Specify output file:**
```bash
python transcriber.py video.mp4 -o transcript.txt
```

**Choose output format (txt, srt, vtt, or md):**
```bash
python transcriber.py video.mp4 --format md
```

**Enable speaker diarization (identifies different speakers):**
```bash
python transcriber.py video.mp4 --format md --diarize
```

**Use a larger model for better accuracy:**
```bash
python transcriber.py video.mp4 --model large
```

**Specify language (auto-detected if not specified):**
```bash
python transcriber.py video.mp4 --language en
```

**Combine options:**
```bash
python transcriber.py video.mp4 --model medium --format srt --output subtitles.srt --language en
```

### Command Line Arguments

- `input_file`: Path to the video or audio file (required)
- `-o, --output`: Output file path (default: input filename with .txt extension)
- `-f, --format`: Output format - `txt`, `srt`, `vtt`, or `md` (default: `md`)
- `-m, --model`: Whisper model size - `tiny`, `base`, `small`, `medium`, or `large` (default: `base`)
- `-l, --language`: Language code (e.g., `en`, `es`, `fr`). Auto-detects if not specified.
- `--diarize`: Enable speaker diarization (identifies different speakers). Requires pyannote.audio and HuggingFace token.
- `--disable-ssl-verify`: Disable SSL certificate verification (use if you get SSL errors). Less secure.

### Model Sizes

Choose a model based on your needs:

- **tiny**: Fastest, least accurate (~39M parameters)
- **base**: Good balance (default) (~74M parameters)
- **small**: Better accuracy (~244M parameters)
- **medium**: High accuracy (~769M parameters)
- **large**: Best accuracy, slowest (~1550M parameters)

## Supported File Formats

### Video Formats
- MP4, AVI, MOV, MKV, FLV, WMV, WebM, M4V

### Audio Formats
- WAV, MP3, M4A, FLAC, OGG, and other formats supported by FFmpeg

## Output Formats

### Plain Text (.txt)
Simple text file with the full transcription.

### SRT Subtitles (.srt)
Standard subtitle format compatible with most video players:
```
1
00:00:00,000 --> 00:00:05,000
Hello, this is a transcription.

2
00:00:05,000 --> 00:00:10,000
It includes timestamps for each segment.
```

### WebVTT (.vtt)
Web Video Text Tracks format for web players:
```
WEBVTT

00:00:00.000 --> 00:00:05.000
Hello, this is a transcription.

00:00:05.000 --> 00:00:10.000
It includes timestamps for each segment.
```

### Markdown (.md) - Default Format
Organized transcript with timestamps and optional speaker identification:
```markdown
# Transcript

**Language:** en
**Duration:** 05:23

---

## Speaker: SPEAKER_00

**[00:00 - 00:05]** Hello, this is the first speaker.

**[00:05 - 00:10]** Continuing with more content.

## Speaker: SPEAKER_01

**[00:10 - 00:15]** This is a different speaker responding.

**[00:15 - 00:20]** More from the second speaker.
```

When speaker diarization is not enabled, the markdown format organizes transcripts by timestamps only:
```markdown
# Transcript

**Language:** en
**Duration:** 05:23

---

**[00:00 - 00:05]** Hello, this is a transcription.

**[00:05 - 00:10]** It includes timestamps for each segment.

**[00:10 - 00:15]** Each segment is clearly marked.
```

## Speaker Diarization Setup (Optional)

To enable speaker identification, you need to:

1. **Install pyannote.audio:**
```bash
pip install pyannote.audio
```

2. **Get a HuggingFace token:**
   - Go to https://huggingface.co/settings/tokens
   - Create a new token (read access is sufficient)
   - Accept the terms for the `pyannote/speaker-diarization-3.1` model

3. **Set the token as an environment variable:**
```bash
export HF_TOKEN=your_token_here
```

4. **Use the --diarize flag:**
```bash
python transcriber.py meeting.mp4 --format md --diarize
```

**Note:** Speaker diarization requires additional processing time and may not work perfectly for all audio files. It works best with clear audio and distinct speakers.

## Examples

**Example 1: Quick transcription (default markdown format)**
```bash
python transcriber.py meeting_recording.mp4
# Creates meeting_recording.md with timestamps
```

**Example 2: Create subtitles for a video**
```bash
python transcriber.py presentation.mp4 --format srt
# Creates presentation.srt
```

**Example 3: High-quality transcription with speaker identification**
```bash
python transcriber.py interview.wav --model large --language en --format md --diarize
# Uses large model, specifies English, identifies speakers
```

**Example 4: Plain text output**
```bash
python transcriber.py audio.m4a --format txt
# Creates audio.txt (plain text, no timestamps)
```

## Troubleshooting

### "FFmpeg not found"
Make sure FFmpeg is installed and available in your system PATH. Verify with:
```bash
ffmpeg -version
```

### "CUDA out of memory" or slow processing
- Use a smaller model (e.g., `--model base` or `--model tiny`)
- Process shorter audio segments
- Close other applications using GPU memory

### "Model not found" error
The model will be downloaded automatically on first use. Ensure you have internet connection for the initial download.

### Low accuracy
- Try a larger model (`--model medium` or `--model large`)
- Specify the language explicitly with `--language`
- Ensure good audio quality in the source file

## License

This project uses OpenAI Whisper, which is licensed under the MIT License.

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) - The transcription model
- [MoviePy](https://github.com/Zulko/moviepy) - Video processing library


