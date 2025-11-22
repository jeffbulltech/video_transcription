#!/usr/bin/env python3
"""
Video and Audio Transcription Application
Transcribes video files and audio recordings using OpenAI Whisper.
"""

import os
import sys
import argparse
import ssl
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional

try:
    import whisper
    from moviepy import VideoFileClip
except ImportError as e:
    print(f"Error: Missing required package. Please install dependencies: {e}")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)


class Transcriber:
    """Handles transcription of video and audio files."""
    
    def __init__(self, model_size: str = "base", disable_ssl_verify: bool = False):
        """
        Initialize the transcriber with a Whisper model.
        
        Args:
            model_size: Size of Whisper model to use. Options: tiny, base, small, medium, large
                       Larger models are more accurate but slower.
            disable_ssl_verify: If True, disables SSL certificate verification (use with caution)
        """
        print(f"Loading Whisper model '{model_size}'... This may take a moment.")
        
        # Handle SSL certificate issues if needed
        original_urlopen = None
        if disable_ssl_verify:
            print("Warning: SSL certificate verification is disabled. This is less secure.")
            # Create unverified SSL context
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            
            # Monkey patch urllib to use unverified context
            original_urlopen = urllib.request.urlopen
            def urlopen_with_ssl_bypass(*args, **kwargs):
                if 'context' not in kwargs:
                    kwargs['context'] = ssl_context
                return original_urlopen(*args, **kwargs)
            urllib.request.urlopen = urlopen_with_ssl_bypass
        
        try:
            self.model = whisper.load_model(model_size)
            print("Model loaded successfully!")
        except urllib.error.URLError as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e) or "SSL" in str(e):
                print("\n" + "="*60)
                print("SSL Certificate Verification Error")
                print("="*60)
                print("The model download failed due to SSL certificate verification.")
                print("\nTo fix this, try one of the following:")
                print("1. Run with --disable-ssl-verify flag (less secure):")
                print("   python3 transcriber.py your_file.m4a --disable-ssl-verify")
                print("\n2. Install Python certificates (macOS):")
                print("   /Applications/Python\\ 3.11/Install\\ Certificates.command")
                print("   (Adjust path for your Python version)")
                print("\n3. Update certificates manually:")
                print("   pip install --upgrade certifi")
                print("="*60)
                raise
            else:
                raise
        finally:
            # Restore original urlopen if we patched it
            if original_urlopen is not None:
                urllib.request.urlopen = original_urlopen
    
    def extract_audio_from_video(self, video_path: str, output_audio_path: str) -> str:
        """
        Extract audio from a video file.
        
        Args:
            video_path: Path to the video file
            output_audio_path: Path where extracted audio will be saved
            
        Returns:
            Path to the extracted audio file
        """
        print(f"Extracting audio from video: {video_path}")
        try:
            video = VideoFileClip(video_path)
            audio = video.audio
            audio.write_audiofile(output_audio_path, verbose=False, logger=None)
            audio.close()
            video.close()
            print(f"Audio extracted to: {output_audio_path}")
            return output_audio_path
        except Exception as e:
            print(f"Error extracting audio: {e}")
            raise
    
    def transcribe_file(self, file_path: str, language: Optional[str] = None, enable_diarization: bool = False) -> dict:
        """
        Transcribe an audio or video file.
        
        Args:
            file_path: Path to the audio or video file
            language: Optional language code (e.g., 'en', 'es', 'fr'). 
                     If None, Whisper will auto-detect.
            enable_diarization: If True, perform speaker diarization (requires pyannote.audio)
            
        Returns:
            Dictionary containing transcription results with optional speaker information
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Check if it's a video file
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.m4v'}
        is_video = file_path.suffix.lower() in video_extensions
        
        audio_path = str(file_path)
        
        # Extract audio if it's a video file
        if is_video:
            temp_audio_path = file_path.with_suffix('.wav')
            audio_path = self.extract_audio_from_video(str(file_path), str(temp_audio_path))
            cleanup_temp = True
        else:
            cleanup_temp = False
        
        try:
            print(f"Transcribing: {file_path.name}")
            print("This may take a while depending on file length and model size...")
            
            # Perform speaker diarization if requested
            speaker_segments = None
            if enable_diarization:
                speaker_segments = self._perform_speaker_diarization(audio_path)
            
            # Transcribe the audio
            result = self.model.transcribe(
                audio_path,
                language=language,
                verbose=True
            )
            
            # Add speaker information to segments if available
            if speaker_segments:
                result['speaker_segments'] = speaker_segments
                # Match speakers to transcription segments
                for segment in result.get('segments', []):
                    segment_start = segment['start']
                    segment_end = segment['end']
                    # Find the speaker for this segment (use the speaker for the majority of the segment)
                    best_speaker = None
                    best_overlap = 0
                    for (spk_start, spk_end), speaker in speaker_segments.items():
                        # Calculate overlap
                        overlap_start = max(segment_start, spk_start)
                        overlap_end = min(segment_end, spk_end)
                        if overlap_end > overlap_start:
                            overlap = overlap_end - overlap_start
                            if overlap > best_overlap:
                                best_overlap = overlap
                                best_speaker = speaker
                    segment['speaker'] = best_speaker if best_speaker else 'Unknown'
            
            return result
        finally:
            # Clean up temporary audio file if created
            if cleanup_temp and os.path.exists(audio_path):
                os.remove(audio_path)
                print(f"Cleaned up temporary audio file: {audio_path}")
    
    def save_transcript(self, transcript: dict, output_path: str, format: str = "txt"):
        """
        Save transcription to a file.
        
        Args:
            transcript: Transcription dictionary from Whisper
            output_path: Path where transcript will be saved
            format: Output format - 'txt' for plain text, 'srt' for subtitles, 'vtt' for WebVTT, 'md' for markdown
        """
        output_path = Path(output_path)
        
        if format == "txt":
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(transcript['text'])
        elif format == "srt":
            # Generate SRT subtitle format
            segments = transcript.get('segments', [])
            with open(output_path, 'w', encoding='utf-8') as f:
                for i, segment in enumerate(segments, 1):
                    start = self._format_timestamp(segment['start'])
                    end = self._format_timestamp(segment['end'])
                    text = segment['text'].strip()
                    f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
        elif format == "vtt":
            # Generate WebVTT format
            segments = transcript.get('segments', [])
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("WEBVTT\n\n")
                for segment in segments:
                    start = self._format_timestamp_vtt(segment['start'])
                    end = self._format_timestamp_vtt(segment['end'])
                    text = segment['text'].strip()
                    f.write(f"{start} --> {end}\n{text}\n\n")
        elif format == "md":
            # Generate Markdown format with timestamps and speaker organization
            segments = transcript.get('segments', [])
            has_speakers = any(segment.get('speaker') for segment in segments)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                # Write header
                f.write("# Transcript\n\n")
                if transcript.get('language'):
                    f.write(f"**Language:** {transcript.get('language', 'unknown')}\n\n")
                if transcript.get('duration'):
                    duration_str = self._format_timestamp_readable(transcript.get('duration', 0))
                    f.write(f"**Duration:** {duration_str}\n\n")
                f.write("---\n\n")
                
                # Group segments by speaker if available
                if has_speakers:
                    # Organize by speaker
                    current_speaker = None
                    for segment in segments:
                        speaker = segment.get('speaker', 'Unknown')
                        start_time = self._format_timestamp_readable(segment['start'])
                        end_time = self._format_timestamp_readable(segment['end'])
                        text = segment['text'].strip()
                        
                        # New speaker section
                        if speaker != current_speaker:
                            if current_speaker is not None:
                                f.write("\n")
                            f.write(f"## Speaker: {speaker}\n\n")
                            current_speaker = speaker
                        
                        # Write segment with timestamp
                        f.write(f"**[{start_time} - {end_time}]** {text}\n\n")
                else:
                    # Organize by timestamps only
                    for segment in segments:
                        start_time = self._format_timestamp_readable(segment['start'])
                        end_time = self._format_timestamp_readable(segment['end'])
                        text = segment['text'].strip()
                        f.write(f"**[{start_time} - {end_time}]** {text}\n\n")
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Transcript saved to: {output_path}")
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds to SRT timestamp format (HH:MM:SS,mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def _format_timestamp_vtt(self, seconds: float) -> str:
        """Format seconds to WebVTT timestamp format (HH:MM:SS.mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    
    def _format_timestamp_readable(self, seconds: float) -> str:
        """Format seconds to human-readable timestamp (HH:MM:SS)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"
    
    def _perform_speaker_diarization(self, audio_path: str) -> Optional[dict]:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            Dictionary mapping time ranges to speaker IDs, or None if diarization fails
        """
        try:
            from pyannote.audio import Pipeline
            import os
            
            print("Performing speaker diarization...")
            
            # Get HuggingFace token from environment variable
            hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
            
            if not hf_token:
                print("Warning: HuggingFace token not found. Set HF_TOKEN environment variable.")
                print("Get a token from: https://huggingface.co/settings/tokens")
                print("Then run: export HF_TOKEN=your_token_here")
                print("Continuing without speaker identification...")
                return None
            
            # Try to load the diarization pipeline
            print("Loading speaker diarization model (this may take a moment)...")
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=hf_token
            )
            
            # Run diarization
            print("Analyzing speakers...")
            diarization = pipeline(audio_path)
            
            # Convert to a dictionary format: {(start, end): speaker_id, ...}
            speaker_segments = {}
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speaker_segments[(turn.start, turn.end)] = speaker
            
            num_speakers = len(set(speaker_segments.values()))
            print(f"Detected {num_speakers} speaker(s)")
            return speaker_segments
            
        except ImportError:
            print("Warning: pyannote.audio not installed. Speaker diarization disabled.")
            print("Install with: pip install pyannote.audio")
            print("Also install PyTorch: pip install torch torchaudio")
            return None
        except Exception as e:
            print(f"Warning: Speaker diarization failed: {e}")
            print("Continuing without speaker identification...")
            return None


def main():
    """Main entry point for the transcription application."""
    parser = argparse.ArgumentParser(
        description="Transcribe video files and audio recordings using OpenAI Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Transcribe a video file
  python transcriber.py video.mp4
  
  # Transcribe an audio file with specific language
  python transcriber.py audio.wav --language en
  
  # Use a larger model for better accuracy
  python transcriber.py video.mp4 --model large
  
  # Save as SRT subtitle file
  python transcriber.py video.mp4 --output subtitles.srt --format srt
        """
    )
    
    parser.add_argument(
        'input_file',
        type=str,
        help='Path to the video or audio file to transcribe'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output file path (default: input_file with .txt extension)'
    )
    
    parser.add_argument(
        '-f', '--format',
        type=str,
        choices=['txt', 'srt', 'vtt', 'md'],
        default='md',
        help='Output format: txt (plain text), srt (subtitles), vtt (WebVTT), or md (markdown) (default: md)'
    )
    
    parser.add_argument(
        '-m', '--model',
        type=str,
        choices=['tiny', 'base', 'small', 'medium', 'large'],
        default='base',
        help='Whisper model size (default: base). Larger models are more accurate but slower.'
    )
    
    parser.add_argument(
        '-l', '--language',
        type=str,
        default=None,
        help='Language code (e.g., en, es, fr). If not specified, auto-detects language.'
    )
    
    parser.add_argument(
        '--disable-ssl-verify',
        action='store_true',
        help='Disable SSL certificate verification (use if you get SSL errors). Less secure.'
    )
    
    parser.add_argument(
        '--diarize',
        action='store_true',
        help='Enable speaker diarization (identifies different speakers). Requires pyannote.audio.'
    )
    
    args = parser.parse_args()
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        input_path = Path(args.input_file)
        if args.format == 'txt':
            output_path = str(input_path.with_suffix('.txt'))
        elif args.format == 'srt':
            output_path = str(input_path.with_suffix('.srt'))
        elif args.format == 'vtt':
            output_path = str(input_path.with_suffix('.vtt'))
        elif args.format == 'md':
            output_path = str(input_path.with_suffix('.md'))
    
    try:
        # Initialize transcriber
        transcriber = Transcriber(model_size=args.model, disable_ssl_verify=args.disable_ssl_verify)
        
        # Transcribe the file
        result = transcriber.transcribe_file(args.input_file, language=args.language, enable_diarization=args.diarize)
        
        # Save the transcript
        transcriber.save_transcript(result, output_path, format=args.format)
        
        # Print summary
        print("\n" + "="*50)
        print("TRANSCRIPTION COMPLETE")
        print("="*50)
        print(f"Input file: {args.input_file}")
        print(f"Output file: {output_path}")
        print(f"Detected language: {result.get('language', 'unknown')}")
        print(f"Duration: {result.get('duration', 0):.2f} seconds")
        print(f"Text length: {len(result['text'])} characters")
        print("="*50)
        
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


