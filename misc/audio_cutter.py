"""
Audio Cutter Script for Voice Sample Preparation

This script takes a WAV file from public/media/voices/originals/ and a list of 
timestamps, extracts the specified time segments, and concatenates them into a 
single output file ready for voice cloning.

Usage:
    python misc/audio_cutter.py <character_name> <start1> <end1> [<start2> <end2> ...]

Example:
    python misc/audio_cutter.py michael 1 5 8 12
    
    This will:
    - Read from: public/media/voices/originals/michael.wav
    - Extract segments: 1-5s and 8-12s
    - Save to: public/media/voices/michael.wav (ready for voice cloning)

Available characters: michael, jim, dwight, pam, creed

Requirements:
    - FFmpeg must be installed and in your PATH
    - Original audio files in public/media/voices/originals/
"""

import sys
import os
import subprocess
import tempfile
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
ORIGINALS_DIR = PROJECT_ROOT / "public" / "media" / "voices" / "originals"
OUTPUT_DIR = PROJECT_ROOT / "public" / "media" / "voices"
AVAILABLE_CHARACTERS = ["michael", "jim", "dwight", "pam", "creed"]


def get_audio_duration(input_file: str) -> float:
    """
    Get the duration of an audio file using FFmpeg.
    
    Args:
        input_file: Path to the audio file
    
    Returns:
        Duration in seconds
    """
    command = [
        'ffprobe',
        '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        input_file
    ]
    
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except subprocess.CalledProcessError:
        raise RuntimeError("Could not determine audio duration. Is FFmpeg installed?")


def cut_audio_segment(input_file: str, start: float, end: float, output_file: str):
    """
    Cut a segment from an audio file using FFmpeg.
    
    Args:
        input_file: Path to the input file
        start: Start time in seconds
        end: End time in seconds
        output_file: Path to the output file
    """
    duration = end - start
    
    command = [
        'ffmpeg',
        '-i', input_file,
        '-ss', str(start),
        '-t', str(duration),
        '-c', 'copy',
        '-y',
        output_file
    ]
    
    subprocess.run(command, capture_output=True, check=True)


def concatenate_audio_files(file_list: list, output_file: str):
    """
    Concatenate multiple audio files using FFmpeg.
    
    Args:
        file_list: List of audio file paths to concatenate
        output_file: Path to the output file
    """
    # Create a temporary file list for FFmpeg concat
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        concat_file = f.name
        for audio_file in file_list:
            # Use forward slashes and escape special characters
            escaped_path = audio_file.replace('\\', '/').replace("'", "'\\''")
            f.write(f"file '{escaped_path}'\n")
    
    try:
        command = [
            'ffmpeg',
            '-f', 'concat',
            '-safe', '0',
            '-i', concat_file,
            '-c', 'copy',
            '-y',
            output_file
        ]
        
        subprocess.run(command, capture_output=True, check=True)
    finally:
        # Clean up temporary file
        if os.path.exists(concat_file):
            os.remove(concat_file)


def cut_and_merge_audio(character_name: str, timestamps: list):
    """
    Cuts audio segments and merges them together using FFmpeg.
    
    Args:
        character_name: Character name (e.g., "michael", "jim", "dwight", "pam", "creed")
        timestamps: List of timestamps in seconds [start1, end1, start2, end2, ...]
    
    Returns:
        Path to the output file
    """
    
    # Validate character name
    if character_name not in AVAILABLE_CHARACTERS:
        raise ValueError(
            f"Invalid character name: {character_name}\n"
            f"Available characters: {', '.join(AVAILABLE_CHARACTERS)}"
        )
    
    # Validate timestamps
    if len(timestamps) % 2 != 0:
        raise ValueError("Timestamps must be provided in pairs (start, end)")
    
    # Set up file paths
    input_file = str(ORIGINALS_DIR / f"{character_name}.wav")
    output_file = str(OUTPUT_DIR / f"{character_name}.wav")
    
    # Check if input file exists
    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f"Original audio file not found: {input_file}\n"
            f"Please place the file in: {ORIGINALS_DIR}"
        )
    
    # Check if FFmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise RuntimeError("FFmpeg not found. Please install FFmpeg and add it to your PATH.")
    
    print(f"🎤 Processing voice sample for: {character_name}")
    print(f"📂 Input: {input_file}")
    
    # Get audio duration
    try:
        audio_duration = get_audio_duration(input_file)
        print(f"⏱️  Original audio duration: {audio_duration:.2f}s")
    except Exception as e:
        print(f"⚠️  Warning: Could not determine duration ({e})")
        audio_duration = None
    
    # Convert timestamps to pairs
    timestamp_pairs = [(timestamps[i], timestamps[i+1]) for i in range(0, len(timestamps), 2)]
    
    # Validate timestamp pairs
    for start, end in timestamp_pairs:
        if start >= end:
            raise ValueError(f"Invalid timestamp pair: start ({start}) must be less than end ({end})")
        if audio_duration and end > audio_duration:
            raise ValueError(f"End timestamp ({end}s) exceeds audio duration ({audio_duration:.2f}s)")
    
    # Create temporary directory for segments
    temp_dir = tempfile.mkdtemp()
    segment_files = []
    
    try:
        print(f"\n✂️  Extracting segments:")
        for i, (start, end) in enumerate(timestamp_pairs, 1):
            segment_file = os.path.join(temp_dir, f"segment_{i}.wav")
            
            print(f"   Segment {i}: {start}s → {end}s ({end - start}s duration)")
            cut_audio_segment(input_file, start, end, segment_file)
            segment_files.append(segment_file)
        
        # Concatenate all segments
        print(f"\n🔗 Merging {len(segment_files)} segments...")
        concatenate_audio_files(segment_files, output_file)
        
        # Calculate total duration
        total_duration = sum(end - start for start, end in timestamp_pairs)
        
        print(f"\n✅ Success! Voice sample created:")
        print(f"   Duration: {total_duration:.2f}s")
        print(f"   Saved to: {output_file}")
        print(f"\n💡 Ready for voice cloning! Use voice_profile=\"{character_name}\" in generate_reel()")
        
        return output_file
    
    except subprocess.CalledProcessError as e:
        print(f"\n❌ FFmpeg Error:")
        if e.stderr:
            print(e.stderr.decode('utf-8'))
        raise RuntimeError("FFmpeg command failed. Check the error above.")
    
    finally:
        # Clean up temporary segment files
        for segment_file in segment_files:
            if os.path.exists(segment_file):
                try:
                    os.remove(segment_file)
                except:
                    pass
        
        # Remove temporary directory
        try:
            os.rmdir(temp_dir)
        except:
            pass


def interactive_mode():
    """
    Interactive mode that prompts user for input.
    """
    print("=" * 70)
    print("� Voice Sample Cutter - Interactive Mode")
    print("=" * 70)
    
    # Show available characters
    print(f"\nAvailable characters: {', '.join(AVAILABLE_CHARACTERS)}")
    
    # Get character name
    character_name = input("\nEnter character name: ").strip().lower()
    
    # Get timestamps
    print("\nEnter timestamps as space-separated numbers (start1 end1 start2 end2 ...):")
    print("Example: 1 5 8 12")
    timestamp_str = input("Timestamps: ").strip()
    
    try:
        timestamps = [float(x) for x in timestamp_str.split()]
    except ValueError:
        print("❌ Error: Invalid timestamp format. Please enter numbers only.")
        return
    
    # Process the audio
    try:
        cut_and_merge_audio(character_name, timestamps)
    except Exception as e:
        print(f"\n❌ Error: {e}")


def main():
    """
    Main function to handle command-line arguments or interactive mode.
    """
    print("=" * 70)
    print("� Voice Sample Cutter for BrainRotLM")
    print("=" * 70)
    
    if len(sys.argv) < 4:
        print("\nUsage:")
        print('  python misc/audio_cutter.py <character> <start1> <end1> [<start2> <end2> ...]')
        print("\nAvailable characters:")
        print(f'  {", ".join(AVAILABLE_CHARACTERS)}')
        print("\nExamples:")
        print('  python misc/audio_cutter.py michael 1 5 8 12')
        print('  python misc/audio_cutter.py dwight 0 3.5 10 15.2 20 25.8')
        print("\nWhat this does:")
        print('  - Reads from: public/media/voices/originals/<character>.wav')
        print('  - Extracts specified segments and combines them')
        print('  - Saves to: public/media/voices/<character>.wav')
        print('  - Ready for voice cloning in VideoGenerator!')
        print("=" * 70)
        
        # Ask if user wants interactive mode
        choice = input("\nRun in interactive mode? (y/n): ").strip().lower()
        if choice == 'y':
            interactive_mode()
        return
    
    # Parse command-line arguments
    character_name = sys.argv[1].lower()
    
    try:
        timestamps = [float(x) for x in sys.argv[2:]]
    except ValueError:
        print("❌ Error: All timestamps must be valid numbers.")
        return
    
    # Process the audio
    try:
        cut_and_merge_audio(character_name, timestamps)
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()
