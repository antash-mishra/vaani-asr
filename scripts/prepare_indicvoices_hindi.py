#!/usr/bin/env python3
"""
Prepare IndicVoices Hindi dataset for Qwen3-ASR finetuning.

This script:
1. Loads IndicVoices Hindi dataset via streaming
2. Filters samples by duration, text quality
3. Applies stratified sampling for diversity (speaker, scenario, gender)
4. Resamples audio to 16kHz mono
5. Exports to Qwen3-ASR JSONL format

Usage:
    python prepare_indicvoices_hindi.py --output_dir ./data/hindi --target_hours 2.0
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

class FilterConfig:
    """Configuration for data filtering"""
    MIN_DURATION: float = 3.0        # Minimum audio duration in seconds
    MAX_DURATION: float = 30.0       # Maximum audio duration in seconds
    MIN_TEXT_LENGTH: int = 5         # Minimum text length in characters
    MAX_SAMPLES_PER_SPEAKER: int = 20  # Limit samples per speaker for diversity
    TARGET_SAMPLE_RATE: int = 16000  # Qwen3-ASR requires 16kHz


class ScenarioDistribution:
    """Target distribution for different recording scenarios"""
    CONVERSATIONAL: float = 0.40  # 40% conversational
    EXTEMPORE: float = 0.30       # 30% extempore (spontaneous)
    READ: float = 0.30            # 30% read speech


# =============================================================================
# Filtering Functions
# =============================================================================

def get_text(sample: Dict[str, Any]) -> Optional[str]:
    """
    Extract best available text from sample.
    
    Priority: normalized > text > verbatim
    
    Rationale:
    - 'normalized': Cleaner, better for ASR training (numbers normalized, 
      disfluencies removed)
    - 'text': General transcription
    - 'verbatim': Raw transcription with all disfluencies
    """
    text = sample.get('normalized') or sample.get('text') or sample.get('verbatim')
    if text:
        return text.strip()
    return None


def is_valid_sample(sample: Dict[str, Any], config: FilterConfig) -> bool:
    """
    Check if sample passes quality filters.
    
    Filters:
    1. Duration within acceptable range (3-30 seconds)
    2. Has non-empty text of minimum length
    """
    # Duration filter
    duration = sample.get('duration', 0)
    if duration < config.MIN_DURATION or duration > config.MAX_DURATION:
        return False
    
    # Text quality filter
    text = get_text(sample)
    if not text or len(text) < config.MIN_TEXT_LENGTH:
        return False
    
    return True


def get_scenario_category(scenario: str) -> str:
    """
    Normalize scenario names to categories.
    
    IndicVoices has scenarios like:
    - Read speech: 'read', 'reading', etc.
    - Extempore: 'extempore', 'spontaneous', etc.
    - Conversational: 'conversation', 'dialogue', etc.
    """
    if not scenario:
        return 'unknown'
    
    scenario_lower = scenario.lower()
    
    if any(x in scenario_lower for x in ['read', 'script']):
        return 'read'
    elif any(x in scenario_lower for x in ['conver', 'dialog', 'chat']):
        return 'conversational'
    elif any(x in scenario_lower for x in ['extemp', 'spont', 'free']):
        return 'extempore'
    else:
        return 'extempore'  # Default to extempore for unknown


# =============================================================================
# Sampling Strategy
# =============================================================================

class StratifiedSampler:
    """
    Stratified sampler to ensure diversity in the collected dataset.
    
    Maintains balance across:
    - Speakers (limit per speaker)
    - Scenarios (target distribution)
    - Gender (approximate balance)
    """
    
    def __init__(
        self, 
        target_seconds: float,
        config: FilterConfig,
        scenario_dist: ScenarioDistribution
    ):
        self.target_seconds = target_seconds
        self.config = config
        self.scenario_dist = scenario_dist
        
        # Tracking state
        self.collected_samples: List[Dict[str, Any]] = []
        self.total_duration: float = 0.0
        self.speaker_counts: Dict[str, int] = defaultdict(int)
        self.scenario_duration: Dict[str, float] = defaultdict(float)
        self.gender_duration: Dict[str, float] = defaultdict(float)
        
        # Calculate target durations per scenario
        self.scenario_targets = {
            'conversational': target_seconds * scenario_dist.CONVERSATIONAL,
            'extempore': target_seconds * scenario_dist.EXTEMPORE,
            'read': target_seconds * scenario_dist.READ,
        }
    
    def should_include(self, sample: Dict[str, Any]) -> bool:
        """Decide whether to include this sample based on stratification rules."""
        
        # Check if we've reached overall target
        if self.total_duration >= self.target_seconds:
            return False
        
        # Check speaker limit
        speaker_id = sample.get('speaker_id', 'unknown')
        if self.speaker_counts[speaker_id] >= self.config.MAX_SAMPLES_PER_SPEAKER:
            return False
        
        # Check scenario distribution
        scenario = get_scenario_category(sample.get('scenario', ''))
        duration = sample.get('duration', 0)
        
        # Allow if this scenario is under target, or if we're under 80% total
        scenario_target = self.scenario_targets.get(scenario, self.target_seconds * 0.1)
        if self.scenario_duration[scenario] >= scenario_target * 1.2:  # 20% overflow allowed
            # Only reject if we have enough total samples
            if self.total_duration > self.target_seconds * 0.5:
                return False
        
        return True
    
    def add_sample(self, sample: Dict[str, Any]) -> None:
        """Add sample to collection and update tracking."""
        self.collected_samples.append(sample)
        
        duration = sample.get('duration', 0)
        self.total_duration += duration
        
        speaker_id = sample.get('speaker_id', 'unknown')
        self.speaker_counts[speaker_id] += 1
        
        scenario = get_scenario_category(sample.get('scenario', ''))
        self.scenario_duration[scenario] += duration
        
        gender = sample.get('gender', 'unknown')
        self.gender_duration[gender] += duration
    
    def is_complete(self) -> bool:
        """Check if we've collected enough data."""
        return self.total_duration >= self.target_seconds
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get collection statistics."""
        return {
            'total_samples': len(self.collected_samples),
            'total_duration_seconds': self.total_duration,
            'total_duration_hours': self.total_duration / 3600,
            'unique_speakers': len(self.speaker_counts),
            'scenario_distribution': dict(self.scenario_duration),
            'gender_distribution': dict(self.gender_duration),
            'avg_duration_per_sample': self.total_duration / max(len(self.collected_samples), 1),
        }


def collect_samples(
    dataset_iterator: Iterator,
    target_hours: float,
    config: FilterConfig,
    scenario_dist: ScenarioDistribution,
    max_iterations: int = 500000  # Safety limit
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect samples from streaming dataset with stratified sampling.
    
    Args:
        dataset_iterator: Streaming dataset iterator
        target_hours: Target audio duration in hours
        config: Filtering configuration
        scenario_dist: Target scenario distribution
        max_iterations: Maximum samples to iterate through
    
    Returns:
        Tuple of (collected_samples, statistics)
    """
    target_seconds = target_hours * 3600
    sampler = StratifiedSampler(target_seconds, config, scenario_dist)
    
    logger.info(f"Starting collection. Target: {target_hours:.2f} hours ({target_seconds:.0f} seconds)")
    
    filtered_count = 0
    skipped_by_strategy = 0
    
    with tqdm(total=int(target_seconds), unit='sec', desc='Collecting audio') as pbar:
        for i, sample in enumerate(dataset_iterator):
            if i >= max_iterations:
                logger.warning(f"Reached max iterations ({max_iterations})")
                break
            
            # Apply quality filters
            if not is_valid_sample(sample, config):
                filtered_count += 1
                continue
            
            # Apply stratification strategy
            if not sampler.should_include(sample):
                skipped_by_strategy += 1
                continue
            
            # Add sample
            prev_duration = sampler.total_duration
            sampler.add_sample(sample)
            pbar.update(sample.get('duration', 0))
            
            # Check if complete
            if sampler.is_complete():
                logger.info(f"Target reached after {i+1} iterations")
                break
    
    stats = sampler.get_statistics()
    stats['filtered_count'] = filtered_count
    stats['skipped_by_strategy'] = skipped_by_strategy
    
    return sampler.collected_samples, stats


# =============================================================================
# Audio Processing & Export
# =============================================================================

def resample_audio(audio_array: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample audio to target sample rate."""
    if orig_sr == target_sr:
        return audio_array
    return librosa.resample(audio_array, orig_sr=orig_sr, target_sr=target_sr)


def export_to_qwen3_format(
    samples: List[Dict[str, Any]],
    output_dir: Path,
    language: str = "Hindi"
) -> Path:
    """
    Export samples to Qwen3-ASR training format.
    
    Format:
    - Audio: 16kHz mono WAV files
    - Manifest: JSONL with {"audio": "path", "text": "language Hindi<asr_text>..."}
    
    Args:
        samples: List of collected samples
        output_dir: Output directory
        language: Language name for the prefix
    
    Returns:
        Path to the manifest file
    """
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_entries = []
    
    logger.info(f"Exporting {len(samples)} samples to {output_dir}")
    
    for idx, sample in enumerate(tqdm(samples, desc="Processing audio")):
        try:
            # Get text
            text = get_text(sample)
            if not text:
                continue
            
            # Get audio data
            audio_data = sample.get('audio_filepath') or sample.get('audio')
            if audio_data is None:
                logger.warning(f"Sample {idx} has no audio data")
                continue
            
            # Handle different audio data formats
            # torchcodec AudioDecoder has get_all_samples() method
            if hasattr(audio_data, 'get_all_samples'):
                # torchcodec AudioDecoder object
                audio_samples = audio_data.get_all_samples()
                # AudioSamples has .data (tensor) and .sample_rate
                audio_tensor = audio_samples.data
                sampling_rate = audio_samples.sample_rate
                # Convert tensor to numpy - handle potential channel dimension
                if hasattr(audio_tensor, 'numpy'):
                    audio_array = audio_tensor.numpy()
                else:
                    audio_array = np.array(audio_tensor)
                # Squeeze channel dimension if present (shape: [channels, samples] -> [samples])
                if len(audio_array.shape) > 1:
                    audio_array = audio_array.squeeze()
            elif isinstance(audio_data, dict):
                # Standard HF datasets dict format
                audio_array = np.array(audio_data['array'])
                sampling_rate = audio_data['sampling_rate']
            elif hasattr(audio_data, 'array') and hasattr(audio_data, 'sampling_rate'):
                # Direct attribute access
                audio_array = np.array(audio_data.array)
                sampling_rate = audio_data.sampling_rate
            else:
                logger.warning(f"Sample {idx} has unexpected audio format: {type(audio_data)}")
                continue
            
            # Ensure mono
            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=1)
            
            # Ensure float32
            if audio_array.dtype != np.float32:
                audio_array = audio_array.astype(np.float32)
            
            # Resample to 16kHz
            if sampling_rate != 16000:
                audio_array = resample_audio(audio_array, sampling_rate, 16000)
            
            # Save audio file
            audio_filename = f"hindi_{idx:06d}.wav"
            audio_path = audio_dir / audio_filename
            sf.write(str(audio_path), audio_array, 16000)
            
            # Create manifest entry (Qwen3-ASR format)
            manifest_entries.append({
                "audio": str(audio_path.absolute()),
                "text": f"language {language}<asr_text>{text}"
            })
            
        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            continue
    
    # Write manifest
    manifest_path = output_dir / "train.jsonl"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    logger.info(f"Manifest written to {manifest_path}")
    logger.info(f"Successfully exported {len(manifest_entries)} samples")
    
    return manifest_path


def validate_export(manifest_path: Path) -> Dict[str, Any]:
    """
    Validate the exported dataset.
    
    Checks:
    - All audio files exist and are readable
    - Audio is 16kHz
    - Text format is correct
    """
    total_duration = 0.0
    total_samples = 0
    errors = []
    
    with open(manifest_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                entry = json.loads(line)
                audio_path = entry['audio']
                text = entry['text']
                
                # Check audio file
                if not os.path.exists(audio_path):
                    errors.append(f"Line {line_num}: Audio file not found: {audio_path}")
                    continue
                
                # Get audio info
                info = sf.info(audio_path)
                if info.samplerate != 16000:
                    errors.append(f"Line {line_num}: Wrong sample rate: {info.samplerate}")
                
                total_duration += info.duration
                total_samples += 1
                
                # Check text format
                if not text.startswith("language ") or "<asr_text>" not in text:
                    errors.append(f"Line {line_num}: Invalid text format")
                    
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: JSON parse error: {e}")
            except Exception as e:
                errors.append(f"Line {line_num}: Error: {e}")
    
    return {
        'valid': len(errors) == 0,
        'total_samples': total_samples,
        'total_duration_seconds': total_duration,
        'total_duration_hours': total_duration / 3600,
        'errors': errors[:10],  # First 10 errors
        'error_count': len(errors),
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Prepare IndicVoices Hindi dataset for Qwen3-ASR finetuning'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default='./data/hindi',
        help='Output directory for processed data'
    )
    parser.add_argument(
        '--target_hours', 
        type=float, 
        default=2.0,
        help='Target audio duration in hours'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='train',
        choices=['train', 'valid'],
        help='Dataset split to use'
    )
    parser.add_argument(
        '--min_duration',
        type=float,
        default=3.0,
        help='Minimum audio duration in seconds'
    )
    parser.add_argument(
        '--max_duration',
        type=float,
        default=30.0,
        help='Maximum audio duration in seconds'
    )
    parser.add_argument(
        '--max_per_speaker',
        type=int,
        default=20,
        help='Maximum samples per speaker'
    )
    parser.add_argument(
        '--conversational_ratio',
        type=float,
        default=0.40,
        help='Target ratio for conversational samples'
    )
    
    args = parser.parse_args()
    
    # Setup configuration
    config = FilterConfig()
    config.MIN_DURATION = args.min_duration
    config.MAX_DURATION = args.max_duration
    config.MAX_SAMPLES_PER_SPEAKER = args.max_per_speaker
    
    scenario_dist = ScenarioDistribution()
    scenario_dist.CONVERSATIONAL = args.conversational_ratio
    remaining = 1.0 - args.conversational_ratio
    scenario_dist.EXTEMPORE = remaining * 0.5
    scenario_dist.READ = remaining * 0.5
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset (streaming)
    logger.info(f"Loading IndicVoices Hindi dataset (split={args.split}, streaming=True)")
    
    try:
        from datasets import Audio
        dataset = load_dataset(
            "ai4bharat/IndicVoices",
            "hindi",
            split=args.split,
            streaming=True
        )
        # Cast audio to use soundfile decoder instead of torchcodec (avoids compatibility issues)
        dataset = dataset.cast_column("audio", Audio(decode=True))
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.info("You may need to authenticate with HuggingFace: huggingface-cli login")
        return
    
    # Collect samples
    logger.info("Collecting samples with stratified sampling...")
    samples, stats = collect_samples(
        iter(dataset),
        target_hours=args.target_hours,
        config=config,
        scenario_dist=scenario_dist
    )
    
    # Print collection statistics
    logger.info("\n" + "="*60)
    logger.info("COLLECTION STATISTICS")
    logger.info("="*60)
    for key, value in stats.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.2f}")
        elif isinstance(value, dict):
            logger.info(f"  {key}:")
            for k, v in value.items():
                if isinstance(v, float):
                    logger.info(f"    {k}: {v:.2f}s ({v/3600:.3f}h)")
                else:
                    logger.info(f"    {k}: {v}")
        else:
            logger.info(f"  {key}: {value}")
    
    if not samples:
        logger.error("No samples collected!")
        return
    
    # Export to Qwen3-ASR format
    logger.info("\nExporting to Qwen3-ASR format...")
    manifest_path = export_to_qwen3_format(samples, output_dir)
    
    # Validate export
    logger.info("\nValidating exported data...")
    validation = validate_export(manifest_path)
    
    logger.info("\n" + "="*60)
    logger.info("VALIDATION RESULTS")
    logger.info("="*60)
    logger.info(f"  Valid: {validation['valid']}")
    logger.info(f"  Total samples: {validation['total_samples']}")
    logger.info(f"  Total duration: {validation['total_duration_hours']:.2f} hours")
    if validation['errors']:
        logger.warning(f"  Errors ({validation['error_count']}):")
        for err in validation['errors']:
            logger.warning(f"    {err}")
    
    # Save statistics
    stats_path = output_dir / "statistics.json"
    with open(stats_path, 'w') as f:
        json.dump({
            'collection': stats,
            'validation': validation,
            'config': {
                'target_hours': args.target_hours,
                'min_duration': args.min_duration,
                'max_duration': args.max_duration,
                'max_per_speaker': args.max_per_speaker,
                'conversational_ratio': args.conversational_ratio,
            }
        }, f, indent=2, default=str)
    
    logger.info(f"\nStatistics saved to {stats_path}")
    logger.info(f"\nDone! Dataset ready at: {output_dir}")
    logger.info(f"Manifest file: {manifest_path}")


if __name__ == "__main__":
    main()
