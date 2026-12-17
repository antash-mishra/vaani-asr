#!/usr/bin/env python3
"""
Quick test of the data preparation pipeline.
Collects just 30 seconds of data to verify everything works.
"""

import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prepare_indicvoices_hindi import (
    FilterConfig, ScenarioDistribution, 
    collect_samples, export_to_qwen3_format, validate_export,
    get_text, is_valid_sample
)
from datasets import load_dataset
from pathlib import Path
import shutil

def main():
    print("="*60)
    print("TESTING DATA PREPARATION PIPELINE")
    print("="*60)
    
    # Test configuration - just 30 seconds
    target_hours = 30 / 3600  # 30 seconds
    output_dir = Path("./data/hindi_test")
    
    # Clean up previous test
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Config
    config = FilterConfig()
    config.MIN_DURATION = 2.0  # Lower for testing
    config.MAX_DURATION = 30.0
    config.MAX_SAMPLES_PER_SPEAKER = 5
    
    scenario_dist = ScenarioDistribution()
    
    # Load dataset
    print("\n1. Loading dataset (streaming)...")
    dataset = load_dataset(
        "ai4bharat/IndicVoices",
        "hindi",
        split="train",
        streaming=True
    )
    
    # Test a few samples first
    print("\n2. Testing sample access...")
    sample_iter = iter(dataset)
    for i in range(3):
        sample = next(sample_iter)
        text = get_text(sample)
        duration = sample.get('duration', 0)
        scenario = sample.get('scenario', 'unknown')
        print(f"   Sample {i+1}: duration={duration:.2f}s, scenario={scenario}, text='{text[:30]}...'")
    
    # Reload dataset for collection
    dataset = load_dataset(
        "ai4bharat/IndicVoices",
        "hindi", 
        split="train",
        streaming=True
    )
    
    # Collect samples
    print(f"\n3. Collecting {target_hours*3600:.0f} seconds of audio...")
    samples, stats = collect_samples(
        iter(dataset),
        target_hours=target_hours,
        config=config,
        scenario_dist=scenario_dist,
        max_iterations=1000  # Limit for quick test
    )
    
    print(f"   Collected: {len(samples)} samples, {stats['total_duration_seconds']:.1f} seconds")
    
    if not samples:
        print("   ERROR: No samples collected!")
        return 1
    
    # Export
    print("\n4. Exporting to Qwen3-ASR format...")
    manifest_path = export_to_qwen3_format(samples, output_dir)
    
    # Validate
    print("\n5. Validating export...")
    validation = validate_export(manifest_path)
    
    print(f"\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"   Valid: {validation['valid']}")
    print(f"   Total samples: {validation['total_samples']}")
    print(f"   Total duration: {validation['total_duration_seconds']:.2f} seconds")
    
    if validation['errors']:
        print(f"   Errors: {validation['error_count']}")
        for err in validation['errors'][:5]:
            print(f"     - {err}")
    
    # Show sample of manifest
    print(f"\n6. Sample manifest entry:")
    with open(manifest_path, 'r') as f:
        import json
        entry = json.loads(f.readline())
        print(f"   audio: {entry['audio']}")
        print(f"   text: {entry['text'][:100]}...")
    
    print("\nTest completed successfully!" if validation['valid'] else "\nTest completed with errors!")
    return 0 if validation['valid'] else 1


if __name__ == "__main__":
    exit(main())
