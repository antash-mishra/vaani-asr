#!/usr/bin/env python3
"""
Add Hindi punctuation to ASR training data using GPT.
Processes JSONL files and adds appropriate punctuation marks (। , ? !) to text.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI


def extract_asr_text(text: str) -> str:
    """Extract the text after <asr_text> tag."""
    match = re.search(r'<asr_text>\s*(.*?)\s*$', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def add_punctuation_with_gpt(client: OpenAI, text: str, model: str = "gpt-4o-mini") -> str:
    """Use GPT to add Hindi punctuation to text."""
    prompt = f"""Add appropriate Hindi punctuation (। , ? !) to this text.
Return ONLY the punctuated text, nothing else: {text}"""

    # Newer models (gpt-5.x, o1, etc.) use max_completion_tokens
    # Older models use max_tokens
    token_limit = len(text) * 2 + 100

    if model.startswith("gpt-5") or model.startswith("o1") or model.startswith("o3"):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_completion_tokens=token_limit
        )
    else:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=token_limit
        )

    return response.choices[0].message.content.strip()


def process_jsonl(input_path: str, output_path: str, model: str = "gpt-4o-mini",
                  batch_size: int = 1, dry_run: bool = False):
    """Process a JSONL file and add punctuation to all entries."""

    client = None if dry_run else OpenAI()

    # Read all lines
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    processed_entries = []
    errors = []

    print(f"Processing {len(lines)} entries from {input_path}")

    for i, line in enumerate(tqdm(lines, desc="Adding punctuation")):
        try:
            entry = json.loads(line.strip())

            # Handle two formats:
            # Format 1: {"audio": "...", "text": "language Hindi<asr_text>..."}
            # Format 2: {"messages": [{"role": "assistant", "content": "..."}]}

            if 'text' in entry:
                # Format 1: Direct text field
                content = entry.get('text', '')
                asr_text = extract_asr_text(content)

                if asr_text and not dry_run:
                    punctuated_text = add_punctuation_with_gpt(client, asr_text, model)
                    new_content = content.replace(asr_text, punctuated_text)
                    entry['text'] = new_content
                elif dry_run:
                    print(f"\n[{i}] Original: {asr_text}")

            elif 'messages' in entry:
                # Format 2: Messages array
                messages = entry.get('messages', [])

                for msg in messages:
                    if msg.get('role') == 'assistant':
                        content = msg.get('content', '')
                        asr_text = extract_asr_text(content)

                        if asr_text and not dry_run:
                            punctuated_text = add_punctuation_with_gpt(client, asr_text, model)
                            new_content = content.replace(asr_text, punctuated_text)
                            msg['content'] = new_content
                        elif dry_run:
                            print(f"\n[{i}] Original: {asr_text}")

            processed_entries.append(entry)

        except Exception as e:
            errors.append((i, str(e)))
            print(f"\nError processing line {i}: {e}")
            # Keep original entry on error
            try:
                processed_entries.append(json.loads(line.strip()))
            except:
                pass

    if not dry_run:
        # Write output
        with open(output_path, 'w', encoding='utf-8') as f:
            for entry in processed_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

        print(f"\nProcessed {len(processed_entries)} entries")
        print(f"Saved to {output_path}")

        if errors:
            print(f"\nEncountered {len(errors)} errors:")
            for idx, err in errors[:5]:
                print(f"  Line {idx}: {err}")
    else:
        print(f"\n[Dry run] Would process {len(lines)} entries")

    return len(processed_entries), len(errors)


def verify_samples(file_path: str, num_samples: int = 5):
    """Print sample entries for verification."""
    print(f"\n=== Sample entries from {file_path} ===\n")

    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break

            entry = json.loads(line.strip())

            # Handle both formats
            if 'text' in entry:
                content = entry.get('text', '')
                asr_text = extract_asr_text(content)
                print(f"[{i+1}] {asr_text}")
                print()
            elif 'messages' in entry:
                messages = entry.get('messages', [])
                for msg in messages:
                    if msg.get('role') == 'assistant':
                        content = msg.get('content', '')
                        asr_text = extract_asr_text(content)
                        print(f"[{i+1}] {asr_text}")
                        print()


def main():
    parser = argparse.ArgumentParser(description='Add Hindi punctuation to ASR training data')
    parser.add_argument('--input', '-i', required=True, help='Input JSONL file')
    parser.add_argument('--output', '-o', required=True, help='Output JSONL file')
    parser.add_argument('--model', '-m', default='gpt-4o-mini',
                        help='OpenAI model to use (default: gpt-4o-mini)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be processed without making API calls')
    parser.add_argument('--verify', action='store_true',
                        help='Verify samples after processing')
    parser.add_argument('--verify-only', action='store_true',
                        help='Only verify existing output file')
    parser.add_argument('--samples', type=int, default=5,
                        help='Number of samples to show for verification')

    args = parser.parse_args()

    # Check for API key
    if not args.dry_run and not args.verify_only:
        if not os.environ.get('OPENAI_API_KEY'):
            print("Error: OPENAI_API_KEY environment variable not set")
            sys.exit(1)

    if args.verify_only:
        if not os.path.exists(args.output):
            print(f"Error: Output file {args.output} does not exist")
            sys.exit(1)
        verify_samples(args.output, args.samples)
        return

    # Check input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} does not exist")
        sys.exit(1)

    # Create output directory if needed
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Process the file
    processed, errors = process_jsonl(
        args.input,
        args.output,
        model=args.model,
        dry_run=args.dry_run
    )

    # Optionally verify
    if args.verify and not args.dry_run and os.path.exists(args.output):
        verify_samples(args.output, args.samples)


if __name__ == '__main__':
    main()
