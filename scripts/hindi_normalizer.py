#!/usr/bin/env python3
"""
Hindi text normalizer for fair ASR comparison.

This module provides a shared text normalization function that:
1. Applies Unicode normalization (NFC for Devanagari)
2. Removes punctuation
3. Normalizes whitespace
4. Optionally handles numbers

All models (Qwen3-ASR, Whisper) use this same normalizer
to ensure fair WER/CER comparison.

Based on HuggingFace Audio Course recommendations:
https://huggingface.co/learn/audio-course/en/chapter5/evaluation

Usage:
    from hindi_normalizer import normalize_hindi

    normalized_ref = normalize_hindi(reference_text)
    normalized_hyp = normalize_hindi(hypothesis_text)

For Whisper-style normalization (recommended for comparison with published results):
    from hindi_normalizer import get_whisper_normalizer

    normalizer = get_whisper_normalizer()
    normalized = normalizer(text)
"""

import re
import unicodedata
from typing import Optional

# Try to import whisper_normalizer for Whisper-style normalization
# This is recommended for fair comparison with Whisper benchmarks
try:
    from whisper_normalizer.basic import BasicTextNormalizer
    HAS_WHISPER_NORMALIZER = True
except ImportError:
    HAS_WHISPER_NORMALIZER = False

# Try to import indic-nlp-library for advanced Indic normalization
try:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    HAS_INDIC_NLP = True
except ImportError:
    HAS_INDIC_NLP = False


# Hindi/Devanagari punctuation and special characters to remove
HINDI_PUNCTUATION = (
    # Standard punctuation
    '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    # Devanagari punctuation
    '।॥॰'
    # Arabic-Indic numerals (optional, controlled by remove_numbers)
    # '०१२३४५६७८९'
)

# Regex for multiple spaces
MULTI_SPACE_RE = re.compile(r'\s+')


class HindiNormalizer:
    """
    Hindi text normalizer for ASR evaluation.

    Provides consistent text normalization across different ASR models.
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        remove_numbers: bool = False,
        unicode_normalize: bool = True,
        use_indic_nlp: bool = True,
    ):
        """
        Initialize Hindi normalizer.

        Args:
            lowercase: Convert to lowercase (primarily for any English mixed in)
            remove_punctuation: Remove punctuation marks
            remove_numbers: Remove numeric characters
            unicode_normalize: Apply Unicode NFC normalization
            use_indic_nlp: Use indic-nlp-library for additional normalization
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.unicode_normalize = unicode_normalize
        self.use_indic_nlp = use_indic_nlp and HAS_INDIC_NLP

        # Initialize Indic normalizer if available
        self._indic_normalizer = None
        if self.use_indic_nlp:
            try:
                factory = IndicNormalizerFactory()
                self._indic_normalizer = factory.get_normalizer("hi")
            except Exception:
                self._indic_normalizer = None

        # Build punctuation translation table
        self._punct_table = str.maketrans('', '', HINDI_PUNCTUATION)

        # Number patterns
        self._number_pattern = re.compile(r'[0-9०१२३४५६७८९]+')

    def __call__(self, text: str) -> str:
        """Normalize text."""
        return self.normalize(text)

    def normalize(self, text: str) -> str:
        """
        Normalize Hindi/Devanagari text for ASR evaluation.

        Steps:
        1. Unicode normalization (NFC)
        2. Indic-specific normalization (if available)
        3. Lowercase (for mixed English text)
        4. Remove punctuation
        5. Remove numbers (optional)
        6. Normalize whitespace

        Args:
            text: Input text to normalize

        Returns:
            Normalized text
        """
        if not text:
            return ""

        # Step 1: Unicode normalization (NFC is standard for Devanagari)
        if self.unicode_normalize:
            text = unicodedata.normalize("NFC", text)

        # Step 2: Indic-specific normalization
        if self._indic_normalizer is not None:
            try:
                text = self._indic_normalizer.normalize(text)
            except Exception:
                pass  # Fall back to basic normalization

        # Step 3: Lowercase (mainly affects English mixed in)
        if self.lowercase:
            text = text.lower()

        # Step 4: Remove punctuation
        if self.remove_punctuation:
            text = text.translate(self._punct_table)

        # Step 5: Remove numbers
        if self.remove_numbers:
            text = self._number_pattern.sub('', text)

        # Step 6: Normalize whitespace
        text = MULTI_SPACE_RE.sub(' ', text)
        text = text.strip()

        return text


# Default normalizer instance
_default_normalizer: Optional[HindiNormalizer] = None


def get_normalizer(
    lowercase: bool = True,
    remove_punctuation: bool = True,
    remove_numbers: bool = False,
) -> HindiNormalizer:
    """
    Get a Hindi normalizer instance.

    Args:
        lowercase: Convert to lowercase
        remove_punctuation: Remove punctuation marks
        remove_numbers: Remove numeric characters

    Returns:
        HindiNormalizer instance
    """
    return HindiNormalizer(
        lowercase=lowercase,
        remove_punctuation=remove_punctuation,
        remove_numbers=remove_numbers,
    )


def normalize_hindi(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    remove_numbers: bool = False,
) -> str:
    """
    Normalize Hindi text for ASR evaluation.

    This is the main entry point for text normalization.
    Uses a cached default normalizer for efficiency.

    Args:
        text: Input text to normalize
        lowercase: Convert to lowercase
        remove_punctuation: Remove punctuation marks
        remove_numbers: Remove numeric characters

    Returns:
        Normalized text
    """
    global _default_normalizer

    # Use default normalizer if parameters match defaults
    if lowercase and remove_punctuation and not remove_numbers:
        if _default_normalizer is None:
            _default_normalizer = HindiNormalizer()
        return _default_normalizer.normalize(text)

    # Create custom normalizer for non-default parameters
    normalizer = HindiNormalizer(
        lowercase=lowercase,
        remove_punctuation=remove_punctuation,
        remove_numbers=remove_numbers,
    )
    return normalizer.normalize(text)


def normalize_for_wer(reference: str, hypothesis: str) -> tuple:
    """
    Normalize both reference and hypothesis for WER calculation.

    Args:
        reference: Reference transcription
        hypothesis: Model prediction

    Returns:
        Tuple of (normalized_reference, normalized_hypothesis)
    """
    normalizer = get_normalizer()
    return normalizer(reference), normalizer(hypothesis)


# For jiwer compatibility
class JiwerHindiNormalizer:
    """
    Wrapper for use with jiwer's Compose.

    Example:
        from jiwer import Compose
        transform = Compose([JiwerHindiNormalizer()])
        wer(refs, hyps, truth_transform=transform, hypothesis_transform=transform)
    """

    def __init__(self, **kwargs):
        self._normalizer = HindiNormalizer(**kwargs)

    def __call__(self, text: str) -> str:
        return self._normalizer(text)


def get_whisper_normalizer():
    """
    Get Whisper's BasicTextNormalizer for comparison with published Whisper results.

    This is the normalizer used in the official Whisper benchmarks.
    Use this when comparing against published Whisper WER numbers.

    Returns:
        BasicTextNormalizer if available, otherwise HindiNormalizer
    """
    if HAS_WHISPER_NORMALIZER:
        return BasicTextNormalizer()
    else:
        # Fall back to our Hindi normalizer
        return HindiNormalizer()


def filter_empty_references(references: list, predictions: list) -> tuple:
    """
    Filter out samples where the normalized reference is empty.

    As recommended in the HuggingFace Audio Course, samples with empty
    references after normalization should be excluded from WER calculation.

    Args:
        references: List of reference transcriptions
        predictions: List of model predictions

    Returns:
        Tuple of (filtered_references, filtered_predictions)
    """
    filtered_refs = []
    filtered_preds = []

    for ref, pred in zip(references, predictions):
        if len(ref.strip()) > 0:
            filtered_refs.append(ref)
            filtered_preds.append(pred)

    return filtered_refs, filtered_preds


if __name__ == "__main__":
    # Test the normalizer
    test_cases = [
        "नमस्ते, आप कैसे हैं?",
        "मेरा नाम राहुल है।",
        "भारत में 28 राज्य हैं।",
        "Hello, यह एक Mixed text है!",
        "   extra   spaces   here   ",
        "१२३ संख्या ४५६",
    ]

    print("Hindi Normalizer Test")
    print("=" * 60)
    print(f"HAS_INDIC_NLP: {HAS_INDIC_NLP}")
    print(f"HAS_WHISPER_NORMALIZER: {HAS_WHISPER_NORMALIZER}")
    print("=" * 60)

    print("\n--- Hindi Normalizer ---")
    normalizer = get_normalizer()
    for text in test_cases:
        normalized = normalizer(text)
        print(f"Input:  '{text}'")
        print(f"Output: '{normalized}'")
        print("-" * 40)

    if HAS_WHISPER_NORMALIZER:
        print("\n--- Whisper Normalizer ---")
        whisper_norm = get_whisper_normalizer()
        for text in test_cases:
            normalized = whisper_norm(text)
            print(f"Input:  '{text}'")
            print(f"Output: '{normalized}'")
            print("-" * 40)
