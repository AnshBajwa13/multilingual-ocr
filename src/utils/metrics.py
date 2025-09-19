"""
Evaluation Metrics for Multilingual OCR
Evidence-based metrics following OCR research standards
"""

import torch
import numpy as np
from typing import List, Tuple, Dict
import editdistance
from collections import Counter
import logging

logger = logging.getLogger(__name__)

def calculate_accuracy(logits: torch.Tensor, targets: torch.Tensor, 
                      input_lengths: torch.Tensor, target_lengths: torch.Tensor,
                      blank_idx: int = 0) -> float:
    """
    Calculate character-level accuracy for CTC predictions
    
    Args:
        logits: Model predictions [B, T, num_classes] 
        targets: Ground truth sequences [B, S]
        input_lengths: Length of each input sequence [B]
        target_lengths: Length of each target sequence [B]
        blank_idx: Index of CTC blank token
        
    Returns:
        Average character-level accuracy
        
    Evidence: Character-level accuracy standard metric for OCR evaluation
    """
    batch_size = logits.size(0)
    total_correct = 0
    total_chars = 0
    
    # Convert logits to predictions
    predictions = torch.argmax(logits, dim=-1)  # [B, T]
    
    for i in range(batch_size):
        # Decode prediction using simple CTC decoding
        pred_seq = ctc_decode(predictions[i][:input_lengths[i]], blank_idx)
        
        # Get ground truth sequence
        target_seq = targets[i][:target_lengths[i]]
        
        # Calculate character-level accuracy
        min_len = min(len(pred_seq), len(target_seq))
        if min_len > 0:
            correct = sum(1 for j in range(min_len) if pred_seq[j] == target_seq[j])
            total_correct += correct
            total_chars += max(len(pred_seq), len(target_seq))
    
    return total_correct / max(total_chars, 1)

def calculate_word_accuracy(predictions: List[str], targets: List[str]) -> float:
    """
    Calculate word-level accuracy
    
    Args:
        predictions: List of predicted text strings
        targets: List of ground truth text strings
        
    Returns:
        Word-level accuracy
        
    Evidence: Word accuracy is standard OCR evaluation metric (ICDAR benchmarks)
    """
    if len(predictions) != len(targets):
        logger.warning(f"Prediction count ({len(predictions)}) != target count ({len(targets)})")
        return 0.0
    
    correct = sum(1 for pred, target in zip(predictions, targets) if pred.strip() == target.strip())
    return correct / len(targets)

def calculate_edit_distance(prediction: str, target: str) -> float:
    """
    Calculate normalized edit distance between prediction and target
    
    Args:
        prediction: Predicted text string
        target: Ground truth text string
        
    Returns:
        Normalized edit distance (0=perfect match, 1=completely different)
        
    Evidence: Edit distance widely used in OCR literature for error analysis
    """
    if len(target) == 0:
        return 1.0 if len(prediction) > 0 else 0.0
    
    edit_dist = editdistance.eval(prediction, target)
    normalized_dist = edit_dist / len(target)
    
    return min(normalized_dist, 1.0)

def calculate_bleu_score(predictions: List[str], targets: List[str]) -> float:
    """
    Calculate BLEU score for OCR evaluation
    
    Args:
        predictions: List of predicted text strings
        targets: List of ground truth text strings
        
    Returns:
        BLEU score (0-1, higher is better)
        
    Evidence: BLEU score adapted from machine translation, useful for sequence evaluation
    """
    if len(predictions) != len(targets):
        return 0.0
    
    # Simple BLEU-1 implementation
    total_precision = 0.0
    
    for pred, target in zip(predictions, targets):
        pred_words = pred.split()
        target_words = target.split()
        
        if len(pred_words) == 0:
            continue
            
        # Count matching words
        pred_counter = Counter(pred_words)
        target_counter = Counter(target_words)
        
        matches = sum((pred_counter & target_counter).values())
        precision = matches / len(pred_words)
        total_precision += precision
    
    return total_precision / len(predictions)

def calculate_sequence_accuracy(predictions: List[str], targets: List[str]) -> float:
    """
    Calculate exact sequence match accuracy
    
    Args:
        predictions: List of predicted text strings
        targets: List of ground truth text strings
        
    Returns:
        Sequence accuracy (fraction of exactly matching sequences)
        
    Evidence: Strict metric for evaluating complete sequence correctness
    """
    if len(predictions) != len(targets):
        return 0.0
    
    exact_matches = sum(1 for pred, target in zip(predictions, targets) 
                       if pred.strip() == target.strip())
    
    return exact_matches / len(targets)

def ctc_decode(predictions: torch.Tensor, blank_idx: int = 0) -> List[int]:
    """
    Simple CTC decoding (remove blanks and consecutive duplicates)
    
    Args:
        predictions: Sequence of predicted class indices [T]
        blank_idx: Index of CTC blank token
        
    Returns:
        Decoded sequence without blanks and duplicates
        
    Evidence: Standard CTC decoding algorithm
    """
    decoded = []
    prev_idx = None
    
    for pred_idx in predictions:
        pred_idx = pred_idx.item()
        
        # Skip blanks and consecutive duplicates
        if pred_idx != blank_idx and pred_idx != prev_idx:
            decoded.append(pred_idx)
        
        prev_idx = pred_idx
    
    return decoded

def calculate_language_specific_metrics(predictions: List[str], targets: List[str], 
                                      language: str) -> Dict[str, float]:
    """
    Calculate language-specific OCR metrics
    
    Args:
        predictions: Predicted text strings
        targets: Ground truth text strings  
        language: Language identifier ('english', 'hindi', 'punjabi')
        
    Returns:
        Dictionary of language-specific metrics
        
    Evidence: Different languages have different error patterns requiring specific metrics
    """
    metrics = {
        'word_accuracy': calculate_word_accuracy(predictions, targets),
        'character_accuracy': calculate_character_accuracy(predictions, targets),
        'edit_distance': np.mean([calculate_edit_distance(p, t) for p, t in zip(predictions, targets)]),
        'sequence_accuracy': calculate_sequence_accuracy(predictions, targets)
    }
    
    # Language-specific adjustments
    if language in ['hindi', 'punjabi']:
        # For Indic scripts, also calculate script-specific metrics
        metrics['conjunct_accuracy'] = calculate_conjunct_accuracy(predictions, targets, language)
        metrics['matra_accuracy'] = calculate_matra_accuracy(predictions, targets, language)
    
    return metrics

def calculate_character_accuracy(predictions: List[str], targets: List[str]) -> float:
    """
    Calculate character-level accuracy across all sequences
    
    Args:
        predictions: Predicted text strings
        targets: Ground truth text strings
        
    Returns:
        Character-level accuracy
    """
    total_correct = 0
    total_chars = 0
    
    for pred, target in zip(predictions, targets):
        min_len = min(len(pred), len(target))
        if min_len > 0:
            correct = sum(1 for i in range(min_len) if pred[i] == target[i])
            total_correct += correct
        total_chars += max(len(pred), len(target))
    
    return total_correct / max(total_chars, 1)

def calculate_conjunct_accuracy(predictions: List[str], targets: List[str], 
                               language: str) -> float:
    """
    Calculate accuracy specifically for conjunct characters in Indic scripts
    
    Args:
        predictions: Predicted text strings
        targets: Ground truth text strings
        language: Language identifier
        
    Returns:
        Conjunct character accuracy
        
    Evidence: Conjunct characters are challenging for Indic OCR, require specific evaluation
    """
    # Define conjunct patterns for different languages
    conjunct_patterns = {
        'hindi': ['क्ष', 'त्र', 'ज्ञ', 'श्र'],  # Common Hindi conjuncts
        'punjabi': ['ਤੱ', 'ਦੱ', 'ਪੱ']  # Common Punjabi conjuncts
    }
    
    if language not in conjunct_patterns:
        return 0.0
    
    patterns = conjunct_patterns[language]
    total_conjuncts = 0
    correct_conjuncts = 0
    
    for pred, target in zip(predictions, targets):
        for pattern in patterns:
            # Count occurrences in target
            target_count = target.count(pattern)
            pred_count = pred.count(pattern)
            
            total_conjuncts += target_count
            correct_conjuncts += min(target_count, pred_count)
    
    return correct_conjuncts / max(total_conjuncts, 1)

def calculate_matra_accuracy(predictions: List[str], targets: List[str], 
                            language: str) -> float:
    """
    Calculate accuracy for vowel marks (matras) in Indic scripts
    
    Args:
        predictions: Predicted text strings
        targets: Ground truth text strings
        language: Language identifier
        
    Returns:
        Matra accuracy
        
    Evidence: Matras are critical for Indic script accuracy, require specific evaluation
    """
    # Define matra characters for different languages
    matra_chars = {
        'hindi': ['ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'े', 'ै', 'ो', 'ौ', 'ं', 'ः'],
        'punjabi': ['ਾ', 'ਿ', 'ੀ', 'ੁ', 'ੂ', 'ੇ', 'ੈ', 'ੋ', 'ੌ', 'ੰ', 'ੱ']
    }
    
    if language not in matra_chars:
        return 0.0
    
    matras = set(matra_chars[language])
    total_matras = 0
    correct_matras = 0
    
    for pred, target in zip(predictions, targets):
        # Extract matra positions from target
        target_matras = [(i, char) for i, char in enumerate(target) if char in matras]
        
        for pos, matra in target_matras:
            total_matras += 1
            if pos < len(pred) and pred[pos] == matra:
                correct_matras += 1
    
    return correct_matras / max(total_matras, 1)

class OCRMetricsCalculator:
    """
    Comprehensive OCR metrics calculator with evidence-based evaluation
    
    Supports:
    - Character and word level accuracy
    - Edit distance analysis  
    - Language-specific metrics
    - Performance benchmarking
    
    Evidence: Implements standard OCR evaluation metrics from research literature
    """
    
    def __init__(self, languages: List[str] = ['english', 'hindi', 'punjabi']):
        self.languages = languages
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics"""
        self.predictions = []
        self.targets = []
        self.language_labels = []
    
    def add_batch(self, predictions: List[str], targets: List[str], 
                  languages: List[str] = None):
        """
        Add batch of predictions for evaluation
        
        Args:
            predictions: Batch of predicted text strings
            targets: Batch of ground truth text strings
            languages: Batch of language labels (optional)
        """
        self.predictions.extend(predictions)
        self.targets.extend(targets)
        
        if languages:
            self.language_labels.extend(languages)
        else:
            self.language_labels.extend(['unknown'] * len(predictions))
    
    def calculate_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        Calculate comprehensive OCR metrics
        
        Returns:
            Dictionary of metrics organized by overall and per-language
        """
        if len(self.predictions) == 0:
            return {}
        
        metrics = {
            'overall': self._calculate_overall_metrics(),
            'per_language': {}
        }
        
        # Calculate per-language metrics
        for lang in self.languages:
            lang_preds = [p for p, l in zip(self.predictions, self.language_labels) if l == lang]
            lang_targets = [t for t, l in zip(self.targets, self.language_labels) if l == lang]
            
            if len(lang_preds) > 0:
                metrics['per_language'][lang] = calculate_language_specific_metrics(
                    lang_preds, lang_targets, lang
                )
        
        return metrics
    
    def _calculate_overall_metrics(self) -> Dict[str, float]:
        """Calculate overall metrics across all languages"""
        return {
            'word_accuracy': calculate_word_accuracy(self.predictions, self.targets),
            'character_accuracy': calculate_character_accuracy(self.predictions, self.targets),
            'sequence_accuracy': calculate_sequence_accuracy(self.predictions, self.targets),
            'average_edit_distance': np.mean([
                calculate_edit_distance(p, t) for p, t in zip(self.predictions, self.targets)
            ]),
            'bleu_score': calculate_bleu_score(self.predictions, self.targets),
            'total_samples': len(self.predictions)
        }

def benchmark_against_baselines(our_predictions: List[str], targets: List[str],
                               baseline_predictions: Dict[str, List[str]]) -> Dict[str, Dict[str, float]]:
    """
    Benchmark our model against baseline systems (Tesseract, PaddleOCR, etc.)
    
    Args:
        our_predictions: Our model predictions
        targets: Ground truth text strings
        baseline_predictions: Dictionary mapping baseline names to their predictions
        
    Returns:
        Comparison metrics for each system
        
    Evidence: Systematic comparison against established baselines validates improvements
    """
    systems = {'our_model': our_predictions, **baseline_predictions}
    results = {}
    
    for system_name, predictions in systems.items():
        if len(predictions) != len(targets):
            logger.warning(f"Skipping {system_name}: prediction count mismatch")
            continue
            
        results[system_name] = {
            'word_accuracy': calculate_word_accuracy(predictions, targets),
            'character_accuracy': calculate_character_accuracy(predictions, targets),
            'edit_distance': np.mean([
                calculate_edit_distance(p, t) for p, t in zip(predictions, targets)
            ]),
            'inference_time_ms': 0.0,  # Would be measured during actual benchmarking
            'memory_usage_mb': 0.0     # Would be measured during actual benchmarking
        }
    
    # Calculate relative improvements
    if 'our_model' in results:
        our_metrics = results['our_model']
        for system_name, metrics in results.items():
            if system_name != 'our_model':
                improvement = {
                    'word_acc_improvement': our_metrics['word_accuracy'] - metrics['word_accuracy'],
                    'char_acc_improvement': our_metrics['character_accuracy'] - metrics['character_accuracy'],
                    'edit_dist_improvement': metrics['edit_distance'] - our_metrics['edit_distance']
                }
                results[f'{system_name}_vs_ours'] = improvement
    
    return results
