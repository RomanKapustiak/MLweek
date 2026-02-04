
import sys
from pathlib import Path
from typing import Dict, List
from dataclasses import dataclass
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from core.utils import normalize_name, list_audio_files


def list_midi_files(folder: str) -> List[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(list(folder.glob("*.mid")) + list(folder.glob("*.midi")))


@dataclass
class EvalConfig:
    original_dir: str = ""
    comparison_dir: str = ""
    midi_original_dir: str = ""
    midi_comparison_dir: str = ""
    model_path: str = ""
    pairs_csv: str = ""
    approaches: List[str] = None

    def __post_init__(self):
        if self.approaches is None:
            self.approaches = ['fingerprint', 'spectral', 'chroma', 'clap']


@dataclass
class EvalResult:
    approach: str
    accuracy_top1: float
    accuracy_top3: float
    accuracy_top5: float
    mrr: float
    total: int
    correct: int
    details: List[Dict]


class ApproachEvaluator:

    def __init__(self, approach: str, model_path: str = None):
        self.approach = approach
        self.model_path = model_path
        self.comparator = self._create_comparator()

    def _create_comparator(self):
        if self.approach == 'fingerprint':
            from approaches.fingerprint import EmbeddingComparator
            return EmbeddingComparator(sr=22050)

        elif self.approach == 'spectral':
            from approaches.spectral import DTWComparator
            return DTWComparator(sr=16000, n_mels=20)

        elif self.approach == 'chroma':
            from approaches.chroma import BaselineDetector, BaselineConfig
            config = BaselineConfig(use_beat_sync=True, use_oti=True)
            return BaselineDetector(config)

        elif self.approach == 'cens':
            from approaches.cens import StemDetector, StemConfig
            config = StemConfig()
            return StemDetector(config)

        elif self.approach == 'ngram':
            from approaches.ngram import MidiNgramComparator
            return MidiNgramComparator(n_values=[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], use_sliding=True)

        elif self.approach == 'lstm':
            from approaches.lstm import TripletLSTMComparator
            return TripletLSTMComparator(model_path=self.model_path)

        elif self.approach == 'clap':
            from approaches.clap import ClapComparator, ClapConfig
            return ClapComparator(ClapConfig())

        else:
            raise ValueError(f"Unknown approach: {self.approach}")

    def get_similarity(self, audio1: str, audio2: str) -> float:
        try:
            result = self.comparator.compare(audio1, audio2)
            if isinstance(result, dict):
                return result.get('score', 0)
            else:
                return result.score
        except Exception:
            return 0.0

    def compute_embeddings(self, audio_files: List[Path]) -> Dict[str, np.ndarray]:
        if self.approach not in ['fingerprint', 'clap']:
            return {}

        embeddings = {}
        for path in tqdm(audio_files, desc=f"{self.approach} embeddings"):
            try:
                emb = self.comparator.extract_embedding(str(path))
                if emb is not None:
                    embeddings[path.name] = emb
            except:
                pass

        return embeddings


def load_ground_truth(csv_path: str) -> Dict[str, str]:
    df = pd.read_csv(csv_path)
    gt = {}
    for _, row in df.iterrows():
        comp = normalize_name(row['comp_title'])
        ori = normalize_name(row['ori_title'])
        gt[comp] = ori
    return gt


def evaluate_approach(
    approach: str,
    original_files: List[Path],
    comparison_files: List[Path],
    ground_truth: Dict[str, str],
    model_path: str = None,
) -> EvalResult:
    evaluator = ApproachEvaluator(approach, model_path=model_path)

    is_midi = approach in ['ngram', 'lstm']

    if is_midi:
        original_map = {normalize_name(f.stem): f for f in original_files}
    else:
        original_map = {normalize_name(f.name): f for f in original_files}

    if approach in ['fingerprint', 'clap']:
        all_files = original_files + comparison_files
        embeddings = evaluator.compute_embeddings(all_files)
    else:
        embeddings = {}

    results = []
    correct_top1 = 0
    correct_top3 = 0
    correct_top5 = 0
    mrr_sum = 0
    total = 0

    for comp_path in tqdm(comparison_files, desc=f"Evaluating {approach}"):
        comp_name = normalize_name(comp_path.stem if is_midi else comp_path.name)

        expected_ori = ground_truth.get(comp_name)
        if expected_ori is None:
            continue

        total += 1
        similarities = []

        if approach in ['fingerprint', 'clap'] and embeddings:
            comp_emb = embeddings.get(comp_path.name)
            if comp_emb is None:
                continue

            for ori_name, ori_path in original_map.items():
                ori_emb = embeddings.get(ori_path.name)
                if ori_emb is not None:
                    sim = float(np.dot(comp_emb, ori_emb))
                    similarities.append((ori_name, sim))
        else:
            for ori_name, ori_path in original_map.items():
                sim = evaluator.get_similarity(str(comp_path), str(ori_path))
                similarities.append((ori_name, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)

        if similarities:
            predicted = similarities[0][0]
            predicted_score = similarities[0][1]
        else:
            predicted = None
            predicted_score = 0

        is_correct = predicted == expected_ori
        top_k_names = [name for name, _ in similarities[:5]]
        in_top3 = expected_ori in top_k_names[:3]
        in_top5 = expected_ori in top_k_names[:5]

        rank = None
        for i, (name, _) in enumerate(similarities):
            if name == expected_ori:
                rank = i + 1
                break

        if is_correct:
            correct_top1 += 1
        if in_top3:
            correct_top3 += 1
        if in_top5:
            correct_top5 += 1
        if rank:
            mrr_sum += 1 / rank

        results.append({
            'comparison': comp_path.name,
            'expected': expected_ori,
            'predicted': predicted,
            'score': predicted_score,
            'correct': is_correct,
            'rank': rank,
            'top3': top_k_names[:3],
            'top5': top_k_names[:5],
        })

    accuracy_top1 = correct_top1 / total if total > 0 else 0
    accuracy_top3 = correct_top3 / total if total > 0 else 0
    accuracy_top5 = correct_top5 / total if total > 0 else 0
    mrr = mrr_sum / total if total > 0 else 0

    return EvalResult(
        approach=approach,
        accuracy_top1=accuracy_top1,
        accuracy_top3=accuracy_top3,
        accuracy_top5=accuracy_top5,
        mrr=mrr,
        total=total,
        correct=correct_top1,
        details=results,
    )


def run_evaluation(config: EvalConfig) -> Dict[str, EvalResult]:
    audio_original_files = list_audio_files(config.original_dir)
    audio_comparison_files = list_audio_files(config.comparison_dir)

    midi_original_files = list_midi_files(config.midi_original_dir) if config.midi_original_dir else []
    midi_comparison_files = list_midi_files(config.midi_comparison_dir) if config.midi_comparison_dir else []

    ground_truth = load_ground_truth(config.pairs_csv)

    midi_approaches = {'ngram', 'lstm'}
    results = {}

    for approach in config.approaches:
        if approach in midi_approaches:
            if not midi_original_files or not midi_comparison_files:
                print(f"[{approach}] Skipped: MIDI files not found")
                continue
            original_files = midi_original_files
            comparison_files = midi_comparison_files
        else:
            original_files = audio_original_files
            comparison_files = audio_comparison_files

        try:
            result = evaluate_approach(
                approach=approach,
                original_files=original_files,
                comparison_files=comparison_files,
                ground_truth=ground_truth,
                model_path=config.model_path,
            )
            results[approach] = result

        except Exception as e:
            print(f"[{approach}] Failed: {e}")

    print(f"\n{'Approach':<15} {'Top-1':<10} {'Top-3':<10} {'Top-5':<10} {'MRR':<10}")

    for approach, result in results.items():
        print(f"{approach:<15} {result.accuracy_top1:>8.2%}  {result.accuracy_top3:>8.2%}  "
              f"{result.accuracy_top5:>8.2%}  {result.mrr:>8.4f}")

    return results


def save_results(results: Dict[str, EvalResult], output_dir: str = "."):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    summary_rows = []
    for approach, result in results.items():
        summary_rows.append({
            'approach': approach,
            'top1_accuracy': result.accuracy_top1,
            'top3_accuracy': result.accuracy_top3,
            'top5_accuracy': result.accuracy_top5,
            'mrr': result.mrr,
            'total': result.total,
            'correct': result.correct,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "evaluation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    for approach, result in results.items():
        details_df = pd.DataFrame(result.details)
        details_path = output_dir / f"evaluation_{approach}_details.csv"
        details_df.to_csv(details_path, index=False)


if __name__ == "__main__":
    BASE_DIR = Path("/Users/ulanagusar/Desktop/ML_week-2026")
    SMP_DIR = BASE_DIR / "smp_dataset"

    config = EvalConfig(
        original_dir=str(SMP_DIR / "original"),
        comparison_dir=str(SMP_DIR / "comparison"),
        midi_original_dir='/Users/ulanagusar/Desktop/ML_week-2026/smp_dataset/midi_cache/original',
        midi_comparison_dir='/Users/ulanagusar/Desktop/ML_week-2026/smp_dataset/midi_cache/comparison',
        model_path='/Users/ulanagusar/Desktop/ML_week-2026/smp_dataset/best_model.pth',
        pairs_csv=str(SMP_DIR / "song_pairs.csv"),
        approaches=['fingerprint', 'spectral', 'chroma', 'cens', 'clap', 'ngram', 'lstm'],
    )

    for path_name, path_val in [
        ("original_dir", config.original_dir),
        ("comparison_dir", config.comparison_dir),
        ("midi_original_dir", config.midi_original_dir),
        ("midi_comparison_dir", config.midi_comparison_dir),
        ("model_path", config.model_path),
        ("pairs_csv", config.pairs_csv),
    ]:
        if path_val and not Path(path_val).exists():
            print(f"Warning: {path_name} not found: {path_val}")

    results = run_evaluation(config)
    save_results(results, str(BASE_DIR / "PlagiarismDetectionClean"))
