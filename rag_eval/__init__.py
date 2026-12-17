"""rag-eval-harness: offline RAG evaluation with regression checks."""
from .dataset import EvalRecord, load_dataset
from .runner import compare_runs, evaluate

__all__ = ["EvalRecord", "load_dataset", "evaluate", "compare_runs"]
__version__ = "0.1.0"
