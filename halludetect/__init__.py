"""HalluDetect: execution-free static detection of hallucinated packages,
symbols and API signatures in LLM-generated Python code."""
from .engine import Engine, analyze_code
from .schema import AnalysisResult, Category, Finding, Severity

__version__ = "0.1.0"
__all__ = ["Engine", "analyze_code", "AnalysisResult", "Finding", "Category", "Severity"]
