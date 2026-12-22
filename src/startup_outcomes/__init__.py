"""Leakage-aware startup outcome prediction on public venture data.

The central rule: every feature for a company is built as of a cutoff date t,
from events dated strictly before t. Nothing dated on or after t is read.
"""

__version__ = "0.1.0"
