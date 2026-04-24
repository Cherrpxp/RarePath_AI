"""
RarePath AI Backend Package
"""

__version__ = "0.1.0"
__author__ = "RarePath AI Team"

from .fetch_data import (
    OrphanetDataFetcher,
    DrugBankDataFetcher,
    UniProtDataFetcher
)

__all__ = [
    'OrphanetDataFetcher',
    'DrugBankDataFetcher',
    'UniProtDataFetcher'
]
