"""Российский набор; конкретные версии протоколов закреплены в YAML-формах."""

from .scales import (
    calculate_epds,
    score_epds_response_positions,
)

__all__ = ['calculate_epds', 'score_epds_response_positions']
