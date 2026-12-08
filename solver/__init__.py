"""Frequency-domain acoustic finite element assembly and field sampling."""

from .model import AcousticModel, eigenfrequencies, prepare

__all__ = ["AcousticModel", "eigenfrequencies", "prepare"]
