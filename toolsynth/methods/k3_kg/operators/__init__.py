"""Operator stack for the KG-guided synthesis pipeline (Alg-1 / Alg-2).

Defines the pluggable client interfaces and their default OpenAI-compatible /
Jina-Reader / numpy implementations, plus the ``agent_*`` prompt wrappers that
every pipeline phase drives.
"""
