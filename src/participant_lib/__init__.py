"""Modules a participant process may import.

A coupling participant is the caller's own script, launched by openPASO's driver. Only
this directory is meant to be put on such a process's import path, so it holds
self-contained modules (standard library only) and nothing else of the product.
"""
