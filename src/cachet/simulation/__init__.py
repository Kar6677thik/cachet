"""Trace-driven simulation of a replica pool, for auto-tuning routing (M5).

It reuses the router's own domain objects (policies, scorers, prefix index), so a tuned
configuration is the configuration the real router runs. Only the replicas are modelled.
"""
