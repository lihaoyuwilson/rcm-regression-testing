"""One pipeline for every experiment in the project.

configs/experiments.yaml lists the runs; `python -m rcm.pipeline <stage>` builds
them. Every update uses one training path, every ranking uses one set of
methods (rcm.pipeline.methods) and one metrics function (rcm.pipeline.metrics).
"""
