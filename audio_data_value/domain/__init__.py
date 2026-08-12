"""Pure domain logic.

Nothing in this package performs I/O, imports torch/datasets/soundfile, or
touches a global random number generator. Every stochastic function takes an
explicitly derived seed (UPDATED_PROJECT_PLAN.md §5, §13).
"""
