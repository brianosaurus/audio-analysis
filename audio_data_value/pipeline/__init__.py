"""Stage orchestration: prepare, perturb, train, eval, analyze.

Pipelines own resumption, quarantine policy, integrity verification, and
summary printing. They contain no numerical algorithms — those live in
`domain/`.
"""
