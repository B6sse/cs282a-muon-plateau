# Third-party code

This repository builds on the companion code of

> Nicolas Zucchet, Francesco D'Angelo, Andrew K. Lampinen, Stephanie C. Y. Chan.
> *The emergence of sparse attention: impact of data distribution and benefits of repetition.*
> NeurIPS 2025. arXiv:2505.17863.
> https://github.com/NicolasZucchet/The-emergence-of-sparse-attention

That repository has no license file; we use it for a university course project, cite it,
and have asked the authors for permission. The following files are theirs, with the
changes listed in README.md (section "What we changed"):

- `ar_ic_learning.py`, `sl_lr_learning.py`
- `conf/`, `data/`, `experiments/`, `exp_utils/utils.py`, `exp_utils/setup_exp.py`,
  `models/`, `figures/`, `sweeps/`

Everything under `optim/`, `tests/`, `grids/`, `scripts/`, `analysis/` and
`exp_utils/metrics_logger.py` is ours.
