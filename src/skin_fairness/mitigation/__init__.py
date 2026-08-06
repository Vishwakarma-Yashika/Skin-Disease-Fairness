"""Bias-mitigation strategies applied during training.

Importing this package registers every implemented method, so
:func:`build_mitigator` can resolve whatever ``fairness.mitigation.method``
names.

The control arm is ``none``: a literal pass-through that computes the loss
exactly as the trainer did before this package existed. Every mitigated arm is
measured against it, and that comparison is only meaningful if the baseline is
unchanged - so ``none`` must stay a pass-through.

Currently registered:

======================  ====================================================
``none``                Unmitigated empirical risk minimisation
``reweight``            Static loss weights by (class, group) cell frequency
``resample``            Group-balanced sampling; the sampler does the work
``group_dro``           Minimise the worst group's loss (Sagawa et al., 2020)
``fair_mixup``          Cross-group path regulariser (Chuang & Mroueh, 2021)
======================  ====================================================

``adversarial`` and ``domain_independent`` change the model's architecture
rather than only its objective, and are implemented separately. Until then,
:func:`build_mitigator` refuses to run them rather than silently training an
unmitigated model under their name.
"""

from __future__ import annotations

from skin_fairness.mitigation.base import (
    MitigationError,
    MitigationOutput,
    Mitigator,
    cell_weight_table,
    elementwise_loss,
)
from skin_fairness.mitigation.fair_mixup import FairMixupMitigator
from skin_fairness.mitigation.group_dro import GroupDroMitigator
from skin_fairness.mitigation.registry import (
    build_mitigator,
    register_mitigator,
    registered_mitigators,
    unregister_mitigator,
)
from skin_fairness.mitigation.simple import (
    ErmMitigator,
    ResampleMitigator,
    ReweightMitigator,
)

__all__ = [
    "MitigationError",
    "MitigationOutput",
    "Mitigator",
    "cell_weight_table",
    "elementwise_loss",
    "build_mitigator",
    "register_mitigator",
    "registered_mitigators",
    "unregister_mitigator",
    "ErmMitigator",
    "ReweightMitigator",
    "ResampleMitigator",
    "GroupDroMitigator",
    "FairMixupMitigator",
]
