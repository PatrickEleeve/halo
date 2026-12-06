"""Wrapper entrypoint for Halo environmental GRPO.

Run in place of Halo's stock script so registration exists in the training
process before Ray actor construction:

    torchrun --nproc_per_node=N -m swarm_selforg.halo_env.train_env_grpo config.yaml
"""

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

import swarm_selforg.halo_env.register  # noqa: F401

with_distributed_teardown(main)()
