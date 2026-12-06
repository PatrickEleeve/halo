import pytest

halo = pytest.importorskip("halo", reason="Halo is not installed")

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment

import swarm_selforg.halo_env.register  # noqa: F401
from swarm_selforg.data.build_env_dataset import build_rows


@pytest.mark.halo
def test_halo_env_smoke():
    env = build_environment("swarm_selforg", EnvironmentConfig(environment_type="swarm_selforg").to_env_config())
    row = build_rows(families=["pipeline"], episodes_per_family=1, n_agents=4)[0]
    context = {key: row[key] for key in ("family", "seed", "gen_cfg_json", "focal_agent", "teammate_seed")}
    ids, _steps = env.reset([row["prompt"]], [context])
    step = env.step(ids, ["Action: wait"], [{}])[0]
    assert not step.done or step.trajectory.done
    assert step.trajectory.info["swarm"].world.tick == 1
