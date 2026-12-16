from pathlib import Path

from .config import HORIZON_CHECKPOINTS, SIMULATION_SEEDS, TIME_STEPS
from .experiment import run_dependency_analysis


if __name__ == "__main__":
    package_path = Path(__file__).resolve().parents[1]

    print(f"Running Oxford/INET dependency analysis from package: {package_path}")
    print(f"Simulation seeds: {list(SIMULATION_SEEDS)}")
    print(f"Timesteps per seed: {TIME_STEPS}")
    print(f"Horizon checkpoints: {HORIZON_CHECKPOINTS}")

    run_dependency_analysis()
