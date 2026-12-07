"""Load the 16DOG-URDF-2 X-stance standing keyframe and open the native MuJoCo viewer."""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco

MODEL_PATH = Path(__file__).with_name("16DOG-URDF-2_stand_x_40_62.xml")
STAND_KEY = "stand_x_40_62"


def load_stand_spec() -> mujoco.MjSpec:
    # Pass mesh bytes through MuJoCo's virtual filesystem so the native
    # file loader does not need to resolve a Windows path with Chinese names.
    assets = {
        f"meshes/{path.name}": path.read_bytes()
        for path in (MODEL_PATH.parent / "meshes").glob("*.STL")
    }
    return mujoco.MjSpec.from_string(MODEL_PATH.read_text(encoding="utf-8"), assets=assets)


def make_stand_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = load_stand_spec().compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(STAND_KEY).id)
    mujoco.mj_forward(model, data)
    return model, data


def main() -> None:
    parser = argparse.ArgumentParser(description="View or check 16DOG-URDF-2 stand_x_40_62 model.")
    parser.add_argument("--check", action="store_true", help="Compile model and print summary.")
    args = parser.parse_args()

    model, data = make_stand_model()
    if args.check:
        print(
            f"compiled: bodies={model.nbody} joints={model.njnt} nq={model.nq} "
            f"nv={model.nv} actuators={model.nu} mass={model.body_mass[1:].sum():.3f} kg "
            f"z0={data.qpos[2]:.6f} m"
        )
        return

    import mujoco.viewer

    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
