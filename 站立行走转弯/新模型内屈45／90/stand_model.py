"""Load the URDF-DOG standing keyframe and open the native MuJoCo viewer."""

from pathlib import Path

import mujoco

MODEL_PATH = Path(__file__).with_name("URDF-DOG_stand_45_90.xml")
STAND_KEY = "stand_45_90"


def load_stand_spec() -> mujoco.MjSpec:
    # Pass mesh bytes through MuJoCo's virtual filesystem so the native
    # file loader does not need to resolve a Windows path with Chinese names.
    assets = {
        f"meshes_visual/{path.name}": path.read_bytes()
        for path in (MODEL_PATH.parent / "meshes_visual").glob("*.STL")
    }
    return mujoco.MjSpec.from_string(MODEL_PATH.read_text(encoding="utf-8"), assets=assets)


def make_stand_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = load_stand_spec().compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(STAND_KEY).id)
    mujoco.mj_forward(model, data)
    return model, data


if __name__ == "__main__":
    import mujoco.viewer

    model, data = make_stand_model()
    mujoco.viewer.launch(model, data)
