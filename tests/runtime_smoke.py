from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path


def load_plugin(comfy_root: Path):
    sys.path.insert(0, str(comfy_root))
    package_root = Path(__file__).resolve().parents[1]
    package_name = "h3_nested_latent_io_runtime_smoke"
    spec = importlib.util.spec_from_file_location(
        package_name,
        package_root / "__init__.py",
        submodule_search_locations=[str(package_root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not construct the plugin import spec.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: runtime_smoke.py COMFYUI_ROOT")

    comfy_root = Path(sys.argv[1]).resolve()
    plugin = load_plugin(comfy_root)

    import safetensors.torch
    import torch
    import comfy.nested_tensor
    import comfy.utils

    nodes = sys.modules[f"{plugin.__name__}.nodes"]
    # Deliberately use non-preset temporal lengths. The I/O layer preserves
    # actual tensor shapes and does not impose 5/10/15-second duration presets.
    video = torch.arange(1 * 24 * 13 * 2 * 4, dtype=torch.float32).reshape(1, 24, 13, 2, 4)
    audio = torch.arange(1 * 32 * 2 * 101, dtype=torch.float32).reshape(1, 32, 2, 101)
    latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}

    with tempfile.TemporaryDirectory() as temporary_directory:
        saver = plugin.NODE_CLASS_MAPPINGS["H3SaveNestedLatent"]()
        saver.output_dir = temporary_directory
        prefix = "project_alpha/shot_07/checkpoint"
        saver.save(latent, filename_prefix=prefix)
        saver.save(latent, filename_prefix=prefix)

        first_path = Path(temporary_directory) / "project_alpha" / "shot_07" / "checkpoint_00001_.latent"
        second_path = Path(temporary_directory) / "project_alpha" / "shot_07" / "checkpoint_00002_.latent"
        assert first_path.is_file()
        assert second_path.is_file()

        file_tensors = safetensors.torch.load_file(str(first_path), device="cpu")
        assert set(file_tensors) == {
            "latent_tensor",
            "latent_format_version_0",
            "latent_shape_0",
            "latent_shape_1",
        }

        loaded_video, loaded_audio = nodes._load_h3_streams(str(first_path))
        assert torch.equal(video, loaded_video)
        assert torch.equal(audio, loaded_audio)

    assert set(plugin.NODE_CLASS_MAPPINGS) == {
        "H3SaveNestedLatent",
        "H3LoadNestedLatent",
    }
    print("H3 Nested Latent I/O runtime round-trip: OK")


if __name__ == "__main__":
    main()
