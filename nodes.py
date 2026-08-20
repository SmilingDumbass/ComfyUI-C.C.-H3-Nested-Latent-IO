from __future__ import annotations

import json
import os
import uuid

import safetensors.torch
import torch

import comfy.nested_tensor
import comfy.utils
import folder_paths
from comfy.cli_args import args

from .format_utils import (
    NO_FILE,
    make_catalog_label,
    resolve_catalog_path,
    scan_latent_catalog,
    sorted_shape_keys,
    validate_h3_shapes,
    validate_packed_shapes,
)


FORMAT_VERSION = "1"
SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def _roots() -> dict[str, str]:
    return {
        "input": folder_paths.get_input_directory(),
        "output": folder_paths.get_output_directory(),
    }


def _selected_label(library_file: str, uploaded_file: str | None) -> str:
    uploaded_file = (uploaded_file or "").strip()
    return uploaded_file or library_file


def _resolve_existing_file(label: str) -> str:
    if not label or label == NO_FILE:
        raise ValueError("No .latent file is selected.")
    path = resolve_catalog_path(label, _roots())
    if not os.path.isfile(path):
        raise ValueError(f"Latent file does not exist: {label}")
    return path


def _metadata(prompt, extra_pnginfo, stream_tensors) -> dict[str, str] | None:
    if args.disable_metadata:
        return None

    metadata = {
        "prompt": json.dumps(prompt) if prompt is not None else "",
        "h3_nested_latent_io_version": FORMAT_VERSION,
        "latent_container": "comfy_nested_tensor",
        "latent_stream_names": json.dumps(["video", "audio"]),
        "latent_stream_shapes": json.dumps([list(tensor.shape) for tensor in stream_tensors]),
        "latent_stream_dtypes": json.dumps([str(tensor.dtype) for tensor in stream_tensors]),
    }
    if extra_pnginfo is not None:
        for key, value in extra_pnginfo.items():
            metadata[key] = json.dumps(value)
    return metadata


def _h3_streams(samples) -> list[torch.Tensor]:
    if not isinstance(samples, dict) or "samples" not in samples:
        raise ValueError("Expected a LATENT dictionary containing a samples entry.")

    nested = samples["samples"]
    if not getattr(nested, "is_nested", False) or not hasattr(nested, "unbind"):
        raise ValueError(
            "This node requires a ComfyUI NestedTensor. Connect the joint H3 AV LATENT, "
            "not an already separated video or audio latent."
        )

    streams = list(nested.unbind())
    if not all(torch.is_tensor(stream) for stream in streams):
        raise ValueError("Every NestedTensor stream must be a torch.Tensor.")
    validate_h3_shapes([stream.shape for stream in streams])

    for index, stream in enumerate(streams):
        if stream.layout != torch.strided:
            raise ValueError(f"H3 stream {index} is not a dense strided tensor.")
        if stream.device.type == "meta":
            raise ValueError(f"H3 stream {index} is a meta tensor and contains no data.")
        if stream.dtype not in SUPPORTED_DTYPES:
            raise ValueError(
                f"H3 stream {index} has unsupported dtype {stream.dtype}; "
                "expected float16, bfloat16, or float32."
            )

    dtypes = {stream.dtype for stream in streams}
    if len(dtypes) != 1:
        raise ValueError(
            "The official-compatible packed .latent format requires video and audio "
            f"to share one dtype; found {sorted(map(str, dtypes))}."
        )
    return streams


def _atomic_save(tensors: dict[str, torch.Tensor], path: str, metadata) -> None:
    temporary_path = f"{path}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        comfy.utils.save_torch_file(tensors, temporary_path, metadata=metadata)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _direct_stream_pair(tensors: dict[str, torch.Tensor]):
    """Read a few common two-key community layouts without using pickle."""
    pairs = (
        ("video", "audio"),
        ("video_latent", "audio_latent"),
        ("samples.0", "samples.1"),
        ("latent_tensor", "samples.1"),
    )
    for video_key, audio_key in pairs:
        if video_key in tensors and audio_key in tensors:
            return [tensors[video_key], tensors[audio_key]]
    return None


def _load_h3_streams(path: str) -> list[torch.Tensor]:
    tensors = safetensors.torch.load_file(path, device="cpu")

    shape_keys = sorted_shape_keys(tensors.keys())
    if shape_keys:
        expected_shape_keys = ["latent_shape_0", "latent_shape_1"]
        if shape_keys != expected_shape_keys:
            raise ValueError(
                "H3 packed latent must contain exactly latent_shape_0 and "
                f"latent_shape_1; found {shape_keys}."
            )
        if "latent_tensor" not in tensors:
            raise ValueError("Packed nested latent is missing latent_tensor.")
        if "latent_format_version_0" not in tensors:
            raise ValueError(
                "Packed nested latent is missing latent_format_version_0; "
                "refusing to guess a legacy latent scale."
            )
        packed_on_disk = tensors["latent_tensor"]
        if packed_on_disk.dtype not in SUPPORTED_DTYPES:
            raise ValueError(
                f"Packed latent has unsupported dtype {packed_on_disk.dtype}; "
                "expected float16, bfloat16, or float32."
            )
        shapes = []
        for key, expected_rank in zip(shape_keys, (5, 4), strict=True):
            shape_tensor = tensors[key]
            if (
                shape_tensor.dtype != torch.int64
                or shape_tensor.ndim != 1
                or shape_tensor.numel() != expected_rank
            ):
                raise ValueError(
                    f"{key} must be a one-dimensional int64 tensor with "
                    f"{expected_rank} elements."
                )
            shapes.append(tuple(int(size) for size in shape_tensor.tolist()))
        validate_h3_shapes(shapes)
        validate_packed_shapes(packed_on_disk.shape, shapes)
        # Current ComfyUI LoadLatent and draft PR #15711 return float32. Cast
        # only after all cheap structural checks so malformed files cannot force
        # a needless full-size conversion first.
        packed = packed_on_disk.float()
        streams = comfy.utils.unpack_latents(packed, shapes)
    else:
        streams = _direct_stream_pair(tensors)
        if streams is None:
            raise ValueError(
                "This is a dense/core .latent file, not a joint H3 nested latent. "
                "Expected latent_shape_0/1 metadata or recognizable video/audio keys."
            )
        # Direct two-key H3 formats never used the old SD 0.18215 latent scale.
        streams = [stream.float() for stream in streams]

    validate_h3_shapes([stream.shape for stream in streams])
    return streams


class CCH3SaveLatent:
    SEARCH_ALIASES = [
        "C.C. H3 save latent",
        "cc h3 save latent",
        "save H3 AV latent",
        "save nested latent",
    ]
    DESCRIPTION = (
        "Saves a joint MiniMax H3 video/audio NestedTensor into one safetensors-based "
        ".latent file. The file uses ComfyUI's proposed packed nested-latent layout."
    )

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "filename_prefix": (
                    "STRING",
                    {"default": "h3_latents/C.C._H3", "multiline": False},
                ),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "saved_file")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "C.C./MiniMax H3/latent"

    def save(
        self,
        samples,
        filename_prefix="h3_latents/C.C._H3",
        prompt=None,
        extra_pnginfo=None,
    ):
        streams = _h3_streams(samples)

        # Moving each stream first avoids constructing the packed copy in VRAM.
        cpu_streams = [stream.detach().to(device="cpu").contiguous() for stream in streams]
        packed, shapes = comfy.utils.pack_latents(cpu_streams)

        output = {
            "latent_tensor": packed.contiguous(),
            "latent_format_version_0": torch.tensor([], dtype=torch.float32),
        }
        for index, shape in enumerate(shapes):
            output[f"latent_shape_{index}"] = torch.tensor(shape, dtype=torch.int64)

        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir
        )
        os.makedirs(full_output_folder, exist_ok=True)
        file_name = f"{filename}_{counter:05}_.latent"
        path = os.path.join(full_output_folder, file_name)

        _atomic_save(output, path, _metadata(prompt, extra_pnginfo, cpu_streams))
        locator = {"filename": file_name, "subfolder": subfolder, "type": "output"}
        relative_path = os.path.join(subfolder, file_name) if subfolder else file_name
        saved_file = make_catalog_label("output", relative_path)
        return {"ui": {"latents": [locator]}, "result": (samples, saved_file)}


class CCH3LoadLatent:
    SEARCH_ALIASES = [
        "C.C. H3 load latent",
        "cc h3 load latent",
        "load H3 AV latent",
        "load nested latent",
    ]
    DESCRIPTION = (
        "Loads a single-file H3 AV .latent and reconstructs the joint ComfyUI "
        "NestedTensor. Choose a saved file or drag a .latent file onto the node."
    )

    @classmethod
    def INPUT_TYPES(cls):
        catalog = scan_latent_catalog(_roots())
        # Keep the placeholder valid after a drag/upload changes the dynamic catalog.
        catalog = catalog + [NO_FILE]
        return {
            "required": {"library_file": (catalog,)},
            "optional": {
                "uploaded_file": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Filled automatically when a .latent file is dragged or uploaded.",
                    },
                )
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("h3_av_latent",)
    FUNCTION = "load"
    CATEGORY = "C.C./MiniMax H3/latent"

    def load(self, library_file, uploaded_file=""):
        label = _selected_label(library_file, uploaded_file)
        path = _resolve_existing_file(label)
        streams = _load_h3_streams(path)
        nested = comfy.nested_tensor.NestedTensor(streams)
        return ({"samples": nested},)

    @classmethod
    def IS_CHANGED(cls, library_file, uploaded_file=""):
        label = _selected_label(library_file, uploaded_file)
        path = _resolve_existing_file(label)
        stat = os.stat(path)
        return f"{stat.st_mtime_ns}:{stat.st_size}"

NODE_CLASS_MAPPINGS = {
    # Preserve the pre-release internal IDs so existing workflow JSON remains
    # loadable. The exact C.C. names requested by users are display names.
    "H3SaveNestedLatent": CCH3SaveLatent,
    "H3LoadNestedLatent": CCH3LoadLatent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3SaveNestedLatent": "C.C. H3 Save Latent (Minimax H3 AV)",
    "H3LoadNestedLatent": "C.C. H3 Load Latent (Minimax H3 AV)",
}
