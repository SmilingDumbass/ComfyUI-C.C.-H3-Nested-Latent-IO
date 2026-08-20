<p align="center">
  <a href="./README.md"><kbd>English</kbd></a>
  <a href="./README_CN.md"><kbd>简体中文</kbd></a>
</p>

# C.C. H3 Nested Latent I/O for ComfyUI

Two focused ComfyUI nodes that save and load a complete MiniMax H3 audio/video
`NestedTensor` as one safe `.latent` file.

## Why this project exists

MiniMax H3 does not use a conventional single-tensor LATENT. Its `samples`
value is a joint `NestedTensor((video, audio))` containing:

```text
video: [B, 24, T_video, H, W]
audio: [B, 32, 2, T_audio]
```

The current ComfyUI core **Save Latent** node calls `.contiguous()` directly on
`samples["samples"]`. A ComfyUI `NestedTensor` does not expose that method, so a
joint H3 latent raises an error instead of being saved. The current core
**Load Latent** node also does not reconstruct a joint H3 AV `NestedTensor`.

Separating AV first and maintaining two independently named files works, but it
is inconvenient and makes it easy to mismatch a video checkpoint with the
wrong audio checkpoint. This project solves that specific problem:

- connect the joint H3 LATENT directly, with no Separate AV step;
- store video, audio, their order, and their exact shapes in one `.latent`;
- reconstruct `NestedTensor((video, audio))` on load;
- use safetensors only, with no pickle fallback;
- support a persistent library picker plus OS file upload/drag-and-drop;
- save atomically so an interrupted write does not replace a valid checkpoint.

## Nodes

The nodes are under `C.C. / MiniMax H3 / latent`:

- **C.C. H3 Save Latent (Minimax H3 AV)**
- **C.C. H3 Load Latent (Minimax H3 AV)**

## Requirements

- A recent ComfyUI build containing `comfy.nested_tensor` and
  `comfy.utils.pack_latents` / `unpack_latents`.
- MiniMax H3 joint AV latents with batch size 1.
- No additional pip dependencies. PyTorch and safetensors are already supplied
  by ComfyUI.

## Installation

### Manual or ZIP installation

Place the complete project directory here:

```text
ComfyUI/custom_nodes/ComfyUI-C.C.-H3-Nested-Latent-IO
```

For ComfyUI Portable, that is normally:

```text
ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI-C.C.-H3-Nested-Latent-IO
```

Restart ComfyUI, refresh the browser, and search for `C.C. H3`.

### Git installation

Clone the repository directly into `ComfyUI/custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SmilingDumbass/ComfyUI-C.C.-H3-Nested-Latent-IO.git
```

Restart ComfyUI, refresh the browser, and search for `C.C. H3`.

If you used the earlier pre-release directory named
`ComfyUI-H3-Nested-Latent-IO`, replace or rename it. Do not keep both copies
enabled, because both register the same internal workflow node IDs.

## Save node

Connect either public latent output directly:

```text
SamplerCustomAdvanced.output
    -> C.C. H3 Save Latent (Minimax H3 AV).samples
```

or:

```text
SamplerCustomAdvanced.denoised_output
    -> C.C. H3 Save Latent (Minimax H3 AV).samples
```

The returned `samples` output is the unchanged input LATENT, so the saver can be
inserted inline without changing the sampling data.

### File names and subfolders

`filename_prefix` follows ComfyUI's normal save-prefix behavior. The default is:

```text
h3_latents/C.C._H3
```

and produces:

```text
ComfyUI/output/h3_latents/C.C._H3_00001_.latent
ComfyUI/output/h3_latents/C.C._H3_00002_.latent
ComfyUI/output/h3_latents/C.C._H3_00003_.latent
```

Slashes create subfolders. For example:

```text
h3_latents/project_alpha/shot_07/checkpoint
```

produces:

```text
ComfyUI/output/h3_latents/project_alpha/shot_07/checkpoint_00001_.latent
```

The counter is selected with the same `get_save_image_path` mechanism used by
ComfyUI's built-in save nodes. Keep library-managed checkpoints somewhere under
`h3_latents/`; that tree is what the loader indexes without scanning a possibly
huge output directory full of decoded sequence frames. A prefix outside that
tree still saves correctly, but it will not appear in the library dropdown.

## Load node

The load node rebuilds and returns a true joint H3 LATENT:

```text
C.C. H3 Load Latent (Minimax H3 AV).h3_av_latent
    -> SamplerCustomAdvanced.latent_image
```

It supports these input methods:

1. Select a file from `library_file`. It recursively indexes `.latent` files in
   `ComfyUI/output/h3_latents` and `ComfyUI/input/h3_latents`.
2. Click **Upload / drag .latent** and choose a file.
3. Drop an OS-level `.latent` file directly onto the node. Uploaded files are
   copied persistently to `ComfyUI/input/h3_latents`, not to the temporary
   directory.
4. For an inline save-then-load graph, convert the loader's `uploaded_file`
   widget to an input and connect the saver's `saved_file` STRING output.

After an upload, choosing a new `library_file` automatically clears the upload
override. There is no separate `Use library selection` button.

Do **not** use ComfyUI's current core **Load Latent** node for files created by
this plugin. It will read only the packed tensor and will not reconstruct H3 AV.

## Wiring patterns

### Nonzero-sigma `output` checkpoint continuation

Save:

```text
Sampler 1.output -> C.C. H3 Save Latent.samples
```

Restore:

```text
C.C. H3 Load Latent.h3_av_latent -> Sampler 2.latent_image
DisableNoise                     -> Sampler 2.noise
the exact matching low_sigmas    -> Sampler 2.sigmas
```

The file stores the latent state, not its sigma. A correct continuation still
requires the same H3 model sampling shifts, scheduler, split boundary,
conditioning, spatial shape, and a remaining schedule whose first sigma exactly
matches the checkpoint boundary.

### `denoised_output` restart/refine

```text
Sampler 1.denoised_output
    -> C.C. H3 Save Latent
    -> later: C.C. H3 Load Latent
    -> H3-compatible clean latent upscaler
    -> Sampler 2 with one fresh RandomNoise and a new low-sigma schedule
```

This is a clean-prediction restart/refine, not continuation of the original
noisy solver trajectory. Do not explicitly add noise and then also connect
`RandomNoise`, or the latent will be noised twice.

## Arbitrary temporal lengths

The I/O layer intentionally does **not** require the standard `2 + 5k` video
latent grid, a 5/10/15-second preset, or a calculated video/audio duration
match. It stores the actual positive `T_video` and `T_audio` dimensions and
reconstructs them exactly. Single-token and non-preset temporal lengths can
therefore round-trip through the file.

This is a serialization guarantee, not a model-quality guarantee. A particular
H3 workflow, VAE, guide node, muxer, or third-party upscaler may impose its own
duration assumptions. Deliberately mismatched AV durations may also be out of
distribution or produce sync differences, even though this plugin preserves
them correctly.

## File format

The `.latent` extension contains a safetensors file, not pickle:

```text
latent_tensor           # packed video + audio payload
latent_shape_0          # exact video shape, int64
latent_shape_1          # exact audio shape, int64
latent_format_version_0 # ComfyUI latent-format marker
```

The layout follows the current draft proposed in
[ComfyUI PR #15711](https://github.com/Comfy-Org/ComfyUI/pull/15711). That PR is
still open at the time of writing, so this project does not claim that native
NestedTensor Save/Load support has already shipped. The loader additionally
recognizes several safe two-stream safetensors key layouts used by other H3
tools; it never falls back to `torch.load`/pickle.

Workflow and prompt metadata are embedded in safetensors metadata unless
ComfyUI is launched with `--disable-metadata`.

## What the file does not contain

The plugin intentionally persists the LATENT dictionary's `samples` payload.
It does not serialize:

- the current or remaining SIGMAS;
- model, scheduler, H3 shifts, conditioning, or seed;
- multistep solver derivative history;
- SDE/ancestral RNG or Brownian-tree state;
- auxiliary LATENT fields such as `noise_mask` or `batch_index`.

Consequently, a restored nonzero-sigma checkpoint is not self-describing, and a
new sampler call is not guaranteed to be bit-identical to one uninterrupted
multistep/SDE call. Preserve the workflow and remaining sigma schedule together
with important checkpoints.

## Safety and troubleshooting

- Save is atomic: a completed temporary file replaces the destination only
  after safetensors finishes writing.
- Load accepts only contained paths under ComfyUI `input` or `output` and never
  uses a pickle fallback.
- Streams are checked for H3 video/audio rank, channel layout, batch agreement,
  positive dimensions, supported dtype, and internally consistent packed size.
- Current MiniMax H3 inference supports batch size 1, so larger batches are
  rejected early.
- Drag/upload size is subject to ComfyUI's `--max-upload-size` setting. An HTTP
  413 response means that limit must be increased or the file should be moved
  manually into `ComfyUI/input/h3_latents`.
- If the nodes do not appear after installation, verify the directory name and
  restart ComfyUI rather than only refreshing the browser.

## Tests

The project includes unit tests plus a real-runtime smoke test that constructs a
joint ComfyUI `NestedTensor`, saves one `.latent`, reloads it, and checks both
streams with `torch.equal`. The smoke fixture deliberately uses non-preset
temporal dimensions.

## License

Released under the [MIT License](./LICENSE).
