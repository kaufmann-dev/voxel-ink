# Repository Instructions

## Platform and toolchain

VoxelInk is intentionally Linux-only. It supports Wayland and X11 through WGPU, preferring Vulkan and falling back to OpenGL ES. Rust 1.96.0, `rustfmt`, and `clippy` are pinned in `rust-toolchain.toml`; keep `Cargo.lock` committed and use `--locked` for reproducible commands. The crate forbids unsafe Rust.

## Code map

- `src/app.rs`: egui application state, panes, shortcuts, dialogs, Orbit/Fly interaction, and edit previews.
- `src/renderer.rs`: WGPU resources, shaders, camera state, volume rendering, and affine-aware scene rays.
- `src/engine.rs`: background commands/events, strokes, history coordination, and incremental remeshing.
- `src/volume.rs`: document geometry, slices, voxel storage, undo/redo, and cavity filling.
- `src/brush.rs`: picking, rays, brush footprints, and bridge geometry.
- `src/mesh.rs`: chunk management and greedy mesh generation.
- `src/io.rs` and `src/codecs/`: guarded saves and the NIfTI, BINVOX, and MagicaVoxel codecs.
- `tests/`: integration coverage grouped by UI, engine semantics, picking, geometry, persistence, document behavior, and performance.

Preserve NIfTI affine geometry through rendering, picking, editing, and saving. Keep UI work on the application side and long-running document operations in the engine command/event pipeline. Reuse existing stroke, history, highlight, and incremental-remesh paths instead of creating parallel edit behavior. Format families are deliberately not converted during Save As.

## Behavior to preserve

- Any nonzero source value is occupied. Saving a non-binary source writes binary values and warns first. Saves go through a temporary file and refuse to overwrite a source changed by another program.
- Slice views preview the exact voxels of Paint, Erase, and Bridge. A bridge too large to preview shows a notice and keeps its endpoints; one too large to apply changes nothing. A brush setting changed during a stroke applies to the next stroke.
- In Fly, the first click only captures the mouse and never edits. Level movement ignores pitch; Free flight follows it. File shortcuts stay suppressed while captured; Escape cancels the stroke and releases the mouse. Enabling collision inside a solid voxel, or filling the camera's voxel, returns to the safe exterior Fly home and keeps direction and speed.
- Orbit and Fly keep separate viewpoints, Reset affects only the active one, and opening or closing a document returns to Orbit. 3D view settings are session-only.
- Leak light is view-only and never saved. It is computed in the background from document open, recomputed 150 ms after the last edit even while hidden, and the previous heatmap stays visible until the new one is ready.

## Verification

Run the smallest relevant targeted test while iterating, then use the CI-equivalent checks before handing off a completed change:

```sh
cargo fmt --check
cargo check --locked --all-targets --all-features
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features
```

UI tests live in `tests/ui_kittest.rs`. Renderer validation includes a headless Vulkan path; CI runs it with Mesa Lavapipe and `VOXEL_INK_REQUIRE_SOFTWARE_VULKAN=1`. Repeatable CPU microbenchmarks live in `benches/hot_paths.rs` and run with `cargo bench --locked --bench hot_paths -- --noplot`. Performance acceptance tests are opt-in through `VOXEL_INK_RUN_ACCEPTANCE=1`, with an optional local dataset selected by `VOXEL_INK_CRANIOFACIAL_NIFTI`.

Run `shellcheck` for changed packaging scripts. Validate changed desktop metadata with `desktop-file-validate`, AppStream metadata with `appstreamcli validate --no-net`, and XML with `xmllint --noout`.

## Packaging

Build `target/release/voxel-ink` before invoking packaging scripts. AppImage inputs live under `packaging/appimage/`; Fedora RPM inputs live under `packaging/rpm/` and are built with Podman. Keep the application ID `app.voxelink.editor` consistent across the desktop entry, MIME definition, metainfo, icon, and native window.

## Releases

Set the same version in `Cargo.toml`, `packaging/rpm/voxel-ink.spec` (with a `%changelog` entry), and the first `<release>` of `packaging/linux/app.voxelink.editor.metainfo.xml`; CI enforces that they match each other and the tag. Once the commit is on `main`, tag and push it only when the user asks to release:

```sh
git tag v<version>
git push origin v<version>
```

The Linux workflow then builds and publishes the RPM and AppImage under the stable asset names linked in `README.md`.
