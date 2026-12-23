# Repository Instructions

## Platform and toolchain

VoxelInk targets Windows (x64), macOS (Apple Silicon and Intel, macOS 11+), and Linux (Wayland and X11) through `eframe`/`wgpu`: Vulkan with OpenGL ES fallback on Linux, DirectX 12 with Vulkan fallback on Windows, and Metal on macOS. Rust 1.96.0, `rustfmt`, and `clippy` are pinned in `rust-toolchain.toml`; keep `Cargo.lock` committed and use `--locked` for reproducible commands. The crate forbids unsafe Rust.

## Code map

- `src/app.rs`: egui application state, panes, shortcuts, async native file dialogs (`rfd::AsyncFileDialog` created on the UI thread), Orbit/Fly interaction, and edit previews.
- `src/theme.rs` and `src/ui.rs`: design tokens, fonts, egui style, button palettes, and the shared widgets, icons, and dialogs. They follow the design of the sibling app `trislice`.
- `src/renderer.rs`: WGPU resources, shaders, camera state, volume rendering, and affine-aware scene rays.
- `src/engine.rs`: background commands/events, strokes, history coordination, and incremental remeshing.
- `src/volume.rs`: document geometry, slices, voxel storage, undo/redo, and cavity filling.
- `src/labels.rs`: 8-bit label table (`LabelTable`, `LabelMask`), display palette fallback, and NIfTI CaretExtension `<LabelTable>` XML parsing/serialization.
- `src/brush.rs`: picking, rays, brush footprints, and bridge geometry.
- `src/mesh.rs`: chunk management and greedy mesh generation.
- `src/io.rs` and `src/codecs/`: cross-platform guarded saves and the NIfTI, BINVOX, and MagicaVoxel codecs.
- `build.rs`: embeds `assets/voxel-ink.ico` and Windows version resources via `winresource`.
- `tests/`: integration coverage grouped by UI, engine semantics, picking, geometry, persistence, document behavior, and performance.

Preserve NIfTI affine geometry through rendering, picking, editing, and saving. Keep UI work on the application side and long-running document operations in the engine command/event pipeline. Reuse existing stroke, history, highlight, and incremental-remesh paths instead of creating parallel edit behavior. Format families are deliberately not converted during Save as.

- Rendering uses reversed-Z with `Depth32Float` (near is 1, far is 0, `GreaterEqual`), because a conventional projection lets distant thin sheets flicker in Fly. New pipelines and depth biases must follow it. Keep the constant highlight bias: the highlight lies exactly on the volume faces and breaks into shards without it.
- All panes share one brush-preview channel that keeps only the latest request. Request a preview only from the hovered pane or a captured Fly view; a pane that asks every frame suppresses the previews of the others.

## Behavior to preserve

- Voxel values `1..=255` are labels (`0` is empty). Unscaled integer NIfTI volumes in `0..=255` (preserving CaretExtension `<LabelTable>` metadata), MagicaVoxel `.vox` (`XYZI` + `RGBA`), and BINVOX 2 preserve label IDs without binary normalization; float, scaled, or out-of-range NIfTI sources binary-normalize (nonzero -> `1`) and warn before saving, and BINVOX 1 stays binary (`0..=1`). Saves go through a temporary file and refuse to overwrite a source changed by another program.
- Multilabel editing respects per-label visibility and the global "Protect other labels" toggle (on by default): hidden labels are excluded from rendering, picking, editing, Fly collision, Leak Light, and cavity fill; when protected, Paint, Erase, and Bridge only modify empty and active-label voxels. Fill enclosed cavities writes the active label into enclosed empty voxels and is blocked while the active label is hidden.
- Slice views preview the exact voxels of Paint, Erase, and Bridge. A bridge too large to preview shows a notice and keeps its endpoints; one too large to apply changes nothing. A brush setting changed during a stroke applies to the next stroke.
- In Fly, the first click only captures the mouse and never edits. Level movement ignores pitch; Free flight follows it. File shortcuts stay suppressed while captured; Escape cancels the stroke and releases the mouse. Enabling collision inside a solid voxel, or filling the camera's voxel, returns to the safe exterior Fly home and keeps direction and speed.
- Orbit and Fly keep separate viewpoints, Reset affects only the active one, and opening or closing a document returns to Orbit. 3D view settings are session-only.
- Leak light is view-only and never saved. It is computed in the background from document open, recomputed 150 ms after the last edit or visibility change even while hidden, and the previous heatmap stays visible until the new one is ready.

## Verification

Run the smallest relevant targeted test while iterating, then use the CI-equivalent checks before handing off a completed change:

```sh
cargo fmt --check
cargo check --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

UI tests live in `tests/ui_kittest.rs`. `VOXEL_INK_PICTURES=<folder>` makes them save pictures of the main screens. Renderer validation includes a headless Vulkan path; Linux CI runs it with Mesa Lavapipe and `VOXEL_INK_REQUIRE_SOFTWARE_VULKAN=1`. Repeatable CPU microbenchmarks live in `benches/hot_paths.rs` and run with `cargo bench --locked --bench hot_paths -- --noplot`. Performance acceptance tests are opt-in through `VOXEL_INK_RUN_ACCEPTANCE=1`, with optional local datasets selected by `VOXEL_INK_CRANIOFACIAL_NIFTI` and `VOXEL_INK_MULTILABEL_NIFTI`.

Validate changed Linux desktop/MIME metadata with `desktop-file-validate packaging/voxel-ink.desktop` and `xmllint --noout packaging/voxel-ink-mime.xml`.

## Packaging and releases

Installers are built in `.github/workflows/ci.yml` via `cargo-packager` (Windows NSIS `.exe`, macOS universal `.dmg`, Linux `.deb` and `.AppImage`) and `cargo-generate-rpm` (Fedora/RHEL `.rpm`) from metadata in `Cargo.toml`. Keep the application ID `voxel-ink` consistent across `src/main.rs` and `packaging/voxel-ink.desktop`, and keep custom Linux MIME definitions in `packaging/voxel-ink-mime.xml`. Regenerate `packaging/third-party-licenses.txt` with `cargo about generate -c packaging/about.toml packaging/about.hbs -o packaging/third-party-licenses.txt` whenever dependencies change.

To release, set `version` in `Cargo.toml`, commit on `main`, and push a matching tag only when the user asks to release:

```sh
git tag v<version>
git push origin v<version>
```

The CI workflow then builds and publishes all installers under the stable asset names linked in `README.md`. If GitHub has no free Mac runner, the release goes out without the `.dmg`; rerun the failed jobs of that run later to add it.
