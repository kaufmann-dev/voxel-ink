# VoxelInk

[Install](#install) · [Formats](#formats) · [Tools](#tools) · [Shortcuts](#shortcuts) ·
[3D View](#3d-view) · [Leak Light](#leak-light) · [Development](#development)

<p align="center">
  <img src="assets/voxel-ink.png" alt="VoxelInk logo" width="180">
</p>

A native editor for Windows, macOS, and Linux for repairing binary voxel volumes, such as 3D masks.
Inspect the volume in axial, coronal, sagittal, and 3D views, paint or erase voxels, bridge gaps,
and fill cavities. Everything stays on your computer.

## Install

The installers are not signed with a paid certificate, so Windows and macOS warn about files
downloaded with a browser. Downloading them with the commands below avoids that warning.

**Windows** (PowerShell):

```powershell
curl.exe -fLO https://github.com/kaufmann-dev/voxel-ink/releases/latest/download/voxel-ink-windows-x64-setup.exe
.\voxel-ink-windows-x64-setup.exe
```

**macOS** 11 or newer, Apple Silicon and Intel (then drag VoxelInk into Applications):

```sh
curl -fLO https://github.com/kaufmann-dev/voxel-ink/releases/latest/download/voxel-ink-macos-universal.dmg
open voxel-ink-macos-universal.dmg
```

**Fedora:**

```sh
sudo dnf install https://github.com/kaufmann-dev/voxel-ink/releases/latest/download/voxel-ink-linux-x86_64.rpm
```

**Debian and Ubuntu:**

```sh
curl -fLO https://github.com/kaufmann-dev/voxel-ink/releases/latest/download/voxel-ink-linux-amd64.deb
sudo apt install ./voxel-ink-linux-amd64.deb
```

**Other Linux:** download [`voxel-ink-linux-x86_64.AppImage`][appimage], run `chmod +x` on it, and start it.

If you used a browser and see the warning:

- **Windows:** choose **More info**, then **Run anyway**.
- **macOS:** open **System Settings**, **Privacy & Security**, and choose **Open Anyway**.

Open VoxelInk from your application launcher, or open a file directly:

```sh
voxel-ink /path/to/mask.nii.gz
```

## Formats

| Format              | Files             | Not supported                  |
| ------------------- | ----------------- | ------------------------------ |
| NIfTI-1 and NIfTI-2 | `.nii`, `.nii.gz` | Detached or multivolume data   |
| BINVOX 1 and 2      | `.binvox`         |                                |
| MagicaVoxel 150     | `.vox`            | Multiple models, color editing |

- Every nonzero value counts as filled. Saving a non-binary file makes it binary, after a warning.
- **Save As** keeps the format; it does not convert between formats.
- VoxelInk refuses to overwrite a file that another program changed after you opened it.

## Tools

| Tool                   | Key | What it does                                                |
| ---------------------- | --- | ----------------------------------------------------------- |
| Inspect                | `I` | Look around without editing                                 |
| Paint                  | `B` | Add voxels                                                  |
| Erase                  | `E` | Remove voxels                                               |
| Bridge                 | `L` | Connect two points with a solid bar by dragging             |
| Fill enclosed cavities |     | Fill every empty region that cannot reach the volume's edge |

Highlighted voxels show what an edit will change. If a bridge is too large, shorten it or use a
smaller brush.

## Shortcuts

Use `Cmd` on macOS and `Ctrl` on Windows and Linux for menu shortcuts and slice zoom.

| Action                   | Keys                                             |
| ------------------------ | ------------------------------------------------ |
| Open, save, save as      | `Ctrl/Cmd+O`, `Ctrl/Cmd+S`, `Ctrl/Cmd+Shift+S`   |
| Undo, redo               | `Ctrl/Cmd+Z`, `Ctrl/Cmd+Shift+Z` or `Ctrl/Cmd+Y` |
| Close volume             | `Ctrl/Cmd+W`                                     |
| Brush size               | `-` and `+`                                      |
| Round or square brush    | `R` or `Q`                                       |
| One slice or 3D brush    | `1` or `3`                                       |
| Voxel or millimetre size | `U`                                              |
| Voxel outlines           | `V`                                              |
| Leak light               | `C`                                              |
| Change slice             | Wheel, or arrow keys and Page Up/Down            |
| Zoom, pan a slice        | `Ctrl/Cmd`+wheel, drag                           |
| Apply Paint or Erase     | Click or drag, or Space or Enter                 |

## 3D View

| Mode  | How to move                                                                                                                                           |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Orbit | Drag to rotate, right-drag to pan, wheel to zoom                                                                                                      |
| Fly   | Click to capture the mouse, look with the mouse, `W/A/S/D` to move, Space and Shift for height, `Ctrl` to go faster, wheel for speed, Escape to leave |

In Fly, edits happen at the center of the view. **Level** keeps `W/S` horizontal, **Free flight**
follows your view, and **Collide with solid voxels** stops you at walls.

## Leak Light

Shows where light from outside gets into the volume, which helps you find gaps. Pale yellow is
closest to the outside, then orange, crimson, and purple; black is sealed or too far away. Natural
openings light up too, so you decide what to close. It only changes the view, never the file.

## Development

VoxelInk is written entirely in Rust. [rustup](https://rustup.rs) installs Rust 1.96.0 from
`rust-toolchain.toml` automatically.

```sh
cargo run --release -- /path/to/mask.nii.gz
cargo test
```

Checks, architecture, and releases are in [AGENTS.md](AGENTS.md).

[appimage]: https://github.com/kaufmann-dev/voxel-ink/releases/latest/download/voxel-ink-linux-x86_64.AppImage
