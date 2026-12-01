# VoxelInk

[Install](#install) · [Formats](#formats) · [Tools](#tools) · [Shortcuts](#shortcuts) ·
[3D View](#3d-view) · [Leak Light](#leak-light) · [Build from Source](#build-from-source)

<p align="center">
  <img src="assets/voxel-ink.png" alt="VoxelInk logo" width="180">
</p>

A Linux editor for repairing binary voxel volumes, such as 3D masks. Inspect the volume in axial,
coronal, sagittal, and 3D views, paint or erase voxels, bridge gaps, and fill cavities. Everything
stays on your computer.

## Install

**Fedora** (x86_64; run again to update):

```sh
sudo dnf install https://github.com/kaufmann-dev/voxel-ink/releases/latest/download/voxel-ink.x86_64.rpm
```

**Other Linux distributions** (x86_64 AppImage):

```sh
curl -fLO https://github.com/kaufmann-dev/voxel-ink/releases/latest/download/voxel-ink-x86_64.AppImage
chmod +x voxel-ink-x86_64.AppImage
./voxel-ink-x86_64.AppImage
```

Open VoxelInk from the application launcher, or open a file directly:

```sh
voxel-ink /path/to/mask.nii.gz
```

To uninstall, run `sudo dnf remove voxel-ink` or delete the AppImage.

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

| Action                   | Keys                                  |
| ------------------------ | ------------------------------------- |
| Open, save, save as      | `Ctrl+O`, `Ctrl+S`, `Ctrl+Shift+S`    |
| Undo, redo               | `Ctrl+Z`, `Ctrl+Shift+Z` or `Ctrl+Y`  |
| Brush size               | `-` and `+`                           |
| Round or square brush    | `R` or `Q`                            |
| One slice or 3D brush    | `1` or `3`                            |
| Voxel or millimetre size | `U`                                   |
| Voxel outlines           | `V`                                   |
| Leak light               | `C`                                   |
| Change slice             | Wheel, or arrow keys and Page Up/Down |
| Zoom, pan a slice        | `Ctrl`+wheel, drag                    |
| Apply Paint or Erase     | Click or drag, or Space or Enter      |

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

## Build from Source

Installs to `~/.local` without `sudo`. On Fedora:

```sh
sudo dnf install \
  dbus-devel desktop-file-utils gcc gcc-c++ git-core \
  gtk-update-icon-cache libX11-devel libXcursor-devel libXi-devel \
  libXrandr-devel libxkbcommon-devel make mesa-libGL-devel \
  pkgconf-pkg-config rustup shared-mime-info vulkan-loader-devel \
  wayland-devel
rustup-init -y --profile minimal --default-toolchain 1.96.0   # then open a new terminal

git clone https://github.com/kaufmann-dev/voxel-ink.git
cd voxel-ink
./install               # run again after git pull to update
./install --uninstall   # remove
```

Put `~/.local/bin` first in your `PATH` so this copy is used instead of the RPM.

Checks, architecture, and releases are in [AGENTS.md](AGENTS.md).
