use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use crossbeam_channel::{Receiver, bounded};
use egui::{Color32, TextureHandle, TextureOptions, Vec2};

use crate::{
    EngineCommand, EngineEvent, EngineHandle,
    brush::{BrushDepth, BrushShape, BrushSize, BrushSpec},
    cancel::CancellationToken,
    codecs::{FormatFamily, SourceVariant},
    engine::{
        BrushPreviewRequest, BusyKind, EditId, JobId, LeakLightStatus, PointerSample, SlicePatch,
        StrokeDisposition, StrokeSpace,
    },
    io::SaveMode,
    labels::{LabelEntry, LabelMask, gpu_palette_from_summary},
    renderer::{
        FlyCollisionMode, FlyMovement, FlyMovementBasis, SceneBridge, VolumePaintCallback,
        VolumeViewMode, VoxelHighlightKind, leak_compute_supported,
    },
    volume::{DocumentSummary, SliceAxis, SliceImage, SpatialUnits, Tool},
};

#[cfg(target_os = "macos")]
const CMD_KEY: &str = "Cmd";
#[cfg(not(target_os = "macos"))]
const CMD_KEY: &str = "Ctrl";

const COMMAND_SHIFT: egui::Modifiers = egui::Modifiers::COMMAND.plus(egui::Modifiers::SHIFT);

const LOGO_BYTES: &[u8] = include_bytes!("../assets/voxel-ink.png");
const BACKGROUND: Color32 = Color32::BLACK;
const SURFACE: Color32 = Color32::from_gray(8);
const RAISED: Color32 = Color32::from_gray(24);
const LINE: Color32 = Color32::from_gray(64);
const TEXT: Color32 = Color32::from_gray(245);
const MUTED: Color32 = Color32::from_gray(166);
const SCROLL_HANDLE_IDLE: Color32 = Color32::from_gray(104);
const SCROLL_HANDLE_HOVERED: Color32 = Color32::from_gray(166);
const TEAL: Color32 = Color32::from_rgb(36, 200, 219);
const TEAL_HOVERED: Color32 = Color32::from_rgb(72, 218, 232);
const TEAL_ACTIVE: Color32 = Color32::from_rgb(24, 176, 194);
const YELLOW: Color32 = Color32::from_rgb(255, 193, 49);
const SLICE_PREVIEW_OUTLINE_WIDTH: f32 = 1.35;
const PAINT_GREEN: Color32 = Color32::from_rgb(0x42, 0xd6, 0x7c);
const ERASE_RED: Color32 = Color32::from_rgb(0xff, 0x5b, 0x45);
const BRIDGE_AMBER: Color32 = Color32::from_rgb(0xf4, 0xa6, 0x2a);
const CARD_RADIUS: u8 = 6;
const CONTROL_RADIUS: u8 = 4;
const MAX_ENGINE_EVENTS_PER_FRAME: usize = 256;
const SLICE_POINT_SCROLL_THRESHOLD: f32 = 24.0;
const MAX_FLY_WHEEL_DELTA_PER_FRAME: f32 = 240.0;
const REPAIR_PANEL_DEFAULT_WIDTH: f32 = 320.0;
const REPAIR_PANEL_MIN_WIDTH: f32 = 280.0;
const REPAIR_PANEL_MAX_WINDOW_FRACTION: f32 = 0.45;
const REPAIR_PANEL_ABSOLUTE_MAX_WIDTH: f32 = 440.0;
const WORKSPACE_GAP: f32 = 8.0;
const CONTROL_MIN_HEIGHT: f32 = 30.0;
const PANE_HEADER_CONTROL_INSET: f32 = 5.0;
const PANE_HEADER_CONTROL_GAP: f32 = 5.0;
const PANE_HEADER_HEIGHT: f32 = CONTROL_MIN_HEIGHT + 2.0 * PANE_HEADER_CONTROL_INSET;
const PANE_CONTENT_INSET: f32 = 6.0;
const WORKSPACE_MIN_PANE_WIDTH: f32 = 280.0;
const WORKSPACE_MIN_PANE_HEIGHT: f32 = 160.0;
const WORKSPACE_KEYBOARD_RESIZE_STEP: f32 = 16.0;
const SLICE_TEXTURE_OPTIONS: TextureOptions = TextureOptions {
    magnification: egui::TextureFilter::Nearest,
    minification: egui::TextureFilter::Linear,
    wrap_mode: egui::TextureWrapMode::ClampToEdge,
    mipmap_mode: None,
};

#[derive(Clone, Copy, Debug)]
enum GuardAction {
    OpenDialog,
    CloseDocument,
    Exit,
}

#[derive(Clone, Copy, Debug, Default)]
enum SavePromptKind {
    #[default]
    None,
    Unsaved(GuardAction),
    Normalized,
    SourceChanged,
}

#[derive(Clone, Debug)]
struct SaveRequest {
    destination: PathBuf,
    mode: SaveMode,
    after: Option<GuardAction>,
    restore_prompt: SavePromptKind,
}

#[derive(Clone, Debug)]
enum Prompt {
    Unsaved(GuardAction),
    Normalized(SaveRequest),
    SourceChanged(SaveRequest),
}

#[derive(Clone, Copy, Debug)]
enum DialogPurpose {
    Open,
    SaveAs,
    SaveCopy,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PromptChoice {
    Save,
    Discard,
    Cancel,
    Overwrite,
    SaveCopy,
}

#[derive(Default)]
struct FrameStrokeActions {
    preview_hovered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum PreviewAction {
    BridgeAnchor { plane_normal: [f64; 3] },
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PendingPreview {
    generation: u64,
    request: BrushPreviewRequest,
    action: PreviewAction,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DeferredBridgeRelease {
    sample: PointerSample,
    spec: BrushSpec,
    space: StrokeSpace,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BridgeAnchor {
    voxel: [u32; 3],
    space: StrokeSpace,
    plane_normal: [f64; 3],
    spec: BrushSpec,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BrushSettingShortcut {
    Shape(BrushShape),
    Depth(BrushDepth),
    ToggleSizeUnit,
    AdjustDiameter(i8),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum UiStrokePhase {
    Open,
    Pending(StrokeDisposition),
    AwaitingAcknowledgement,
}

#[derive(Clone, Debug)]
struct UiStroke {
    edit_id: EditId,
    space: StrokeSpace,
    last_submitted: PointerSample,
    cancel: CancellationToken,
    phase: UiStrokePhase,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BridgeCommitPhase {
    Pending,
    AwaitingAcknowledgement,
}

#[derive(Clone, Debug)]
struct PendingBridgeCommit {
    edit_id: EditId,
    anchor: BridgeAnchor,
    release: DeferredBridgeRelease,
    phase: BridgeCommitPhase,
    cancel: CancellationToken,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WorkspacePane {
    Slice(SliceAxis),
    Volume3D,
}

#[derive(Clone, Copy, Debug)]
struct WorkspaceGrid {
    axial: egui::Rect,
    coronal: egui::Rect,
    sagittal: egui::Rect,
    volume: egui::Rect,
    column_splitter: egui::Rect,
    row_splitter: egui::Rect,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum BrushSizeUnit {
    #[default]
    Voxels,
    Millimeters,
}

#[derive(Clone, Copy, Debug)]
struct SliceViewState {
    zoom: f32,
    pan: Vec2,
    point_scroll_remainder: f32,
}

impl Default for SliceViewState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan: Vec2::ZERO,
            point_scroll_remainder: 0.0,
        }
    }
}

impl SliceViewState {
    fn wheel_steps(&mut self, events: &[egui::Event]) -> i32 {
        let mut steps = 0;
        for event in events {
            let egui::Event::MouseWheel {
                unit, delta, phase, ..
            } = event
            else {
                continue;
            };
            if matches!(phase, egui::TouchPhase::End | egui::TouchPhase::Cancel) {
                self.point_scroll_remainder = 0.0;
                continue;
            }
            let dominant = if delta.y.abs() >= delta.x.abs() {
                delta.y
            } else {
                delta.x
            };
            if dominant.abs() <= f32::EPSILON {
                continue;
            }
            match unit {
                egui::MouseWheelUnit::Line | egui::MouseWheelUnit::Page => {
                    self.point_scroll_remainder = 0.0;
                    steps += dominant.signum() as i32;
                }
                egui::MouseWheelUnit::Point => {
                    if self.point_scroll_remainder.signum() != dominant.signum()
                        && self.point_scroll_remainder.abs() > f32::EPSILON
                    {
                        self.point_scroll_remainder = 0.0;
                    }
                    self.point_scroll_remainder += dominant;
                    if self.point_scroll_remainder.abs() >= SLICE_POINT_SCROLL_THRESHOLD {
                        steps += self.point_scroll_remainder.signum() as i32;
                        self.point_scroll_remainder = 0.0;
                    }
                }
            }
        }
        steps
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn zoom_at(&mut self, zoom_delta: f32, pointer: egui::Pos2, fitted_center: egui::Pos2) {
        if !zoom_delta.is_finite() || zoom_delta <= 0.0 {
            return;
        }
        let previous_zoom = self.zoom;
        self.zoom = (self.zoom * zoom_delta).clamp(0.25, 32.0);
        let scale = self.zoom / previous_zoom;
        let old_center = fitted_center + self.pan;
        let new_center = pointer - (pointer - old_center) * scale;
        self.pan = new_center - fitted_center;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SliceTextureRegion {
    axis: SliceAxis,
    coordinate: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl From<&SlicePatch> for SliceTextureRegion {
    fn from(patch: &SlicePatch) -> Self {
        Self {
            axis: patch.axis,
            coordinate: patch.coordinate,
            x: patch.x,
            y: patch.y,
            width: patch.width,
            height: patch.height,
        }
    }
}

#[derive(Debug)]
enum PendingSliceTextureUpload {
    Full,
    Patches(Vec<SliceTextureRegion>),
}

#[derive(Debug, Default)]
struct PendingSliceTextureUploads {
    axes: HashMap<SliceAxis, PendingSliceTextureUpload>,
}

impl PendingSliceTextureUploads {
    fn full(&mut self, axis: SliceAxis) {
        self.axes.insert(axis, PendingSliceTextureUpload::Full);
    }

    fn patch(&mut self, region: SliceTextureRegion) {
        let update = self
            .axes
            .entry(region.axis)
            .or_insert_with(|| PendingSliceTextureUpload::Patches(Vec::new()));
        if let PendingSliceTextureUpload::Patches(patches) = update
            && !patches.contains(&region)
        {
            patches.push(region);
        }
    }

    fn clear(&mut self) {
        self.axes.clear();
    }
}

fn apply_slice_patch_pixels(slice: &mut SliceImage, patch: &SlicePatch) -> bool {
    let Some(pixel_count) = (patch.width as usize).checked_mul(patch.height as usize) else {
        return false;
    };
    if slice.coordinate != patch.coordinate
        || patch
            .x
            .checked_add(patch.width)
            .is_none_or(|right| right > slice.width)
        || patch
            .y
            .checked_add(patch.height)
            .is_none_or(|bottom| bottom > slice.height)
        || patch.pixels.len() != pixel_count
    {
        return false;
    }
    for row in 0..patch.height {
        let source = row as usize * patch.width as usize;
        let destination = (patch.y + row) as usize * slice.width as usize + patch.x as usize;
        slice.pixels[destination..destination + patch.width as usize]
            .copy_from_slice(&patch.pixels[source..source + patch.width as usize]);
    }
    true
}

pub struct VoxelInkApp {
    egui_ctx: egui::Context,
    engine: EngineHandle,
    epoch: u64,
    summary: Option<DocumentSummary>,
    slices: HashMap<SliceAxis, SliceImage>,
    textures: HashMap<SliceAxis, TextureHandle>,
    slice_revision: u64,
    slice_preview_generation: u64,
    brush_preview_generation: u64,
    last_preview_request: Option<BrushPreviewRequest>,
    brush_preview_kind: Option<VoxelHighlightKind>,
    brush_preview_target: Option<[u32; 3]>,
    brush_preview_voxels: Vec<[u32; 3]>,
    pending_preview: Option<PendingPreview>,
    deferred_bridge_release: Option<DeferredBridgeRelease>,
    bridge_anchor: Option<BridgeAnchor>,
    logo: TextureHandle,
    scene: SceneBridge,
    target_format: wgpu::TextureFormat,
    adapter_name: String,
    gpu_renderer_available: bool,
    leak_compute_supported: bool,
    tool: Tool,
    brush_shape: BrushShape,
    brush_depth: BrushDepth,
    brush_size_unit: BrushSizeUnit,
    brush_voxel_diameter: u8,
    brush_millimeters: f32,
    active_slice: SliceAxis,
    slice_views: HashMap<SliceAxis, SliceViewState>,
    busy: HashMap<JobId, BusyKind>,
    pending_saves: HashMap<JobId, SaveRequest>,
    prompt: Option<Prompt>,
    error_message: Option<String>,
    preview_notice: Option<String>,
    bridge_notice: Option<String>,
    mesh_preview_failed: bool,
    leak_light_requested: bool,
    leak_light_reach: f64,
    leak_light_status: LeakLightStatus,
    dialog: Option<(DialogPurpose, Receiver<Option<PathBuf>>)>,
    dialog_copy_request: Option<SaveRequest>,
    allow_exit: bool,
    forced_colors: bool,
    reduced_motion: bool,
    stroke: Option<UiStroke>,
    bridge_commit: Option<PendingBridgeCommit>,
    next_edit_id: EditId,
    pane_keyboard_focus: bool,
    fly_captured: bool,
    fly_primary_suppressed: bool,
    suppress_fly_vertical_this_frame: bool,
    maximized_pane: Option<WorkspacePane>,
    workspace_column_ratio: f32,
    workspace_row_ratio: f32,
    adding_label: bool,
    new_label_id: u8,
    new_label_name: String,
    label_text_edit_focused: bool,
}

impl VoxelInkApp {
    #[must_use]
    pub fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        let forced_colors = env_flag("VOXEL_INK_FORCED_COLORS");
        let reduced_motion = env_flag("VOXEL_INK_REDUCED_MOTION");
        configure_style(&cc.egui_ctx, forced_colors, reduced_motion);
        let icon = eframe::icon_data::from_png_bytes(LOGO_BYTES)
            .expect("the embedded VoxelInk logo must be a valid PNG");
        let logo_image = egui::ColorImage::from_rgba_unmultiplied(
            [icon.width as usize, icon.height as usize],
            &icon.rgba,
        );
        let logo = cc
            .egui_ctx
            .load_texture("voxel-ink-logo", logo_image, TextureOptions::LINEAR);
        let gpu_renderer_available = cc.wgpu_render_state.is_some();
        let (target_format, adapter_name, leak_compute_supported) =
            cc.wgpu_render_state.as_ref().map_or_else(
                || {
                    (
                        wgpu::TextureFormat::Bgra8UnormSrgb,
                        "GPU unavailable in UI test harness".to_owned(),
                        false,
                    )
                },
                |state| {
                    let info = state.adapter.get_info();
                    tracing::info!(
                        adapter = %info.name,
                        backend = ?info.backend,
                        device_type = ?info.device_type,
                        driver = %info.driver,
                        "selected graphics adapter"
                    );
                    (
                        state.target_format,
                        format!("{} ({:?})", info.name, info.backend),
                        leak_compute_supported(&state.adapter),
                    )
                },
            );
        let engine = EngineHandle::spawn(cc.egui_ctx.clone());
        let scene = SceneBridge::default();
        scene.set_repaint_context(cc.egui_ctx.clone());
        let mut app = Self {
            egui_ctx: cc.egui_ctx.clone(),
            engine,
            epoch: 0,
            summary: None,
            slices: HashMap::new(),
            textures: HashMap::new(),
            slice_revision: 0,
            slice_preview_generation: 0,
            brush_preview_generation: 0,
            last_preview_request: None,
            brush_preview_kind: None,
            brush_preview_target: None,
            brush_preview_voxels: Vec::new(),
            pending_preview: None,
            deferred_bridge_release: None,
            bridge_anchor: None,
            logo,
            scene,
            target_format,
            adapter_name,
            gpu_renderer_available,
            leak_compute_supported,
            tool: Tool::Inspect,
            brush_shape: BrushShape::Round,
            brush_depth: BrushDepth::Slice,
            brush_size_unit: BrushSizeUnit::Voxels,
            brush_voxel_diameter: 5,
            brush_millimeters: 3.0,
            active_slice: SliceAxis::Axial,
            slice_views: [SliceAxis::Axial, SliceAxis::Coronal, SliceAxis::Sagittal]
                .into_iter()
                .map(|axis| (axis, SliceViewState::default()))
                .collect(),
            busy: HashMap::new(),
            pending_saves: HashMap::new(),
            prompt: None,
            error_message: None,
            preview_notice: None,
            bridge_notice: None,
            mesh_preview_failed: false,
            leak_light_requested: false,
            leak_light_reach: 1.0,
            leak_light_status: LeakLightStatus::Off,
            dialog: None,
            dialog_copy_request: None,
            allow_exit: false,
            forced_colors,
            reduced_motion,
            stroke: None,
            bridge_commit: None,
            next_edit_id: 1,
            pane_keyboard_focus: false,
            fly_captured: false,
            fly_primary_suppressed: false,
            suppress_fly_vertical_this_frame: false,
            maximized_pane: None,
            workspace_column_ratio: 0.5,
            workspace_row_ratio: 0.5,
            adding_label: false,
            new_label_id: 2,
            new_label_name: String::new(),
            label_text_edit_focused: false,
        };
        if let Some(path) = initial_path {
            match app.engine.start_load(path) {
                Ok(job_id) => {
                    app.busy.insert(job_id, BusyKind::Loading);
                }
                Err(error) => app.error_message = Some(error.to_string()),
            }
        }
        app
    }

    fn capture_fly_cursor(&mut self, ctx: &egui::Context) {
        if self.fly_captured {
            return;
        }
        self.fly_captured = true;
        self.fly_primary_suppressed = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(
            egui::viewport::CursorGrab::Locked,
        ));
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(false));
        ctx.set_cursor_icon(egui::CursorIcon::None);
        ctx.request_repaint();
    }

    fn release_fly_cursor(&mut self, ctx: &egui::Context) {
        if !self.fly_captured {
            return;
        }
        self.fly_captured = false;
        self.fly_primary_suppressed = false;
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(
            egui::viewport::CursorGrab::None,
        ));
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(true));
        ctx.request_repaint();
    }

    fn cancel_edit_and_release_fly(&mut self, ctx: &egui::Context) {
        if self.has_edit_interaction() {
            self.cancel_edit_interaction();
        }
        self.release_fly_cursor(ctx);
    }

    fn enforce_fly_capture_invariants(&mut self, ctx: &egui::Context) {
        let focused = ctx.input(|input| input.focused);
        let must_release = self.fly_captured
            && (!focused
                || self.dialog.is_some()
                || self.prompt.is_some()
                || self.error_message.is_some()
                || self.summary.is_none()
                || self.scene.view_mode() != VolumeViewMode::Fly
                || self.allow_exit);
        if must_release {
            self.cancel_edit_and_release_fly(ctx);
        } else if self.fly_captured {
            ctx.set_cursor_icon(egui::CursorIcon::None);
        }
    }

    fn select_volume_view_mode(&mut self, ctx: &egui::Context, mode: VolumeViewMode) {
        if self.scene.view_mode() == mode {
            return;
        }
        self.cancel_edit_interaction();
        self.release_fly_cursor(ctx);
        self.scene.set_view_mode(mode);
        ctx.request_repaint();
    }

    fn process_engine_events(&mut self, ctx: &egui::Context) {
        let mut exhausted_budget = true;
        let mut slice_texture_uploads = PendingSliceTextureUploads::default();
        for _ in 0..MAX_ENGINE_EVENTS_PER_FRAME {
            let Some(event) = self.engine.try_event() else {
                exhausted_budget = false;
                break;
            };
            match event {
                EngineEvent::Busy {
                    job_id,
                    kind,
                    active,
                } => {
                    if active {
                        self.busy.insert(job_id, kind);
                    } else {
                        self.busy.remove(&job_id);
                        if let Some(request) = self.pending_saves.remove(&job_id) {
                            self.restore_save_prompt(request);
                        }
                    }
                }
                EngineEvent::Error {
                    job_id,
                    message,
                    source_changed,
                } => {
                    let request = job_id.and_then(|id| self.pending_saves.remove(&id));
                    if source_changed {
                        if let Some(request) = request {
                            self.prompt = Some(Prompt::SourceChanged(SaveRequest {
                                restore_prompt: SavePromptKind::SourceChanged,
                                ..request
                            }));
                        }
                    } else if let Some(request) = request {
                        self.restore_save_prompt(request);
                    }
                    self.error_message = Some(message);
                    self.cancel_edit_and_release_fly(ctx);
                }
                EngineEvent::EditFinished { epoch, edit_id, .. } if epoch == self.epoch => {
                    if self
                        .stroke
                        .as_ref()
                        .is_some_and(|stroke| stroke.edit_id == edit_id)
                    {
                        self.stroke = None;
                    }
                    if self
                        .bridge_commit
                        .as_ref()
                        .is_some_and(|commit| commit.edit_id == edit_id)
                    {
                        self.bridge_commit = None;
                    }
                }
                EngineEvent::DocumentReplaced {
                    epoch,
                    summary,
                    slices,
                } => {
                    self.release_fly_cursor(ctx);
                    self.leak_light_reach = default_leak_light_reach(&summary);
                    self.scene.set_leak_light_reach(self.leak_light_reach);
                    self.leak_light_requested = false;
                    self.leak_light_status = LeakLightStatus::Off;
                    self.scene.set_leak_light(false);
                    self.brush_size_unit = if summary.units == SpatialUnits::Unknown {
                        BrushSizeUnit::Voxels
                    } else {
                        BrushSizeUnit::Millimeters
                    };
                    self.epoch = epoch;
                    self.slice_revision = summary.revision;
                    self.slice_preview_generation = 0;
                    self.brush_preview_generation = 0;
                    self.last_preview_request = None;
                    self.brush_preview_kind = None;
                    self.brush_preview_target = None;
                    self.brush_preview_voxels.clear();
                    self.pending_preview = None;
                    self.deferred_bridge_release = None;
                    self.bridge_anchor = None;
                    self.summary = Some(summary);
                    self.adding_label = false;
                    self.new_label_name.clear();
                    self.label_text_edit_focused = false;
                    if let Some(summary) = &self.summary {
                        self.scene.set_label_palette(gpu_palette_from_summary(
                            &summary.labels,
                            summary.is_multilabel,
                        ));
                        self.scene.set_visible_labels(summary.visible_mask());
                    }
                    self.stroke = None;
                    self.bridge_commit = None;
                    self.maximized_pane = None;
                    for view in self.slice_views.values_mut() {
                        view.reset();
                    }
                    self.replace_slices(slices, &mut slice_texture_uploads);
                    self.preview_notice = None;
                    self.bridge_notice = None;
                    self.mesh_preview_failed = false;
                }
                EngineEvent::DocumentClosed { epoch } => {
                    self.release_fly_cursor(ctx);
                    self.epoch = epoch;
                    self.summary = None;
                    self.adding_label = false;
                    self.new_label_name.clear();
                    self.label_text_edit_focused = false;
                    self.slices.clear();
                    self.textures.clear();
                    slice_texture_uploads.clear();
                    self.slice_revision = 0;
                    self.slice_preview_generation = 0;
                    self.brush_preview_generation = 0;
                    self.last_preview_request = None;
                    self.brush_preview_kind = None;
                    self.brush_preview_target = None;
                    self.brush_preview_voxels.clear();
                    self.pending_preview = None;
                    self.deferred_bridge_release = None;
                    self.bridge_anchor = None;
                    self.stroke = None;
                    self.bridge_commit = None;
                    self.maximized_pane = None;
                    for view in self.slice_views.values_mut() {
                        view.reset();
                    }
                    self.scene.clear();
                    self.leak_light_requested = false;
                    self.leak_light_status = LeakLightStatus::Off;
                    self.scene.set_leak_light(false);
                    self.preview_notice = None;
                    self.bridge_notice = None;
                    self.mesh_preview_failed = false;
                }
                EngineEvent::Summary { epoch, summary } if epoch == self.epoch => {
                    let revision_changed = self
                        .summary
                        .as_ref()
                        .is_some_and(|current| current.revision != summary.revision);
                    let display_changed = self.summary.as_ref().is_none_or(|current| {
                        current.is_multilabel != summary.is_multilabel
                            || label_display_changed(&current.labels, &summary.labels)
                    });
                    let edit_policy_changed = self.summary.as_ref().is_some_and(|current| {
                        current.active_label != summary.active_label
                            || current.protect_other_labels != summary.protect_other_labels
                    });
                    self.summary = Some(summary);
                    if display_changed && let Some(summary) = &self.summary {
                        self.scene.set_label_palette(gpu_palette_from_summary(
                            &summary.labels,
                            summary.is_multilabel,
                        ));
                        self.scene.set_visible_labels(summary.visible_mask());
                        for axis in [SliceAxis::Axial, SliceAxis::Coronal, SliceAxis::Sagittal] {
                            if self.slices.contains_key(&axis) {
                                slice_texture_uploads.full(axis);
                            }
                        }
                    }
                    if revision_changed || display_changed || edit_policy_changed {
                        if revision_changed {
                            self.preview_notice = None;
                            self.bridge_notice = None;
                            self.pending_preview = None;
                            self.deferred_bridge_release = None;
                            self.bridge_anchor = None;
                        }
                        self.brush_preview_generation =
                            self.brush_preview_generation.saturating_add(1);
                        self.engine.cancel_preview();
                        self.last_preview_request = None;
                        self.brush_preview_target = None;
                        self.brush_preview_voxels.clear();
                        self.brush_preview_kind = None;
                        self.refresh_scene_brush_preview(epoch, self.summary_revision());
                    }
                }
                EngineEvent::SlicesReplaced {
                    epoch,
                    revision,
                    slices,
                } if epoch == self.epoch
                    && self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.revision == revision) =>
                {
                    self.slice_revision = revision;
                    self.slice_preview_generation = 0;
                    self.last_preview_request = None;
                    self.brush_preview_target = None;
                    self.brush_preview_voxels.clear();
                    self.brush_preview_kind = None;
                    self.refresh_scene_brush_preview(epoch, revision);
                    self.replace_slices(slices, &mut slice_texture_uploads);
                }
                EngineEvent::SlicePatch {
                    epoch,
                    revision,
                    preview_generation,
                    patch,
                } if epoch == self.epoch
                    && self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.revision == revision)
                    && (revision != self.slice_revision
                        || preview_generation >= self.slice_preview_generation) =>
                {
                    if revision != self.slice_revision {
                        self.slice_revision = revision;
                        self.slice_preview_generation = 0;
                    }
                    self.slice_preview_generation = preview_generation;
                    if let Some(region) = self.apply_slice_patch(&patch) {
                        slice_texture_uploads.patch(region);
                    }
                }
                EngineEvent::BrushPreview {
                    epoch,
                    revision,
                    generation,
                    tool,
                    target,
                    voxels,
                } if epoch == self.epoch
                    && generation == self.brush_preview_generation
                    && self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.revision == revision) =>
                {
                    self.accept_brush_preview(epoch, revision, generation, tool, target, voxels);
                }
                EngineEvent::BrushPreviewFailed {
                    epoch,
                    revision,
                    generation,
                    message,
                } if epoch == self.epoch
                    && generation == self.brush_preview_generation
                    && self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.revision == revision) =>
                {
                    self.handle_brush_preview_failure(generation, message);
                }
                EngineEvent::BrushPreviewLimited {
                    epoch,
                    revision,
                    generation,
                    target,
                } if epoch == self.epoch
                    && generation == self.brush_preview_generation
                    && self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.revision == revision) =>
                {
                    self.handle_brush_preview_limited(epoch, revision, generation, target);
                }
                EngineEvent::BridgeCommitRejected {
                    epoch,
                    edit_id,
                    message,
                } if epoch == self.epoch
                    && self
                        .bridge_commit
                        .as_ref()
                        .is_some_and(|commit| commit.edit_id == edit_id) =>
                {
                    self.bridge_notice = Some(message);
                    self.egui_ctx.request_repaint();
                }
                EngineEvent::Saved {
                    job_id,
                    mode: _,
                    summary,
                } => {
                    self.summary = Some(summary);
                    self.prompt = None;
                    if let Some(request) = self.pending_saves.remove(&job_id)
                        && let Some(action) = request.after
                    {
                        if request.mode == SaveMode::Copy {
                            self.prompt = Some(Prompt::Unsaved(action));
                        } else {
                            self.execute_guard(action);
                        }
                    }
                }
                EngineEvent::CavitiesFilled {
                    epoch,
                    revision: _,
                    added_voxels,
                } if epoch == self.epoch => {
                    self.preview_notice = Some(if added_voxels == 0 {
                        "No enclosed cavities found — the interior is already filled, or an opening still reaches the outside".into()
                    } else {
                        cavities_filled_notice(self.summary.as_ref(), added_voxels)
                    });
                }
                EngineEvent::MeshReset {
                    epoch,
                    revision,
                    dimensions,
                    index_to_world,
                    world_to_index,
                    occupancy,
                } => {
                    self.mesh_preview_failed = false;
                    self.scene.reset(
                        epoch,
                        revision,
                        dimensions,
                        index_to_world,
                        world_to_index,
                        occupancy,
                    );
                }
                EngineEvent::MeshInvalidated {
                    epoch,
                    revision,
                    chunks,
                } => {
                    self.scene.invalidate(epoch, revision, chunks);
                }
                EngineEvent::MeshChunk {
                    tag,
                    quads,
                    priority,
                } => {
                    self.scene.insert_chunk(tag, quads, priority);
                }
                EngineEvent::LeakDistanceField {
                    epoch,
                    revision,
                    generation,
                    field,
                } => {
                    self.scene
                        .set_leak_distance_field(epoch, revision, generation, field);
                }
                EngineEvent::LeakLightStatus {
                    epoch,
                    revision,
                    status,
                } if epoch == self.epoch
                    && self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.revision == revision) =>
                {
                    if status == LeakLightStatus::Off {
                        self.leak_light_requested = false;
                    }
                    self.leak_light_status = status;
                    self.scene.set_leak_light(self.leak_light_requested);
                    if matches!(status, LeakLightStatus::Ready { degraded: true }) {
                        self.preview_notice = Some(
                            "Leak light kept exact connectivity but simplified its brightness gradient at the memory limit."
                                .into(),
                        );
                    }
                }
                EngineEvent::PreviewTooComplex { epoch, .. } if epoch == self.epoch => {
                    self.mesh_preview_failed = true;
                }
                _ => {}
            }
        }
        self.flush_slice_texture_uploads(ctx, slice_texture_uploads);
        if exhausted_budget {
            ctx.request_repaint();
        }
        if !self.has_edit_interaction()
            && self.scene.take_remesh_request()
            && self.summary.is_some()
        {
            let _ = self.send_command(EngineCommand::RebuildPreview);
        }
        if let Some(message) = self.scene.take_highlight_failure() {
            self.error_message = Some(message.to_string());
        }
    }

    fn process_dialog(&mut self) {
        let result = self
            .dialog
            .as_ref()
            .and_then(|(_, receiver)| receiver.try_recv().ok());
        let Some(path) = result else {
            return;
        };
        let purpose = self.dialog.take().map(|(purpose, _)| purpose);
        let Some(path) = path else {
            if matches!(purpose, Some(DialogPurpose::SaveCopy)) {
                self.dialog_copy_request = None;
            }
            return;
        };
        match purpose {
            Some(DialogPurpose::Open) => {
                self.cancel_edit_interaction();
                match self.engine.start_load(path) {
                    Ok(job_id) => {
                        self.busy.insert(job_id, BusyKind::Loading);
                    }
                    Err(error) => self.error_message = Some(error.to_string()),
                }
            }
            Some(DialogPurpose::SaveAs) => {
                let request = SaveRequest {
                    destination: path,
                    mode: SaveMode::SaveAs,
                    after: None,
                    restore_prompt: SavePromptKind::None,
                };
                if self
                    .summary
                    .as_ref()
                    .is_some_and(|summary| summary.normalized_non_binary)
                {
                    self.prompt = Some(Prompt::Normalized(SaveRequest {
                        restore_prompt: SavePromptKind::Normalized,
                        ..request
                    }));
                } else {
                    self.start_save(request);
                }
            }
            Some(DialogPurpose::SaveCopy) => {
                self.prompt = None;
                let original = self.dialog_copy_request.take();
                self.start_save(SaveRequest {
                    destination: path,
                    mode: SaveMode::Copy,
                    after: original.as_ref().and_then(|request| request.after),
                    restore_prompt: original
                        .map_or(SavePromptKind::None, |request| request.restore_prompt),
                });
            }
            None => {}
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.shortcuts_blocked() {
            return;
        }
        if self.fly_captured && consume_fly_key(ctx, egui::Key::Escape) {
            self.cancel_edit_and_release_fly(ctx);
            return;
        }
        let has_edit_interaction = self.has_edit_interaction();
        if (has_edit_interaction || self.maximized_pane.is_some())
            && ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
        {
            if has_edit_interaction {
                self.cancel_edit_interaction();
            } else {
                self.set_maximized_pane(None);
            }
            ctx.request_repaint();
        }
        if self.fly_captured {
            for (modifiers, key) in [
                (egui::Modifiers::COMMAND, egui::Key::O),
                (COMMAND_SHIFT, egui::Key::S),
                (egui::Modifiers::COMMAND, egui::Key::S),
                (egui::Modifiers::COMMAND, egui::Key::W),
            ] {
                let _ = consume_shortcut(ctx, modifiers, key);
            }
        }
        let open = consume_shortcut(ctx, egui::Modifiers::COMMAND, egui::Key::O);
        let save_as = consume_shortcut(ctx, COMMAND_SHIFT, egui::Key::S);
        let save = consume_shortcut(ctx, egui::Modifiers::COMMAND, egui::Key::S);
        let close = consume_shortcut(ctx, egui::Modifiers::COMMAND, egui::Key::W);
        let redo_shift = consume_shortcut(ctx, COMMAND_SHIFT, egui::Key::Z);
        let undo = consume_shortcut(ctx, egui::Modifiers::COMMAND, egui::Key::Z);
        let redo_y = consume_shortcut(ctx, egui::Modifiers::COMMAND, egui::Key::Y);
        let edit_commands_ready = !self.has_edit_interaction();
        if open && edit_commands_ready {
            self.guard_or_execute(GuardAction::OpenDialog);
        }
        if save_as && edit_commands_ready {
            self.open_save_dialog(DialogPurpose::SaveAs);
        } else if save && edit_commands_ready {
            self.request_overwrite(None);
        }
        if close && edit_commands_ready {
            self.guard_or_execute(GuardAction::CloseDocument);
        }
        if (redo_shift || redo_y) && edit_commands_ready {
            self.clear_brush_preview();
            let _ = self.send_command(EngineCommand::Redo);
        } else if undo && edit_commands_ready {
            self.clear_brush_preview();
            let _ = self.send_command(EngineCommand::Undo);
        }
        if self.fly_captured {
            return;
        }
        if !self.has_edit_interaction()
            && (self.pane_keyboard_focus || !ctx.egui_wants_keyboard_input())
        {
            self.handle_cursor_keys(ctx);
        }
    }

    fn shortcuts_blocked(&self) -> bool {
        self.prompt.is_some()
            || self.error_message.is_some()
            || !self.busy.is_empty()
            || self.dialog.is_some()
    }

    fn text_input_focused(&self) -> bool {
        !self.fly_captured
            && (self.label_text_edit_focused
                || self.adding_label && self.egui_ctx.egui_wants_keyboard_input())
    }

    fn handle_tool_shortcuts(&mut self, ctx: &egui::Context) {
        let previous_tool = self.tool;
        let fly_captured = self.fly_captured;
        let consume_tool = |key| {
            if fly_captured {
                consume_fly_key(ctx, key)
            } else {
                ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, key))
            }
        };
        if consume_tool(egui::Key::I) {
            self.tool = Tool::Inspect;
        }
        if consume_tool(egui::Key::B) {
            self.tool = Tool::Paint;
        }
        if consume_tool(egui::Key::E) {
            self.tool = Tool::Erase;
        }
        if consume_tool(egui::Key::L) {
            self.tool = Tool::Bridge;
        }
        if self.tool != previous_tool {
            self.cancel_edit_interaction();
        }
    }

    fn handle_setting_shortcuts(&mut self, ctx: &egui::Context) {
        let fly_captured = self.fly_captured;
        if consume_setting_key(ctx, egui::Key::V, fly_captured, false) {
            self.scene.set_voxel_seams(!self.scene.voxel_seams());
        }
        if self.summary.is_some() && consume_setting_key(ctx, egui::Key::C, fly_captured, false) {
            self.configure_leak_light(!self.leak_light_requested);
        }
        if fly_captured && consume_setting_key(ctx, egui::Key::Home, true, false) {
            self.scene.reset_view();
        }
        if self.summary.is_none() || self.tool == Tool::Inspect {
            return;
        }

        for (key, shortcut) in [
            (egui::Key::R, BrushSettingShortcut::Shape(BrushShape::Round)),
            (
                egui::Key::Q,
                BrushSettingShortcut::Shape(BrushShape::Square),
            ),
            (
                egui::Key::Num1,
                BrushSettingShortcut::Depth(BrushDepth::Slice),
            ),
            (
                egui::Key::Num3,
                BrushSettingShortcut::Depth(BrushDepth::Volume),
            ),
            (egui::Key::U, BrushSettingShortcut::ToggleSizeUnit),
            (egui::Key::Minus, BrushSettingShortcut::AdjustDiameter(-1)),
        ] {
            if consume_setting_key(ctx, key, fly_captured, false) {
                self.apply_brush_setting_shortcut(shortcut);
            }
        }
        if consume_setting_key(ctx, egui::Key::Plus, fly_captured, true) {
            self.suppress_fly_vertical_this_frame = ctx.input(|input| input.modifiers.shift);
            self.apply_brush_setting_shortcut(BrushSettingShortcut::AdjustDiameter(1));
        }
    }

    fn configure_leak_light(&mut self, enabled: bool) {
        self.scene.set_leak_light(enabled);
        self.leak_light_requested = enabled;
        self.leak_light_status = if enabled {
            LeakLightStatus::Computing
        } else {
            LeakLightStatus::Off
        };
        if let Err(error) = self
            .engine
            .send(EngineCommand::ConfigureLeakLight { enabled })
        {
            self.leak_light_requested = false;
            self.leak_light_status = LeakLightStatus::Off;
            self.error_message = Some(error.to_string());
        }
    }

    fn apply_brush_setting_shortcut(&mut self, shortcut: BrushSettingShortcut) {
        let changed = match shortcut {
            BrushSettingShortcut::Shape(shape) => {
                if self.brush_shape == shape {
                    false
                } else {
                    self.brush_shape = shape;
                    true
                }
            }
            BrushSettingShortcut::Depth(depth) => {
                if self.brush_depth == depth {
                    false
                } else {
                    self.brush_depth = depth;
                    true
                }
            }
            BrushSettingShortcut::ToggleSizeUnit => {
                let has_physical_units = self
                    .summary
                    .as_ref()
                    .is_some_and(|summary| summary.units != SpatialUnits::Unknown);
                if !has_physical_units {
                    self.brush_size_unit = BrushSizeUnit::Voxels;
                    self.preview_notice = Some(
                        "Millimetre brush sizing is unavailable because this volume has no physical units."
                            .into(),
                    );
                    self.egui_ctx.request_repaint();
                    return;
                }
                self.brush_size_unit = match self.brush_size_unit {
                    BrushSizeUnit::Voxels => BrushSizeUnit::Millimeters,
                    BrushSizeUnit::Millimeters => BrushSizeUnit::Voxels,
                };
                true
            }
            BrushSettingShortcut::AdjustDiameter(direction) => match self.brush_size_unit {
                BrushSizeUnit::Voxels => {
                    let next = adjusted_voxel_diameter(self.brush_voxel_diameter, direction);
                    if next == self.brush_voxel_diameter {
                        false
                    } else {
                        self.brush_voxel_diameter = next;
                        true
                    }
                }
                BrushSizeUnit::Millimeters => {
                    let next = adjusted_millimetre_diameter(self.brush_millimeters, direction);
                    if (next - self.brush_millimeters).abs() <= f32::EPSILON {
                        false
                    } else {
                        self.brush_millimeters = next;
                        true
                    }
                }
            },
        };
        if !changed {
            return;
        }
        if self.has_edit_interaction() {
            self.preview_notice = Some("Brush setting updated for the next stroke.".into());
        } else {
            self.clear_brush_preview();
        }
        self.egui_ctx.request_repaint();
    }

    fn handle_cursor_keys(&mut self, ctx: &egui::Context) {
        let Some(summary) = self.summary.as_ref() else {
            return;
        };
        let mut cursor = summary.cursor;
        let varying = match self.active_slice {
            SliceAxis::Axial => [0, 1],
            SliceAxis::Coronal => [0, 2],
            SliceAxis::Sagittal => [1, 2],
        };
        let normal = self.active_slice.normal_axis();
        let mut moved = false;
        for (key, axis, delta) in [
            (egui::Key::ArrowLeft, varying[0], -1_i32),
            (egui::Key::ArrowRight, varying[0], 1),
            (egui::Key::ArrowUp, varying[1], 1),
            (egui::Key::ArrowDown, varying[1], -1),
            (egui::Key::PageUp, normal, 1),
            (egui::Key::PageDown, normal, -1),
        ] {
            if ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, key)) {
                cursor[axis] = if delta > 0 {
                    (cursor[axis] + 1).min(summary.dimensions[axis] - 1)
                } else {
                    cursor[axis].saturating_sub(1)
                };
                moved = true;
            }
        }
        if moved {
            let _ = self.send_command(EngineCommand::SetCursor(cursor));
        }
        let edit = ctx.input_mut(|input| {
            input.consume_key(egui::Modifiers::NONE, egui::Key::Space)
                || input.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
        });
        if edit && matches!(self.tool, Tool::Paint | Tool::Erase) {
            let space = StrokeSpace::Slice(self.active_slice);
            let sample = PointerSample::Slice {
                axis: self.active_slice,
                voxel: cursor,
            };
            if self.begin_stroke(self.tool, self.brush_spec(), space, sample) {
                let _ = self.complete_active_stroke(None);
            }
        }
    }

    fn toolbar(&mut self, root: &mut egui::Ui) {
        let surface = self.surface_color();
        egui::Panel::top("voxel-ink-toolbar")
            .frame(
                egui::Frame::new()
                    .fill(surface)
                    .stroke(egui::Stroke::NONE)
                    .inner_margin(egui::Margin::symmetric(10, 7)),
            )
            .show_separator_line(true)
            .show(root, |ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Image::new(&self.logo)
                            .fit_to_exact_size(Vec2::splat(28.0))
                            .alt_text("VoxelInk logo"),
                    );
                    ui.label(egui::RichText::new("VoxelInk").size(18.0).strong());
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(2.0);
                    let edit_commands_ready = !self.has_edit_interaction();
                    if ui
                        .add_enabled(
                            self.busy.is_empty() && edit_commands_ready,
                            egui::Button::new("Open…"),
                        )
                        .on_hover_text(format!("Open volume ({CMD_KEY}+O)"))
                        .clicked()
                    {
                        self.guard_or_execute(GuardAction::OpenDialog);
                    }
                    let has_document = self.summary.is_some();
                    let ready = has_document && self.busy.is_empty() && edit_commands_ready;
                    if ui
                        .add_enabled(ready, egui::Button::new("Save"))
                        .on_hover_text(format!("Save ({CMD_KEY}+S)"))
                        .clicked()
                    {
                        self.request_overwrite(None);
                    }
                    if ui
                        .add_enabled(ready, egui::Button::new("Save As…"))
                        .on_hover_text(format!("Save As ({CMD_KEY}+Shift+S)"))
                        .clicked()
                    {
                        self.open_save_dialog(DialogPurpose::SaveAs);
                    }
                    if ui
                        .add_enabled(ready, egui::Button::new("Close"))
                        .on_hover_text(format!("Close volume ({CMD_KEY}+W)"))
                        .clicked()
                    {
                        self.guard_or_execute(GuardAction::CloseDocument);
                    }
                    ui.add_space(2.0);
                    ui.separator();
                    ui.add_space(2.0);
                    let can_undo = self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.can_undo);
                    let can_redo = self
                        .summary
                        .as_ref()
                        .is_some_and(|summary| summary.can_redo);
                    if ui
                        .add_enabled(ready && can_undo, egui::Button::new("Undo"))
                        .on_hover_text(format!("Undo ({CMD_KEY}+Z)"))
                        .clicked()
                    {
                        self.clear_brush_preview();
                        let _ = self.send_command(EngineCommand::Undo);
                    }
                    if ui
                        .add_enabled(ready && can_redo, egui::Button::new("Redo"))
                        .on_hover_text(format!("Redo ({CMD_KEY}+Shift+Z or {CMD_KEY}+Y)"))
                        .clicked()
                    {
                        self.clear_brush_preview();
                        let _ = self.send_command(EngineCommand::Redo);
                    }
                    if let Some(summary) = &self.summary {
                        ui.add_space(8.0);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let text = if summary.is_dirty() {
                                egui::RichText::new(format!(
                                    "{}  • modified",
                                    display_name(&summary.source_path)
                                ))
                                .color(YELLOW)
                            } else {
                                egui::RichText::new(display_name(&summary.source_path)).color(MUTED)
                            };
                            egui::Frame::new()
                                .fill(self.background_color())
                                .stroke(egui::Stroke::new(1.0, self.line_color()))
                                .corner_radius(CONTROL_RADIUS)
                                .inner_margin(egui::Margin::symmetric(9, 5))
                                .show(ui, |ui| {
                                    ui.add(egui::Label::new(text).truncate());
                                });
                        });
                    }
                });
            });
    }

    fn repair_panel(&mut self, root: &mut egui::Ui) {
        let surface = self.surface_color();
        let maximum_width = (root.available_width() * REPAIR_PANEL_MAX_WINDOW_FRACTION)
            .clamp(REPAIR_PANEL_MIN_WIDTH, REPAIR_PANEL_ABSOLUTE_MAX_WIDTH);
        let panel = egui::Panel::left("voxel-ink-repair-panel")
            .default_size(REPAIR_PANEL_DEFAULT_WIDTH)
            .min_size(REPAIR_PANEL_MIN_WIDTH)
            .max_size(maximum_width)
            .resizable(true)
            .frame(
                egui::Frame::new()
                    .fill(surface)
                    .stroke(egui::Stroke::NONE)
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(root, |ui| {
                let content_style = ui.style().clone();
                let scroll_bar_style = repair_scroll_bar_style(ui.style(), self.forced_colors);
                ui.set_style(scroll_bar_style);
                egui::ScrollArea::vertical()
                    .id_salt("voxel-ink-repair-scroll")
                    .auto_shrink([false, false])
                    .content_margin(egui::Margin::ZERO)
                    .show(ui, |ui| {
                        // The parent keeps the scrollbar-specific widget colors; controls
                        // inside the scrolling content retain the application theme.
                        ui.set_style(content_style);
                        let has_document = self.summary.is_some();
                        let ready = has_document
                            && self.busy.is_empty()
                            && !self.has_edit_interaction();
                        ui.heading("Repair volume");
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(
                                    "Choose the repair workflow that fits the volume.",
                                )
                                .color(MUTED),
                            )
                            .wrap(),
                        );
                        ui.add_space(12.0);

                        let card_width = ui.available_width();
                        let card = egui::Frame::new()
                            .fill(self.background_color())
                            .stroke(egui::Stroke::new(1.0, self.line_color()))
                            .corner_radius(CARD_RADIUS)
                            .inner_margin(egui::Margin::same(12));
                        let seal_card = card.show(ui, |ui| {
                            ui.set_width(
                                (card_width - card.total_margin().sum().x).max(1.0),
                            );
                            ui.strong("Seal openings");
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new("Paint missing voxels or bridge gaps.")
                                        .color(MUTED),
                                )
                                .wrap(),
                            );
                            ui.add_space(10.0);

                            let previous_tool = self.tool;
                            ui.add_enabled_ui(self.busy.is_empty(), |ui| {
                                ui.columns(2, |columns| {
                                    if selection_button(
                                        &mut columns[0],
                                        "Inspect (I)",
                                        self.tool == Tool::Inspect,
                                        tool_accent(Tool::Inspect),
                                        self.forced_colors,
                                    )
                                    .on_hover_text(
                                        "Move through slices and rotate or pan the 3D view",
                                    )
                                    .clicked()
                                    {
                                        self.tool = Tool::Inspect;
                                    }
                                    if selection_button(
                                        &mut columns[1],
                                        "Paint (B)",
                                        self.tool == Tool::Paint,
                                        tool_accent(Tool::Paint),
                                        self.forced_colors,
                                    )
                                    .on_hover_text("Fill the highlighted voxels")
                                    .clicked()
                                    {
                                        self.tool = Tool::Paint;
                                    }
                                });
                                ui.add_space(6.0);
                                ui.columns(2, |columns| {
                                    if selection_button(
                                        &mut columns[0],
                                        "Erase (E)",
                                        self.tool == Tool::Erase,
                                        tool_accent(Tool::Erase),
                                        self.forced_colors,
                                    )
                                    .on_hover_text("Remove the highlighted voxels")
                                    .clicked()
                                    {
                                        self.tool = Tool::Erase;
                                    }
                                    if selection_button(
                                        &mut columns[1],
                                        "Bridge (L)",
                                        self.tool == Tool::Bridge,
                                        tool_accent(Tool::Bridge),
                                        self.forced_colors,
                                    )
                                    .on_hover_text(
                                        "Drag between two points to add one solid connection",
                                    )
                                    .clicked()
                                    {
                                        self.tool = Tool::Bridge;
                                    }
                                });
                            });
                            if self.tool != previous_tool {
                                self.cancel_edit_interaction();
                            }

                            if self.tool != Tool::Inspect {
                                let brush_accent = tool_accent(self.tool);
                                ui.add_space(12.0);
                                ui.separator();
                                ui.add_space(8.0);
                                ui.add_enabled_ui(ready, |ui| {
                                    if !self.forced_colors {
                                        let visuals = ui.visuals_mut();
                                        visuals.selection.bg_fill = brush_accent;
                                        visuals.widgets.hovered.bg_stroke =
                                            egui::Stroke::new(1.0, brush_accent);
                                        visuals.widgets.active.bg_fill = brush_accent;
                                    }
                                    ui.label(egui::RichText::new("Shape").small().strong());
                                    ui.columns(2, |columns| {
                                        if selection_button(
                                            &mut columns[0],
                                            "Round (R)",
                                            self.brush_shape == BrushShape::Round,
                                            brush_accent,
                                            self.forced_colors,
                                        )
                                        .clicked()
                                        {
                                            self.brush_shape = BrushShape::Round;
                                        }
                                        if selection_button(
                                            &mut columns[1],
                                            "Square (Q)",
                                            self.brush_shape == BrushShape::Square,
                                            brush_accent,
                                            self.forced_colors,
                                        )
                                        .clicked()
                                        {
                                            self.brush_shape = BrushShape::Square;
                                        }
                                    });
                                    ui.add_space(8.0);
                                    ui.label(egui::RichText::new("Depth").small().strong());
                                    ui.columns(2, |columns| {
                                        if selection_button(
                                            &mut columns[0],
                                            "One slice (1)",
                                            self.brush_depth == BrushDepth::Slice,
                                            brush_accent,
                                            self.forced_colors,
                                        )
                                        .clicked()
                                        {
                                            self.brush_depth = BrushDepth::Slice;
                                        }
                                        if selection_button(
                                            &mut columns[1],
                                            "3D volume (3)",
                                            self.brush_depth == BrushDepth::Volume,
                                            brush_accent,
                                            self.forced_colors,
                                        )
                                        .clicked()
                                        {
                                            self.brush_depth = BrushDepth::Volume;
                                        }
                                    });
                                    ui.label(
                                        egui::RichText::new(
                                            "Depth applies to slice views; 3D always uses a volume brush.",
                                        )
                                        .small()
                                        .color(MUTED),
                                    );
                                    ui.add_space(8.0);

                                    let has_physical_units = self
                                        .summary
                                        .as_ref()
                                        .is_some_and(|summary| summary.units != SpatialUnits::Unknown);
                                    if !has_physical_units {
                                        self.brush_size_unit = BrushSizeUnit::Voxels;
                                    }
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new("Size (U)").small().strong());
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.add_enabled_ui(has_physical_units, |ui| {
                                                    if compact_selection_button(
                                                        ui,
                                                        "mm",
                                                        self.brush_size_unit
                                                            == BrushSizeUnit::Millimeters,
                                                        brush_accent,
                                                        self.forced_colors,
                                                    )
                                                    .clicked()
                                                    {
                                                        self.brush_size_unit =
                                                            BrushSizeUnit::Millimeters;
                                                    }
                                                });
                                                if compact_selection_button(
                                                    ui,
                                                    "voxels",
                                                    self.brush_size_unit == BrushSizeUnit::Voxels,
                                                    brush_accent,
                                                    self.forced_colors,
                                                )
                                                .clicked()
                                                {
                                                    self.brush_size_unit = BrushSizeUnit::Voxels;
                                                }
                                            },
                                        );
                                    });
                                    match self.brush_size_unit {
                                        BrushSizeUnit::Voxels => {
                                            let label = ui.add(
                                                egui::Label::new(
                                                    "Brush diameter in voxels (- / +)",
                                                )
                                                .wrap(),
                                            );
                                            let mut changed = false;
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(
                                                    ui.available_width(),
                                                    CONTROL_MIN_HEIGHT,
                                                ),
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    changed |= ui
                                                        .add(
                                                            egui::DragValue::new(
                                                                &mut self.brush_voxel_diameter,
                                                            )
                                                            .range(
                                                                BrushSize::MIN_VOXELS
                                                                    ..=BrushSize::MAX_VOXELS,
                                                            )
                                                            .speed(2.0)
                                                            .suffix(" vox"),
                                                        )
                                                        .labelled_by(label.id)
                                                        .changed();
                                                    ui.spacing_mut().slider_width =
                                                        ui.available_width().max(1.0);
                                                    let slider = egui::Slider::new(
                                                        &mut self.brush_voxel_diameter,
                                                        BrushSize::MIN_VOXELS
                                                            ..=BrushSize::MAX_VOXELS,
                                                    )
                                                    .step_by(2.0)
                                                    .show_value(false);
                                                    changed |= ui
                                                        .add(slider)
                                                        .labelled_by(label.id)
                                                        .changed();
                                                },
                                            );
                                            if changed
                                                && self.brush_voxel_diameter.is_multiple_of(2)
                                            {
                                                self.brush_voxel_diameter = self
                                                    .brush_voxel_diameter
                                                    .saturating_add(1)
                                                    .min(BrushSize::MAX_VOXELS);
                                            }
                                        }
                                        BrushSizeUnit::Millimeters => {
                                            let label = ui.add(
                                                egui::Label::new(
                                                    "Brush diameter in millimetres (- / +)",
                                                )
                                                .wrap(),
                                            );
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(
                                                    ui.available_width(),
                                                    CONTROL_MIN_HEIGHT,
                                                ),
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    ui.add(
                                                        egui::DragValue::new(
                                                            &mut self.brush_millimeters,
                                                        )
                                                        .range(
                                                            BrushSize::MIN_MILLIMETERS
                                                                ..=BrushSize::MAX_MILLIMETERS,
                                                        )
                                                        .speed(0.5)
                                                        .fixed_decimals(1)
                                                        .suffix(" mm"),
                                                    )
                                                    .labelled_by(label.id);
                                                    ui.spacing_mut().slider_width =
                                                        ui.available_width().max(1.0);
                                                    ui.add(
                                                        egui::Slider::new(
                                                            &mut self.brush_millimeters,
                                                            BrushSize::MIN_MILLIMETERS
                                                                ..=BrushSize::MAX_MILLIMETERS,
                                                        )
                                                        .step_by(0.5)
                                                        .show_value(false),
                                                    )
                                                    .labelled_by(label.id);
                                                },
                                            );
                                        }
                                    }
                                });
                            }
                        });
                        seal_card.response.widget_info(|| {
                            egui::WidgetInfo::labeled(
                                egui::WidgetType::Other,
                                true,
                                "Seal openings workflow",
                            )
                        });

                        if self.summary.is_some() {
                            ui.add_space(10.0);
                            self.labels_card(ui, card, ready);
                        }

                        ui.add_space(10.0);
                        let card_width = ui.available_width();
                        let view_card = card.show(ui, |ui| {
                            ui.set_width(
                                (card_width - card.total_margin().sum().x).max(1.0),
                            );
                            ui.strong("3D view");
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(
                                        "Adjust flight movement, collision, and voxel surface detail.",
                                    )
                                    .color(MUTED),
                                )
                                .wrap(),
                            );
                            ui.add_space(10.0);

                            ui.label(egui::RichText::new("W/S movement").small().strong());
                            let movement_basis = self.scene.fly_movement_basis();
                            ui.columns(2, |columns| {
                                if selection_button(
                                    &mut columns[0],
                                    "Level",
                                    movement_basis == FlyMovementBasis::Level,
                                    TEAL,
                                    self.forced_colors,
                                )
                                .on_hover_text(
                                    "W/S follow camera yaw on world X/Y; A/D strafe on the same level plane",
                                )
                                .clicked()
                                {
                                    self.scene
                                        .set_fly_movement_basis(FlyMovementBasis::Level);
                                }
                                if selection_button(
                                    &mut columns[1],
                                    "Free flight",
                                    movement_basis == FlyMovementBasis::ViewRelative,
                                    TEAL,
                                    self.forced_colors,
                                )
                                .on_hover_text(
                                    "W/S follow the camera's full yaw-and-pitch direction; A/D stay level",
                                )
                                .clicked()
                                {
                                    self.scene
                                        .set_fly_movement_basis(FlyMovementBasis::ViewRelative);
                                }
                            });
                            let movement_help = match self.scene.fly_movement_basis() {
                                FlyMovementBasis::Level => {
                                    "Only Space/Shift change world-Z height."
                                }
                                FlyMovementBasis::ViewRelative => {
                                    "W/S can change height; Space/Shift move directly along world Z."
                                }
                            };
                            ui.label(egui::RichText::new(movement_help).small().color(MUTED));
                            ui.add_space(8.0);

                            let mut collide_with_voxels =
                                self.scene.fly_collision_mode() == FlyCollisionMode::SolidVoxels;
                            if ui
                                .checkbox(
                                    &mut collide_with_voxels,
                                    "Collide with solid voxels",
                                )
                                .on_hover_text(
                                    "Prevent the Fly camera from entering occupied voxels while allowing movement along their surfaces",
                                )
                                .changed()
                            {
                                self.scene.set_fly_collision_mode(if collide_with_voxels {
                                    FlyCollisionMode::SolidVoxels
                                } else {
                                    FlyCollisionMode::PassThrough
                                });
                            }
                            ui.label(
                                egui::RichText::new(
                                    "Off by default; collision affects Fly movement only.",
                                )
                                .small()
                                .color(MUTED),
                            );
                            ui.add_space(8.0);

                            let speed_label = ui.add(
                                egui::Label::new(
                                    egui::RichText::new("Flight speed").small().strong(),
                                )
                                .wrap(),
                            );
                            let remembered_speed = self.scene.fly_speed();
                            ui.add_enabled_ui(
                                ready && remembered_speed.is_some(),
                                |ui| {
                                    let mut speed = remembered_speed.unwrap_or(1.0);
                                    let [minimum, maximum] = self.scene.fly_speed_range();
                                    ui.spacing_mut().slider_width = ui.available_width().max(1.0);
                                    let response = ui
                                        .add(
                                            egui::Slider::new(&mut speed, minimum..=maximum)
                                                .logarithmic(true)
                                                .show_value(false),
                                        )
                                        .labelled_by(speed_label.id)
                                        .on_hover_text(
                                            "Movement speed in volume world units per second. The mouse wheel changes the same value while flying.",
                                        );
                                    if response.changed() {
                                        self.scene.set_fly_speed(speed);
                                    }
                                },
                            );
                            if remembered_speed.is_none() {
                                ui.label(
                                    egui::RichText::new(
                                        "Enter Fly once to initialize its viewpoint and speed.",
                                    )
                                    .small()
                                    .color(MUTED),
                                );
                            } else {
                                ui.label(
                                    egui::RichText::new(
                                        "The mouse wheel adjusts the same value while flying.",
                                    )
                                    .small()
                                    .color(MUTED),
                                );
                            }
                            ui.add_space(8.0);

                            let mut voxel_seams = self.scene.voxel_seams();
                            if ui
                                .checkbox(&mut voxel_seams, "Show voxel outlines (V)")
                                .on_hover_text(
                                    "Show antialiased voxel boundaries in both Orbit and Fly views",
                                )
                                .changed()
                            {
                                self.scene.set_voxel_seams(voxel_seams);
                            }

                            let mut leak_light = self.leak_light_requested;
                            if ui
                                .add_enabled(
                                    self.summary.is_some(),
                                    egui::Checkbox::new(
                                        &mut leak_light,
                                        "Show leak light (C)",
                                    ),
                                )
                                .on_hover_text(
                                    "Propagate outside light through face-connected empty voxels. Yellow is nearest outside; orange, crimson, and purple are progressively farther away. Black is sealed or fully faded. Natural and accidental openings are treated alike.",
                                )
                                .changed()
                            {
                                self.configure_leak_light(leak_light);
                            }
                            if self.leak_light_requested
                                && let Some(summary) = &self.summary
                            {
                                ui.add_space(6.0);
                                let label = ui.add(
                                    egui::Label::new(format!(
                                        "Light reach in {} (half-brightness distance)",
                                        leak_light_unit_label(summary.units)
                                    ))
                                    .wrap(),
                                );
                                let [minimum, maximum] = leak_light_reach_range(summary);
                                let mut reach_changed = false;
                                ui.allocate_ui_with_layout(
                                    egui::vec2(ui.available_width(), CONTROL_MIN_HEIGHT),
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let value_response = ui
                                            .add(
                                                egui::DragValue::new(
                                                    &mut self.leak_light_reach,
                                                )
                                                .range(minimum..=maximum)
                                                .speed((maximum - minimum) / 200.0),
                                            )
                                            .labelled_by(label.id)
                                            .on_hover_text(
                                                "Physical path distance over which propagated brightness halves",
                                            );
                                        reach_changed |= value_response.changed();

                                        ui.spacing_mut().slider_width =
                                            ui.available_width().max(1.0);
                                        let slider_response = ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut self.leak_light_reach,
                                                    minimum..=maximum,
                                                )
                                                .logarithmic(true)
                                                .show_value(false),
                                            )
                                            .labelled_by(label.id)
                                            .on_hover_text(
                                                "Physical path distance over which propagated brightness halves",
                                            );
                                        reach_changed |= slider_response.changed();
                                    },
                                );
                                if reach_changed {
                                    self.scene.set_leak_light_reach(self.leak_light_reach);
                                }
                                if self.gpu_renderer_available
                                    && matches!(
                                        self.leak_light_status,
                                        LeakLightStatus::Ready { .. }
                                    )
                                    && !self.scene.leak_distance_ready()
                                {
                                    ui.ctx().request_repaint();
                                }
                                let previous_available = self.scene.leak_distance_available();
                                let editing = self.stroke.is_some() || self.bridge_commit.is_some();
                                ui.label(
                                    egui::RichText::new(match self.leak_light_status {
                                        LeakLightStatus::Off => "Leak light is off.",
                                        _ if editing && previous_available => {
                                            "Editing… showing previous leak result."
                                        }
                                        LeakLightStatus::Computing if previous_available => {
                                            "Updating leak paths… showing previous result."
                                        }
                                        LeakLightStatus::Computing => "Computing leak paths…",
                                        LeakLightStatus::Preparing => {
                                            "Preparing leak-light shading…"
                                        }
                                        LeakLightStatus::Ready { .. }
                                            if self.gpu_renderer_available
                                                && !self.scene.leak_distance_ready()
                                                && previous_available =>
                                        {
                                            "Updating leak-light shading… showing previous result."
                                        }
                                        LeakLightStatus::Ready { .. }
                                            if self.gpu_renderer_available
                                                && !self.scene.leak_distance_ready() =>
                                        {
                                            "Preparing leak-light shading…"
                                        }
                                        LeakLightStatus::Ready { degraded: false } => {
                                            "Leak light is ready."
                                        }
                                        LeakLightStatus::Ready { degraded: true } => {
                                            "Ready with a simplified brightness gradient."
                                        }
                                    })
                                    .small()
                                    .color(MUTED),
                                );
                            }
                            if !self.leak_light_requested
                                && self.leak_light_status != LeakLightStatus::Off
                            {
                                let previous_available = self.scene.leak_distance_available();
                                ui.label(
                                    egui::RichText::new(match self.leak_light_status {
                                        LeakLightStatus::Computing if previous_available => {
                                            "Updating leak paths in the background…"
                                        }
                                        LeakLightStatus::Computing => {
                                            "Computing leak paths in the background…"
                                        }
                                        LeakLightStatus::Preparing => {
                                            "Preparing leak-light shading in the background…"
                                        }
                                        LeakLightStatus::Ready { .. }
                                            if self.gpu_renderer_available
                                                && !self.scene.leak_distance_ready() =>
                                        {
                                            "Preparing leak-light shading in the background…"
                                        }
                                        LeakLightStatus::Ready { .. } => {
                                            "Leak light is ready to show."
                                        }
                                        LeakLightStatus::Off => unreachable!(),
                                    })
                                    .small()
                                    .color(MUTED),
                                );
                            }
                        });
                        view_card.response.widget_info(|| {
                            egui::WidgetInfo::labeled(
                                egui::WidgetType::Other,
                                true,
                                "3D view settings",
                            )
                        });

                        ui.add_space(10.0);
                        let card_width = ui.available_width();
                        let fill_card = card.show(ui, |ui| {
                            ui.set_width(
                                (card_width - card.total_margin().sum().x).max(1.0),
                            );
                            ui.strong("Fill interior");
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(
                                        "Fill empty regions that cannot reach a volume boundary.",
                                    )
                                    .color(MUTED),
                                )
                                .wrap(),
                            );
                            ui.add_space(10.0);
                            let active_label_visible = self
                                .summary
                                .as_ref()
                                .is_none_or(DocumentSummary::active_label_visible);
                            let fill_ready = ready && active_label_visible;
                            let mut action_text =
                                egui::RichText::new("Fill enclosed cavities").strong();
                            if let Some(color) = cavity_fill_action_text_color(
                                fill_ready,
                                self.forced_colors,
                            ) {
                                action_text = action_text.color(color);
                            }
                            let action = egui::Button::new(action_text)
                                .min_size(egui::vec2(ui.available_width(), 38.0))
                                .corner_radius(CONTROL_RADIUS);
                            let response = if fill_ready {
                                with_button_palette(
                                    ui,
                                    accent_action_button_palette(self.forced_colors),
                                    |ui| ui.add(action),
                                )
                            } else {
                                ui.add_enabled(false, action)
                            };
                            let fill_tooltip = if active_label_visible {
                                "Fill every empty 3D region that cannot reach a volume boundary with the active label. The result is one Undo step."
                            } else {
                                "Show the active label before filling enclosed cavities."
                            };
                            if response.on_hover_text(fill_tooltip).clicked() {
                                self.preview_notice = None;
                                self.clear_brush_preview();
                                if let Err(error) = self.engine.start_fill_enclosed_cavities() {
                                    self.error_message = Some(error.to_string());
                                }
                            }
                        });
                        fill_card.response.widget_info(|| {
                            egui::WidgetInfo::labeled(
                                egui::WidgetType::Other,
                                true,
                                "Fill interior workflow",
                            )
                        });
                    });
            });
        panel.response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Panel, true, "Repair volume controls")
        });
    }

    fn status_bar(&mut self, root: &mut egui::Ui) {
        let surface = self.surface_color();
        egui::Panel::bottom("voxel-ink-status")
            .frame(
                egui::Frame::new()
                    .fill(surface)
                    .stroke(egui::Stroke::NONE)
                    .inner_margin(egui::Margin::symmetric(8, 6)),
            )
            .show_separator_line(true)
            .show(root, |ui| {
                ui.horizontal(|ui| {
                    if let Some(summary) = &self.summary {
                        status_chip(
                            ui,
                            "Size",
                            format!(
                                "{} × {} × {}",
                                summary.dimensions[0], summary.dimensions[1], summary.dimensions[2]
                            ),
                            self.forced_colors,
                        );
                        status_chip(
                            ui,
                            "Solid",
                            format!("{} occupied", format_count(summary.occupied_count)),
                            self.forced_colors,
                        );
                        status_chip(
                            ui,
                            "Cursor",
                            format!(
                                "cursor {}, {}, {}",
                                summary.cursor[0], summary.cursor[1], summary.cursor[2]
                            ),
                            self.forced_colors,
                        );
                        if summary.normalized_non_binary {
                            ui.colored_label(YELLOW, "non-binary source normalized; save required");
                        }
                    } else {
                        ui.label("Open a NIfTI, BINVOX, or VOX volume to begin");
                    }
                    if let Some(notice) = &self.preview_notice {
                        ui.colored_label(YELLOW, notice);
                    }
                    if let Some(notice) = &self.bridge_notice {
                        ui.colored_label(YELLOW, notice);
                    }
                    if self.mesh_preview_failed {
                        ui.colored_label(YELLOW, "3D preview paused at its memory limit");
                        if ui
                            .add_enabled(
                                !self.has_edit_interaction(),
                                egui::Button::new("Retry 3D preview"),
                            )
                            .clicked()
                            && self.send_command(EngineCommand::RebuildPreview)
                        {
                            self.mesh_preview_failed = false;
                        }
                    }
                    if let Some((&job_id, kind)) = self.busy.iter().next() {
                        if self.reduced_motion {
                            ui.label("Working");
                        } else {
                            ui.spinner();
                        }
                        ui.label(match kind {
                            BusyKind::Loading => "Loading…",
                            BusyKind::Saving => "Saving…",
                            BusyKind::FillingCavities => "Finding enclosed cavities…",
                        });
                        if ui.button("Cancel").clicked() {
                            self.engine.cancel_job(job_id);
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&self.adapter_name).color(MUTED).small(),
                            )
                            .truncate(),
                        );
                    });
                });
            });
    }

    fn workspace(&mut self, root: &mut egui::Ui) {
        self.pane_keyboard_focus = false;
        let background = self.background_color();
        let dialog_open = self.dialog.is_some();
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(background)
                    .inner_margin(egui::Margin::same(6)),
            )
            .show(root, |ui| {
                if dialog_open {
                    ui.disable();
                }
                let rect = ui.max_rect();
                let mut actions = FrameStrokeActions::default();
                match self.maximized_pane {
                    Some(WorkspacePane::Slice(axis)) => {
                        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                            self.slice_pane(ui, axis, &mut actions);
                        });
                    }
                    Some(WorkspacePane::Volume3D) => {
                        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                            self.volume_pane(ui, &mut actions);
                        });
                    }
                    None => {
                        let grid = self.resizable_workspace_grid(ui, rect);
                        for (axis, pane_rect) in [
                            (SliceAxis::Axial, grid.axial),
                            (SliceAxis::Coronal, grid.coronal),
                            (SliceAxis::Sagittal, grid.sagittal),
                        ] {
                            ui.scope_builder(egui::UiBuilder::new().max_rect(pane_rect), |ui| {
                                self.slice_pane(ui, axis, &mut actions);
                            });
                        }
                        ui.scope_builder(egui::UiBuilder::new().max_rect(grid.volume), |ui| {
                            self.volume_pane(ui, &mut actions);
                        });
                    }
                }
                if !actions.preview_hovered
                    && self.stroke.is_none()
                    && self.bridge_anchor.is_none()
                    && self.pending_preview.is_none()
                {
                    self.clear_brush_preview();
                }
            });
    }

    fn resizable_workspace_grid(
        &mut self,
        ui: &mut egui::Ui,
        workspace: egui::Rect,
    ) -> WorkspaceGrid {
        let mut grid = workspace_grid(
            workspace,
            self.workspace_column_ratio,
            self.workspace_row_ratio,
        );

        let row_response = ui
            .interact(
                grid.row_splitter,
                ui.id().with("workspace-row-splitter"),
                egui::Sense::drag(),
            )
            .on_hover_and_drag_cursor(egui::CursorIcon::ResizeVertical);
        row_response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::ResizeHandle,
                true,
                "Resize workspace rows",
            )
        });
        if row_response.dragged()
            && let Some(pointer) = row_response.interact_pointer_pos()
        {
            self.workspace_row_ratio = split_ratio_at_pointer(
                pointer.y,
                workspace.top(),
                workspace.height(),
                WORKSPACE_MIN_PANE_HEIGHT,
            );
        }
        if row_response.has_focus() {
            let (pixel_delta, reset) = ui.input_mut(|input| {
                let up = input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp);
                let down = input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown);
                let reset = input.consume_key(egui::Modifiers::NONE, egui::Key::Home);
                (
                    if up {
                        -WORKSPACE_KEYBOARD_RESIZE_STEP
                    } else if down {
                        WORKSPACE_KEYBOARD_RESIZE_STEP
                    } else {
                        0.0
                    },
                    reset,
                )
            });
            if reset {
                self.workspace_row_ratio = 0.5;
            } else if pixel_delta != 0.0 {
                self.workspace_row_ratio = split_ratio_after_delta(
                    workspace.height(),
                    self.workspace_row_ratio,
                    WORKSPACE_MIN_PANE_HEIGHT,
                    pixel_delta,
                );
            }
        }
        grid = workspace_grid(
            workspace,
            self.workspace_column_ratio,
            self.workspace_row_ratio,
        );

        let column_response = ui
            .interact(
                grid.column_splitter,
                ui.id().with("workspace-column-splitter"),
                egui::Sense::drag(),
            )
            .on_hover_and_drag_cursor(egui::CursorIcon::ResizeHorizontal);
        column_response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::ResizeHandle,
                true,
                "Resize workspace columns",
            )
        });
        if column_response.dragged()
            && let Some(pointer) = column_response.interact_pointer_pos()
        {
            self.workspace_column_ratio = split_ratio_at_pointer(
                pointer.x,
                workspace.left(),
                workspace.width(),
                WORKSPACE_MIN_PANE_WIDTH,
            );
        }
        if column_response.has_focus() {
            let (pixel_delta, reset) = ui.input_mut(|input| {
                let left = input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft);
                let right = input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight);
                let reset = input.consume_key(egui::Modifiers::NONE, egui::Key::Home);
                (
                    if left {
                        -WORKSPACE_KEYBOARD_RESIZE_STEP
                    } else if right {
                        WORKSPACE_KEYBOARD_RESIZE_STEP
                    } else {
                        0.0
                    },
                    reset,
                )
            });
            if reset {
                self.workspace_column_ratio = 0.5;
            } else if pixel_delta != 0.0 {
                self.workspace_column_ratio = split_ratio_after_delta(
                    workspace.width(),
                    self.workspace_column_ratio,
                    WORKSPACE_MIN_PANE_WIDTH,
                    pixel_delta,
                );
            }
        }
        grid = workspace_grid(
            workspace,
            self.workspace_column_ratio,
            self.workspace_row_ratio,
        );

        let splitter_color = |response: &egui::Response| {
            if response.hovered() || response.dragged() || response.has_focus() {
                if self.forced_colors {
                    Color32::WHITE
                } else {
                    TEAL
                }
            } else {
                self.line_color()
            }
        };
        ui.painter().rect_filled(
            egui::Rect::from_center_size(
                grid.row_splitter.center(),
                egui::vec2(grid.row_splitter.width(), 2.0),
            ),
            0.0,
            splitter_color(&row_response),
        );
        ui.painter().rect_filled(
            egui::Rect::from_center_size(
                grid.column_splitter.center(),
                egui::vec2(2.0, grid.column_splitter.height()),
            ),
            0.0,
            splitter_color(&column_response),
        );
        grid
    }

    fn slice_pane(&mut self, ui: &mut egui::Ui, axis: SliceAxis, actions: &mut FrameStrokeActions) {
        let pane_rect = ui.max_rect();
        ui.painter()
            .rect_filled(pane_rect, CARD_RADIUS, self.background_color());
        let header_rect = egui::Rect::from_min_max(
            pane_rect.min,
            egui::pos2(pane_rect.right(), pane_rect.top() + PANE_HEADER_HEIGHT),
        );
        let header_controls = header_rect.shrink(PANE_HEADER_CONTROL_INSET);
        ui.painter()
            .rect_filled(header_rect, CARD_RADIUS, self.background_color());
        let title = match axis {
            SliceAxis::Axial => "Axial",
            SliceAxis::Coronal => "Coronal",
            SliceAxis::Sagittal => "Sagittal",
        };
        let coordinate = self.slices.get(&axis).map_or_else(
            || {
                self.summary
                    .as_ref()
                    .map_or(0, |summary| summary.cursor[axis.normal_axis()])
            },
            |slice| slice.coordinate,
        );
        let last_coordinate = self.summary.as_ref().map_or(0, |summary| {
            summary.dimensions[axis.normal_axis()].saturating_sub(1)
        });
        ui.painter().text(
            egui::pos2(pane_rect.left() + 9.0, header_rect.center().y),
            egui::Align2::LEFT_CENTER,
            title,
            egui::FontId::proportional(14.0),
            TEXT,
        );
        ui.painter().text(
            egui::pos2(pane_rect.left() + 72.0, header_rect.center().y),
            egui::Align2::LEFT_CENTER,
            format!("{coordinate} / {last_coordinate}"),
            egui::FontId::proportional(12.0),
            MUTED,
        );
        let pane = WorkspacePane::Slice(axis);
        let maximized = self.maximized_pane == Some(pane);
        let maximize_label = if maximized {
            "Restore".to_owned()
        } else {
            "Expand".to_owned()
        };
        let button_width = 68.0;
        let button_rect = egui::Rect::from_min_size(
            egui::pos2(
                header_controls.right() - button_width,
                header_controls.top(),
            ),
            egui::vec2(button_width, header_controls.height()),
        );
        let maximize_response = ui
            .put(button_rect, egui::Button::new(maximize_label))
            .on_hover_text(if maximized {
                "Return to the four-view layout (Esc)"
            } else {
                "Use the full workspace for this view"
            });
        maximize_response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Button,
                true,
                if maximized {
                    "Restore four views".to_owned()
                } else {
                    format!("Full screen {title}")
                },
            )
        });
        if maximize_response.clicked() {
            self.active_slice = axis;
            self.set_maximized_pane(if maximized { None } else { Some(pane) });
            return;
        }
        let fit_button_rect = egui::Rect::from_min_size(
            egui::pos2(button_rect.left() - 47.0, header_controls.top()),
            egui::vec2(42.0, header_controls.height()),
        );
        if ui
            .put(fit_button_rect, egui::Button::new("Fit"))
            .on_hover_text("Fit the complete slice in this pane")
            .clicked()
            && let Some(view) = self.slice_views.get_mut(&axis)
        {
            view.reset();
        }
        let coordinate_rect = egui::Rect::from_min_size(
            egui::pos2(fit_button_rect.left() - 75.0, header_controls.top()),
            egui::vec2(70.0, header_controls.height()),
        );
        let mut requested_coordinate = coordinate;
        if ui
            .put(
                coordinate_rect,
                egui::DragValue::new(&mut requested_coordinate)
                    .range(0..=last_coordinate)
                    .speed(1.0)
                    .prefix("slice "),
            )
            .on_hover_text("Enter or drag to choose an exact slice")
            .changed()
            && requested_coordinate != coordinate
            && let Some(summary) = &self.summary
        {
            let mut cursor = summary.cursor;
            cursor[axis.normal_axis()] = requested_coordinate;
            self.active_slice = axis;
            let _ = self.send_command(EngineCommand::SetCursor(cursor));
        }
        let content = egui::Rect::from_min_max(
            egui::pos2(
                pane_rect.left() + PANE_CONTENT_INSET,
                header_rect.bottom() + PANE_CONTENT_INSET,
            ),
            pane_rect.max - egui::vec2(PANE_CONTENT_INSET, PANE_CONTENT_INSET),
        );
        let Some(slice) = self.slices.get(&axis) else {
            ui.painter().text(
                content.center(),
                egui::Align2::CENTER_CENTER,
                "No volume",
                egui::FontId::proportional(14.0),
                MUTED,
            );
            return;
        };
        let Some(texture_id) = self.textures.get(&axis).map(TextureHandle::id) else {
            return;
        };
        let width = slice.width;
        let height = slice.height;
        let physical_aspect = self.summary.as_ref().map_or_else(
            || width as f32 / height as f32,
            |summary| slice_physical_aspect(axis, width, height, summary.spacing),
        );
        let fitted_rect = fit_rect(content, physical_aspect);
        let mut view = self.slice_views.get(&axis).copied().unwrap_or_default();
        let image_rect = egui::Rect::from_center_size(
            fitted_rect.center() + view.pan,
            fitted_rect.size() * view.zoom,
        );
        let content_painter = ui.painter().with_clip_rect(content);
        content_painter.image(
            texture_id,
            image_rect,
            egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        if let Some(kind) = self.brush_preview_kind {
            paint_brush_preview(
                &content_painter,
                image_rect,
                axis,
                coordinate,
                width,
                height,
                &self.brush_preview_voxels,
                kind,
                self.forced_colors,
            );
        }
        if let Some(anchor) = self.bridge_anchor {
            paint_brush_preview(
                &content_painter,
                image_rect,
                axis,
                coordinate,
                width,
                height,
                std::slice::from_ref(&anchor.voxel),
                VoxelHighlightKind::BridgeAnchor,
                self.forced_colors,
            );
        }
        let interaction_rect = image_rect.intersect(content);
        let response = ui.interact(
            interaction_rect,
            ui.id().with(("slice", axis)),
            egui::Sense::click_and_drag(),
        );
        response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Image,
                true,
                format!("{title} slice editor"),
            )
        });
        if response.has_focus() {
            self.pane_keyboard_focus = true;
            content_painter.rect_stroke(
                image_rect,
                CONTROL_RADIUS,
                egui::Stroke::new(
                    2.0,
                    if self.forced_colors {
                        Color32::WHITE
                    } else {
                        YELLOW
                    },
                ),
                egui::StrokeKind::Inside,
            );
        }
        if response.clicked() {
            response.request_focus();
            self.active_slice = axis;
        }
        if response.dragged_by(egui::PointerButton::Middle)
            || response.dragged_by(egui::PointerButton::Secondary)
        {
            view.pan += response.drag_delta();
        }
        if response.hovered()
            && self.busy.is_empty()
            && self.stroke.is_none()
            && self.bridge_commit.is_none()
        {
            let control = ui.input(|input| input.modifiers.command || input.modifiers.ctrl);
            if control {
                let zoom_delta = ui.input(|input| input.zoom_delta());
                if (zoom_delta - 1.0).abs() > f32::EPSILON
                    && let Some(pointer) = response.hover_pos()
                {
                    view.zoom_at(zoom_delta, pointer, fitted_rect.center());
                }
                view.point_scroll_remainder = 0.0;
            } else {
                let steps = ui.input(|input| view.wheel_steps(&input.events));
                if steps != 0
                    && let Some(summary) = &self.summary
                {
                    let mut cursor = summary.cursor;
                    let normal = axis.normal_axis();
                    cursor[normal] = step_slice_coordinate(
                        cursor[normal],
                        summary.dimensions[normal] - 1,
                        steps,
                    );
                    self.active_slice = axis;
                    let _ = self.send_command(EngineCommand::SetCursor(cursor));
                }
            }
        } else if !response.hovered() {
            view.point_scroll_remainder = 0.0;
        }
        self.slice_views.insert(axis, view);
        if let Some(summary) = &self.summary {
            paint_crosshair(
                &content_painter,
                image_rect,
                axis,
                summary.cursor,
                width,
                height,
            );
        }
        let slice_hint = if content.width() < 400.0 {
            format!("Wheel slice · {CMD_KEY}+wheel zoom · Drag move")
        } else {
            format!("Wheel: slice · {CMD_KEY}+wheel: zoom · Middle/right drag: move")
        };
        paint_interaction_hint(ui.painter(), content, &slice_hint, self.forced_colors);
        let displayed_cursor = self.summary.as_ref().map(|summary| {
            let mut cursor = summary.cursor;
            cursor[axis.normal_axis()] = coordinate;
            cursor
        });
        let pointer_to_voxel = |position| {
            rect_contains_half_open(interaction_rect, position)
                .then_some(position)
                .and_then(|position| {
                    displayed_cursor.and_then(|cursor| {
                        slice_pointer_to_voxel(axis, position, image_rect, width, height, cursor)
                    })
                })
        };
        let hovered_voxel = persistent_hover_position(&response).and_then(pointer_to_voxel);
        let interaction_voxel = response.interact_pointer_pos().and_then(pointer_to_voxel);
        let (primary_press_position, primary_release_position) =
            ui.input(|input| primary_pointer_event_positions(&input.events));
        let pressed_voxel = primary_press_position.and_then(pointer_to_voxel);
        let released_voxel = primary_release_position.and_then(pointer_to_voxel);
        let primary_pressed = pressed_voxel.is_some();
        let primary_released = primary_release_position.is_some();
        if self.edit_input_blocked() {
            return;
        }
        let space = StrokeSpace::Slice(axis);
        if self.tool != Tool::Inspect
            && response.hovered()
            && self.stroke.is_none()
            && self.bridge_commit.is_none()
            && let Some(voxel) = hovered_voxel
        {
            actions.preview_hovered = true;
            let sample = PointerSample::Slice { axis, voxel };
            let request = match self.bridge_anchor {
                Some(anchor) if self.tool == Tool::Bridge && anchor.space == space => {
                    BrushPreviewRequest::Bridge {
                        generation: 0,
                        spec: anchor.spec,
                        space,
                        anchor: anchor.voxel,
                        plane_normal: anchor.plane_normal,
                        sample,
                    }
                }
                _ => BrushPreviewRequest::Brush {
                    generation: 0,
                    tool: self.tool,
                    spec: self.brush_spec(),
                    space,
                    sample,
                },
            };
            self.request_brush_preview(request);
        }
        if matches!(self.tool, Tool::Paint | Tool::Erase) {
            if primary_pressed && let Some(voxel) = pressed_voxel {
                self.active_slice = axis;
                let _ = self.begin_stroke(
                    self.tool,
                    self.brush_spec(),
                    space,
                    PointerSample::Slice { axis, voxel },
                );
            } else if response.dragged_by(egui::PointerButton::Primary)
                && let Some(edit_id) = self.open_stroke_id(space)
                && let Some(voxel) = interaction_voxel
                && let Err(error) =
                    self.send_stroke_sample(edit_id, PointerSample::Slice { axis, voxel })
            {
                self.error_message = Some(error.to_string());
                self.cancel_edit_interaction();
            }
            if primary_released && self.open_stroke_id(space).is_some() {
                self.finish_stroke_pointer_release(
                    released_voxel.map(|voxel| PointerSample::Slice { axis, voxel }),
                );
            }
        } else if self.tool == Tool::Bridge && self.stroke.is_none() && self.bridge_commit.is_none()
        {
            if primary_pressed && let Some(voxel) = pressed_voxel {
                self.active_slice = axis;
                self.request_action_preview(
                    BrushPreviewRequest::Brush {
                        generation: 0,
                        tool: Tool::Bridge,
                        spec: self.brush_spec(),
                        space,
                        sample: PointerSample::Slice { axis, voxel },
                    },
                    PreviewAction::BridgeAnchor {
                        plane_normal: [0.0; 3],
                    },
                );
            }
            let bridge_interaction_matches = self
                .bridge_anchor
                .is_some_and(|anchor| anchor.space == space)
                || self.pending_preview.is_some_and(|pending| {
                    matches!(
                        pending.request,
                        BrushPreviewRequest::Brush {
                            space: pending_space,
                            ..
                        } if pending_space == space
                    )
                });
            if primary_released && bridge_interaction_matches {
                if let Some(voxel) = released_voxel {
                    let release = DeferredBridgeRelease {
                        sample: PointerSample::Slice { axis, voxel },
                        spec: self.bridge_gesture_spec(space),
                        space,
                    };
                    if self.bridge_anchor.is_some() {
                        self.request_bridge_commit(release);
                    } else if self.pending_preview.is_some_and(|pending| {
                        matches!(pending.action, PreviewAction::BridgeAnchor { .. })
                    }) {
                        self.deferred_bridge_release = Some(release);
                    }
                } else {
                    self.cancel_edit_interaction();
                }
            }
        } else if response.clicked()
            && let Some(voxel) = interaction_voxel
        {
            let _ = self.send_command(EngineCommand::SetCursor(voxel));
        }
    }

    fn volume_pane(&mut self, ui: &mut egui::Ui, actions: &mut FrameStrokeActions) {
        let pane_rect = ui.max_rect();
        ui.painter()
            .rect_filled(pane_rect, CARD_RADIUS, self.background_color());
        let header_rect = egui::Rect::from_min_max(
            pane_rect.min,
            egui::pos2(pane_rect.right(), pane_rect.top() + PANE_HEADER_HEIGHT),
        );
        let header_controls = header_rect.shrink(PANE_HEADER_CONTROL_INSET);
        ui.painter()
            .rect_filled(header_rect, CARD_RADIUS, self.background_color());
        let pane = WorkspacePane::Volume3D;
        let maximized = self.maximized_pane == Some(pane);
        let maximize_label = if maximized { "Restore" } else { "Expand" };
        let maximize_width = 68.0;
        let maximize_rect = egui::Rect::from_min_size(
            egui::pos2(
                header_controls.right() - maximize_width,
                header_controls.top(),
            ),
            egui::vec2(maximize_width, header_controls.height()),
        );
        let maximize_response = ui
            .put(maximize_rect, egui::Button::new(maximize_label))
            .on_hover_text(if maximized {
                "Return to the four-view layout (Esc)"
            } else {
                "Use the full workspace for the 3D view"
            });
        maximize_response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Button,
                true,
                if maximized {
                    "Restore four views"
                } else {
                    "Full screen 3D"
                },
            )
        });
        if maximize_response.clicked() {
            self.set_maximized_pane(if maximized { None } else { Some(pane) });
            return;
        }
        let reset_width = 58.0;
        let reset_rect = egui::Rect::from_min_size(
            egui::pos2(
                maximize_rect.left() - reset_width - PANE_HEADER_CONTROL_GAP,
                header_controls.top(),
            ),
            egui::vec2(reset_width, header_controls.height()),
        );
        let reset_response = ui
            .put(reset_rect, egui::Button::new("Reset"))
            .on_hover_text(match self.scene.view_mode() {
                VolumeViewMode::Orbit => {
                    "Center the volume and restore the default rotation and zoom (Home in captured Fly)"
                }
                VolumeViewMode::Fly => {
                    "Return to the initial Fly viewpoint and movement speed (Home)"
                }
            });
        reset_response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Reset view (Home)")
        });
        if reset_response.clicked() {
            self.scene.reset_view();
        }
        let fly_width = 42.0;
        let orbit_width = 58.0;
        let selector_right = reset_rect.left() - PANE_HEADER_CONTROL_GAP;
        let fly_rect = egui::Rect::from_min_size(
            egui::pos2(selector_right - fly_width, header_controls.top()),
            egui::vec2(fly_width, header_controls.height()),
        );
        let orbit_rect = egui::Rect::from_min_size(
            egui::pos2(
                fly_rect.left() - PANE_HEADER_CONTROL_GAP - orbit_width,
                header_controls.top(),
            ),
            egui::vec2(orbit_width, header_controls.height()),
        );
        let current_mode = self.scene.view_mode();
        let orbit_selected = current_mode == VolumeViewMode::Orbit;
        let orbit_text = if orbit_selected {
            egui::RichText::new("Orbit").color(Color32::BLACK)
        } else {
            egui::RichText::new("Orbit")
        };
        let orbit_response = with_button_palette(
            ui,
            view_mode_button_palette(orbit_selected, self.forced_colors),
            |ui| ui.put(orbit_rect, egui::Button::new(orbit_text).truncate()),
        );
        orbit_response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::Button,
                true,
                current_mode == VolumeViewMode::Orbit,
                "Orbit view",
            )
        });
        let mut fly_builder = egui::UiBuilder::new().max_rect(fly_rect);
        if self.summary.is_none() {
            fly_builder = fly_builder.disabled();
        }
        let fly_selected = current_mode == VolumeViewMode::Fly;
        let fly_text = if fly_selected {
            egui::RichText::new("Fly").color(Color32::BLACK)
        } else {
            egui::RichText::new("Fly")
        };
        let fly_response = ui
            .scope_builder(fly_builder, |ui| {
                with_button_palette(
                    ui,
                    view_mode_button_palette(fly_selected, self.forced_colors),
                    |ui| ui.put(fly_rect, egui::Button::new(fly_text).truncate()),
                )
            })
            .inner;
        fly_response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::Button,
                self.summary.is_some(),
                current_mode == VolumeViewMode::Fly,
                "Fly view",
            )
        });
        if orbit_response.clicked() {
            self.select_volume_view_mode(ui.ctx(), VolumeViewMode::Orbit);
        } else if fly_response.clicked() && self.summary.is_some() {
            self.select_volume_view_mode(ui.ctx(), VolumeViewMode::Fly);
        }
        ui.painter().text(
            egui::pos2(pane_rect.left() + 9.0, header_rect.center().y),
            egui::Align2::LEFT_CENTER,
            if orbit_rect.left() - pane_rect.left() < 70.0 {
                "3D"
            } else {
                "3D View"
            },
            egui::FontId::proportional(14.0),
            TEXT,
        );
        let content = egui::Rect::from_min_max(
            egui::pos2(
                pane_rect.left() + PANE_CONTENT_INSET,
                header_rect.bottom() + PANE_CONTENT_INSET,
            ),
            pane_rect.max - egui::vec2(PANE_CONTENT_INSET, PANE_CONTENT_INSET),
        );
        ui.painter().rect_filled(
            content,
            CONTROL_RADIUS,
            if self.scene.leak_light()
                && (!self.gpu_renderer_available || self.scene.leak_distance_ready())
            {
                Color32::BLACK
            } else {
                self.background_color()
            },
        );
        self.scene
            .set_aspect(content.width() / content.height().max(1.0));
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            content,
            VolumePaintCallback::new(
                self.scene.clone(),
                self.target_format,
                self.leak_compute_supported,
            ),
        ));
        let response = ui.interact(
            content,
            ui.id().with("3d-volume-editor"),
            egui::Sense::click_and_drag(),
        );
        response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Other,
                true,
                "Interactive 3D volume editor",
            )
        });
        let view_mode = self.scene.view_mode();
        let (primary_press_position, primary_release_position) =
            ui.input(|input| primary_pointer_event_positions(&input.events));
        let (raw_primary_pressed, raw_primary_released, raw_primary_down) = ui.input(|input| {
            (
                input.pointer.primary_pressed(),
                input.pointer.button_released(egui::PointerButton::Primary),
                input.pointer.primary_down(),
            )
        });
        let mut captured_this_frame = false;
        if view_mode == VolumeViewMode::Fly
            && !self.fly_captured
            && raw_primary_pressed
            && primary_press_position
                .is_some_and(|position| rect_contains_half_open(content, position))
            && !self.edit_input_blocked()
        {
            response.request_focus();
            self.capture_fly_cursor(ui.ctx());
            captured_this_frame = true;
        }
        let controls = match (view_mode, self.fly_captured, self.tool) {
            (VolumeViewMode::Fly, false, _) => "Click viewport to fly",
            (VolumeViewMode::Fly, true, _) => {
                "WASD move · Space/Shift height · Ctrl boost · Wheel speed · Esc release"
            }
            (VolumeViewMode::Orbit, _, Tool::Inspect) => {
                "Left / middle drag: rotate   Right drag: move   Wheel: zoom"
            }
            (VolumeViewMode::Orbit, _, Tool::Bridge) => {
                "Left drag: bridge   Middle drag: rotate   Right drag: move   Wheel: zoom"
            }
            (VolumeViewMode::Orbit, _, Tool::Paint | Tool::Erase) => {
                "Left drag: edit   Middle drag: rotate   Right drag: move   Wheel: zoom"
            }
        };
        let compact_controls = match (view_mode, self.fly_captured, self.tool) {
            (VolumeViewMode::Fly, false, _) => "Click to fly",
            (VolumeViewMode::Fly, true, _) => "WASD · Space/Shift · Ctrl · Wheel · Esc",
            (VolumeViewMode::Orbit, _, Tool::Inspect) => "Rotate · Move · Zoom",
            (VolumeViewMode::Orbit, _, Tool::Bridge) => "Bridge · Rotate · Move · Zoom",
            (VolumeViewMode::Orbit, _, Tool::Paint | Tool::Erase) => "Edit · Rotate · Move · Zoom",
        };
        paint_interaction_hint(
            ui.painter(),
            content,
            if content.width() < 400.0 {
                compact_controls
            } else {
                controls
            },
            self.forced_colors,
        );
        if view_mode == VolumeViewMode::Fly {
            paint_fly_reticle(ui.painter(), content, self.forced_colors);
            let capture_text = if self.fly_captured {
                "Mouse captured; press Escape to release"
            } else {
                "Click the 3D view to capture the mouse"
            };
            let capture_rect = egui::Rect::from_center_size(
                egui::pos2(content.center().x, content.top() + 16.0),
                egui::vec2((content.width() - 16.0).max(1.0), 22.0),
            );
            ui.painter().rect_filled(
                capture_rect,
                CONTROL_RADIUS,
                if self.forced_colors {
                    Color32::BLACK
                } else {
                    Color32::from_black_alpha(196)
                },
            );
            let capture_response = ui.put(
                capture_rect,
                egui::Label::new(egui::RichText::new(capture_text).color(TEXT).small()).truncate(),
            );
            capture_response.widget_info(|| {
                egui::WidgetInfo::labeled(egui::WidgetType::Label, true, capture_text)
            });
        }
        if response.has_focus() {
            self.pane_keyboard_focus = true;
            ui.painter().rect_stroke(
                content,
                CONTROL_RADIUS,
                egui::Stroke::new(
                    2.0,
                    if self.forced_colors {
                        Color32::WHITE
                    } else {
                        YELLOW
                    },
                ),
                egui::StrokeKind::Inside,
            );
        }
        let mut fly_camera_changed = false;
        match view_mode {
            VolumeViewMode::Orbit => {
                if response.hovered() {
                    let scroll = ui.input(|input| input.smooth_scroll_delta.y);
                    if scroll.abs() > f32::EPSILON {
                        self.scene.zoom((scroll * 0.002).exp());
                    }
                }
                if response.dragged_by(egui::PointerButton::Secondary) {
                    self.scene.pan(response.drag_delta(), content.size());
                } else if response.dragged_by(egui::PointerButton::Middle)
                    || (self.tool == Tool::Inspect
                        && response.dragged_by(egui::PointerButton::Primary))
                {
                    self.scene.orbit(response.drag_delta());
                }
            }
            VolumeViewMode::Fly if self.fly_captured => {
                ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                if !self.fly_primary_suppressed {
                    let (motion, movement, delta_seconds, speed_wheel) = ui.input(|input| {
                        let motion = input
                            .pointer
                            .motion()
                            .unwrap_or_else(|| input.pointer.delta());
                        let movement = FlyMovement::new(
                            f32::from(u8::from(input.key_down(egui::Key::W)))
                                - f32::from(u8::from(input.key_down(egui::Key::S))),
                            f32::from(u8::from(input.key_down(egui::Key::D)))
                                - f32::from(u8::from(input.key_down(egui::Key::A))),
                            if self.suppress_fly_vertical_this_frame {
                                0.0
                            } else {
                                f32::from(u8::from(input.key_down(egui::Key::Space)))
                                    - f32::from(u8::from(input.modifiers.shift))
                            },
                            input.modifiers.ctrl,
                        );
                        (
                            motion,
                            movement,
                            input.stable_dt,
                            fly_speed_wheel_delta(&input.events),
                        )
                    });
                    if motion != egui::Vec2::ZERO {
                        self.scene.fly_look(motion);
                        fly_camera_changed = true;
                    }
                    if movement.forward != 0.0 || movement.right != 0.0 || movement.world_up != 0.0
                    {
                        fly_camera_changed |= self.scene.fly_move(movement, delta_seconds);
                    }
                    if speed_wheel != 0.0 {
                        self.scene.adjust_fly_speed(speed_wheel);
                    }
                }
            }
            VolumeViewMode::Fly => {}
        }
        let fly_primary_was_suppressed = self.fly_primary_suppressed;
        if view_mode == VolumeViewMode::Fly
            && fly_primary_was_suppressed
            && (raw_primary_released || !raw_primary_down)
        {
            self.fly_primary_suppressed = false;
        }
        if self.tool == Tool::Inspect || self.summary.is_none() {
            return;
        }
        if self.edit_input_blocked() {
            return;
        }
        let (
            hovered_ray,
            interaction_ray,
            pressed_ray,
            released_ray,
            primary_pressed,
            primary_released,
            submit_held_sample,
        ) = match view_mode {
            VolumeViewMode::Orbit => {
                let pointer_to_ray = |position| {
                    rect_contains_half_open(content, position).then(|| {
                        let normalized = [
                            ((position.x - content.left()) / content.width()) * 2.0 - 1.0,
                            1.0 - ((position.y - content.top()) / content.height()) * 2.0,
                        ];
                        self.scene.ray_for_pointer(normalized)
                    })
                };
                let hovered_ray = persistent_hover_position(&response).and_then(pointer_to_ray);
                let interaction_ray = response.interact_pointer_pos().and_then(pointer_to_ray);
                let pressed_ray = primary_press_position.and_then(pointer_to_ray);
                let released_ray = primary_release_position.and_then(pointer_to_ray);
                (
                    hovered_ray,
                    interaction_ray,
                    pressed_ray,
                    released_ray,
                    pressed_ray.is_some(),
                    primary_release_position.is_some(),
                    response.dragged_by(egui::PointerButton::Primary),
                )
            }
            VolumeViewMode::Fly => {
                let edit_click_enabled =
                    self.fly_captured && !captured_this_frame && !fly_primary_was_suppressed;
                let center_ray = self.scene.center_ray();
                (
                    Some(center_ray),
                    edit_click_enabled.then_some(center_ray),
                    (edit_click_enabled && raw_primary_pressed).then_some(center_ray),
                    (edit_click_enabled && raw_primary_released).then_some(center_ray),
                    edit_click_enabled && raw_primary_pressed,
                    edit_click_enabled && raw_primary_released,
                    edit_click_enabled && raw_primary_down && fly_camera_changed,
                )
            }
        };
        let space = StrokeSpace::Volume3D;
        if ((view_mode == VolumeViewMode::Fly && self.fly_captured)
            || response.hovered()
            || response.dragged_by(egui::PointerButton::Primary))
            && self.stroke.is_none()
            && self.bridge_commit.is_none()
            && let Some(ray) = hovered_ray
        {
            actions.preview_hovered = true;
            let sample = PointerSample::Ray { ray };
            let request = match self.bridge_anchor {
                Some(anchor) if self.tool == Tool::Bridge && anchor.space == space => {
                    BrushPreviewRequest::Bridge {
                        generation: 0,
                        spec: anchor.spec,
                        space,
                        anchor: anchor.voxel,
                        plane_normal: anchor.plane_normal,
                        sample,
                    }
                }
                _ => BrushPreviewRequest::Brush {
                    generation: 0,
                    tool: self.tool,
                    spec: self.brush_spec(),
                    space,
                    sample,
                },
            };
            self.request_brush_preview(request);
        }
        if matches!(self.tool, Tool::Paint | Tool::Erase) {
            if primary_pressed && let Some(ray) = pressed_ray {
                let _ = self.begin_stroke(
                    self.tool,
                    self.brush_spec(),
                    space,
                    PointerSample::Ray { ray },
                );
            } else if submit_held_sample
                && let Some(edit_id) = self.open_stroke_id(space)
                && let Some(ray) = interaction_ray
                && let Err(error) = self.send_stroke_sample(edit_id, PointerSample::Ray { ray })
            {
                self.error_message = Some(error.to_string());
                self.cancel_edit_interaction();
            }
            if primary_released && self.open_stroke_id(space).is_some() {
                self.finish_stroke_pointer_release(
                    released_ray.map(|ray| PointerSample::Ray { ray }),
                );
            }
        } else if self.tool == Tool::Bridge && self.stroke.is_none() && self.bridge_commit.is_none()
        {
            if primary_pressed && let Some(ray) = pressed_ray {
                self.request_action_preview(
                    BrushPreviewRequest::Brush {
                        generation: 0,
                        tool: Tool::Bridge,
                        spec: self.brush_spec(),
                        space,
                        sample: PointerSample::Ray { ray },
                    },
                    PreviewAction::BridgeAnchor {
                        plane_normal: ray.direction,
                    },
                );
            }
            let bridge_interaction_matches = self
                .bridge_anchor
                .is_some_and(|anchor| anchor.space == space)
                || self.pending_preview.is_some_and(|pending| {
                    matches!(
                        pending.request,
                        BrushPreviewRequest::Brush {
                            space: pending_space,
                            ..
                        } if pending_space == space
                    )
                });
            if primary_released && bridge_interaction_matches {
                if let Some(ray) = released_ray {
                    let release = DeferredBridgeRelease {
                        sample: PointerSample::Ray { ray },
                        spec: self.bridge_gesture_spec(space),
                        space,
                    };
                    if self.bridge_anchor.is_some() {
                        self.request_bridge_commit(release);
                    } else if self.pending_preview.is_some_and(|pending| {
                        matches!(pending.action, PreviewAction::BridgeAnchor { .. })
                    }) {
                        self.deferred_bridge_release = Some(release);
                    }
                } else {
                    self.cancel_edit_interaction();
                }
            }
        }
    }

    fn show_prompts(&mut self, ctx: &egui::Context) {
        if self.dialog.is_some() {
            return;
        }
        if let Some(message) = self.error_message.clone() {
            let response = egui::Modal::new(egui::Id::new("voxel-ink-error")).show(ctx, |ui| {
                ui.set_min_width(380.0);
                ui.heading("VoxelInk could not complete the operation");
                ui.add_space(8.0);
                ui.label(message);
                ui.add_space(12.0);
                ui.horizontal(|ui| ui.button("OK").clicked()).inner
            });
            if response.inner || response.should_close() {
                self.error_message = None;
            }
            return;
        }
        let Some(prompt) = self.prompt.clone() else {
            return;
        };
        let response = egui::Modal::new(egui::Id::new("voxel-ink-prompt")).show(ctx, |ui| {
            ui.set_min_width(390.0);
            match &prompt {
                Prompt::Unsaved(_) => {
                    ui.heading("Save changes?");
                    ui.label("This volume has unsaved changes.");
                    ui.horizontal(|ui| {
                        if ui.button("Save").clicked() {
                            Some(PromptChoice::Save)
                        } else if ui.button("Discard").clicked() {
                            Some(PromptChoice::Discard)
                        } else if ui.button("Cancel").clicked() {
                            Some(PromptChoice::Cancel)
                        } else {
                            None
                        }
                    })
                    .inner
                }
                Prompt::Normalized(request) => {
                    ui.heading("Normalized non-binary source");
                    ui.label(if request.mode == SaveMode::SaveAs {
                        "The saved file will contain canonical binary occupancy."
                    } else {
                        "Saving will replace the source values with canonical binary occupancy."
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Save a Copy…").clicked() {
                            Some(PromptChoice::SaveCopy)
                        } else if ui
                            .button(if request.mode == SaveMode::SaveAs {
                                "Save"
                            } else {
                                "Overwrite"
                            })
                            .clicked()
                        {
                            Some(PromptChoice::Overwrite)
                        } else if ui.button("Cancel").clicked() {
                            Some(PromptChoice::Cancel)
                        } else {
                            None
                        }
                    })
                    .inner
                }
                Prompt::SourceChanged(_) => {
                    ui.heading("Source changed outside VoxelInk");
                    ui.label("VoxelInk will not overwrite a changed, replaced, or deleted source.");
                    ui.horizontal(|ui| {
                        if ui.button("Save a Copy…").clicked() {
                            Some(PromptChoice::SaveCopy)
                        } else if ui.button("Cancel").clicked() {
                            Some(PromptChoice::Cancel)
                        } else {
                            None
                        }
                    })
                    .inner
                }
            }
        });
        let choice = response
            .inner
            .or_else(|| response.should_close().then_some(PromptChoice::Cancel));
        if let Some(choice) = choice {
            self.apply_prompt_choice(prompt, choice);
        }
    }

    fn apply_prompt_choice(&mut self, prompt: Prompt, choice: PromptChoice) {
        match (prompt, choice) {
            (Prompt::Unsaved(action), PromptChoice::Save) => {
                self.request_overwrite(Some(action));
            }
            (Prompt::Unsaved(action), PromptChoice::Discard) => {
                self.prompt = None;
                self.execute_guard(action);
            }
            (Prompt::Normalized(request), PromptChoice::Overwrite) => {
                self.prompt = None;
                self.start_save(request);
            }
            (Prompt::Normalized(request), PromptChoice::SaveCopy)
            | (Prompt::SourceChanged(request), PromptChoice::SaveCopy) => {
                self.dialog_copy_request = Some(request);
                self.open_save_dialog(DialogPurpose::SaveCopy);
            }
            (Prompt::SourceChanged(request), PromptChoice::Cancel)
            | (Prompt::Normalized(request), PromptChoice::Cancel) => {
                self.prompt = request.after.map(Prompt::Unsaved);
            }
            (_, PromptChoice::Cancel) => self.prompt = None,
            _ => {}
        }
    }

    fn guard_or_execute(&mut self, action: GuardAction) {
        if self.has_edit_interaction() {
            return;
        }
        if self.summary.as_ref().is_some_and(DocumentSummary::is_dirty) {
            self.prompt = Some(Prompt::Unsaved(action));
        } else {
            self.execute_guard(action);
        }
    }

    fn execute_guard(&mut self, action: GuardAction) {
        self.cancel_edit_interaction();
        match action {
            GuardAction::OpenDialog => self.open_file_dialog(),
            GuardAction::CloseDocument => {
                let _ = self.send_command(EngineCommand::Close);
            }
            GuardAction::Exit => {
                self.allow_exit = true;
                self.egui_ctx
                    .send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn request_overwrite(&mut self, after: Option<GuardAction>) {
        if self.has_edit_interaction() {
            return;
        }
        let Some(summary) = &self.summary else {
            return;
        };
        let request = SaveRequest {
            destination: summary.source_path.clone(),
            mode: SaveMode::Overwrite,
            after,
            restore_prompt: after.map_or(SavePromptKind::None, SavePromptKind::Unsaved),
        };
        if summary.normalized_non_binary {
            self.prompt = Some(Prompt::Normalized(SaveRequest {
                restore_prompt: SavePromptKind::Normalized,
                ..request
            }));
        } else {
            self.prompt = None;
            self.start_save(request);
        }
    }

    fn send_command(&mut self, command: EngineCommand) -> bool {
        match self.engine.send(command) {
            Ok(()) => true,
            Err(error) => {
                self.error_message = Some(error.to_string());
                false
            }
        }
    }

    fn brush_spec(&self) -> BrushSpec {
        let size = match self.brush_size_unit {
            BrushSizeUnit::Voxels => {
                BrushSize::voxels(self.brush_voxel_diameter).unwrap_or_default()
            }
            BrushSizeUnit::Millimeters => {
                BrushSize::millimeters(self.brush_millimeters).unwrap_or_default()
            }
        };
        BrushSpec {
            shape: self.brush_shape,
            depth: self.brush_depth,
            size,
        }
    }

    fn bridge_gesture_spec(&self, space: StrokeSpace) -> BrushSpec {
        if let Some(anchor) = self.bridge_anchor.filter(|anchor| anchor.space == space) {
            return anchor.spec;
        }
        self.pending_preview
            .and_then(|pending| match pending.request {
                BrushPreviewRequest::Brush {
                    tool: Tool::Bridge,
                    spec,
                    space: pending_space,
                    ..
                } if pending_space == space => Some(spec),
                BrushPreviewRequest::Brush { .. } | BrushPreviewRequest::Bridge { .. } => None,
            })
            .unwrap_or_else(|| self.brush_spec())
    }

    fn request_brush_preview(&mut self, request: BrushPreviewRequest) {
        if self.pending_preview.is_some() || self.edit_input_blocked() {
            return;
        }
        let template = preview_with_generation(request, 0);
        if self.last_preview_request == Some(template) {
            return;
        }
        let retain_slice_preview = matches!(
            (
                self.last_preview_request.map(preview_request_space),
                preview_request_space(template),
            ),
            (Some(StrokeSpace::Slice(_)), StrokeSpace::Slice(_),)
        );
        self.brush_preview_generation = self.brush_preview_generation.saturating_add(1);
        if !retain_slice_preview
            && (self.brush_preview_kind.is_some()
                || self.brush_preview_target.is_some()
                || !self.brush_preview_voxels.is_empty())
        {
            self.discard_current_brush_preview();
        }
        let request = preview_with_generation(request, self.brush_preview_generation);
        match self.engine.send_latest_preview(request) {
            Ok(()) => self.last_preview_request = Some(template),
            Err(error) => {
                self.last_preview_request = None;
                self.discard_current_brush_preview();
                self.error_message = Some(error.to_string());
            }
        }
    }

    fn request_action_preview(&mut self, request: BrushPreviewRequest, action: PreviewAction) {
        if self.pending_preview.is_some() || self.edit_input_blocked() {
            return;
        }
        if matches!(
            request,
            BrushPreviewRequest::Brush {
                tool: Tool::Paint | Tool::Bridge,
                ..
            }
        ) && self
            .summary
            .as_ref()
            .is_some_and(|summary| !summary.active_label_visible())
        {
            self.preview_notice = Some("Active label is hidden — show it to edit.".into());
            return;
        }
        self.brush_preview_generation = self.brush_preview_generation.saturating_add(1);
        if self.brush_preview_kind.is_some()
            || self.brush_preview_target.is_some()
            || !self.brush_preview_voxels.is_empty()
        {
            self.discard_current_brush_preview();
        }
        let request = preview_with_generation(request, self.brush_preview_generation);
        match self.engine.send_latest_preview(request) {
            Ok(()) => {
                self.last_preview_request = Some(preview_with_generation(request, 0));
                self.pending_preview = Some(PendingPreview {
                    generation: self.brush_preview_generation,
                    request,
                    action,
                });
            }
            Err(error) => {
                self.last_preview_request = None;
                self.pending_preview = None;
                self.error_message = Some(error.to_string());
            }
        }
    }

    fn accept_brush_preview(
        &mut self,
        epoch: u64,
        revision: u64,
        generation: u64,
        tool: Tool,
        target: Option<[u32; 3]>,
        voxels: Vec<[u32; 3]>,
    ) {
        if generation != self.brush_preview_generation {
            return;
        }
        if tool == Tool::Bridge && self.bridge_anchor.is_some() {
            self.bridge_notice = None;
        }
        let Some(pending) = self
            .pending_preview
            .take()
            .filter(|pending| pending.generation == generation)
        else {
            self.brush_preview_kind = Some(match tool {
                Tool::Paint => VoxelHighlightKind::Paint,
                Tool::Erase => VoxelHighlightKind::Erase,
                Tool::Bridge if self.bridge_anchor.is_some() => VoxelHighlightKind::BridgePath,
                Tool::Bridge => VoxelHighlightKind::BridgeAnchor,
                Tool::Inspect => return,
            });
            self.brush_preview_target = target;
            self.brush_preview_voxels = voxels;
            self.refresh_scene_brush_preview(epoch, revision);
            return;
        };
        self.last_preview_request = None;
        self.brush_preview_kind = None;
        self.brush_preview_target = None;
        self.brush_preview_voxels.clear();
        if let (
            PreviewAction::BridgeAnchor { plane_normal },
            BrushPreviewRequest::Brush { spec, space, .. },
        ) = (pending.action, pending.request)
        {
            if let Some(voxel) = target {
                self.bridge_anchor = Some(BridgeAnchor {
                    voxel,
                    space,
                    plane_normal,
                    spec,
                });
                if let Some(release) = self.deferred_bridge_release.take()
                    && release.space == space
                {
                    self.request_bridge_commit(release);
                }
            } else {
                self.deferred_bridge_release = None;
            }
        }
        self.refresh_scene_brush_preview(epoch, revision);
    }

    fn handle_brush_preview_limited(
        &mut self,
        epoch: u64,
        revision: u64,
        generation: u64,
        target: Option<[u32; 3]>,
    ) {
        if generation != self.brush_preview_generation || self.bridge_anchor.is_none() {
            return;
        }
        self.last_preview_request = None;
        self.brush_preview_kind = Some(VoxelHighlightKind::BridgePath);
        self.brush_preview_target = target;
        self.brush_preview_voxels = target.into_iter().collect();
        self.bridge_notice = Some(
            "Exact bridge preview unavailable; release to attempt safely, or shorten the bridge."
                .into(),
        );
        self.refresh_scene_brush_preview(epoch, revision);
        self.egui_ctx.request_repaint();
    }

    fn handle_brush_preview_failure(&mut self, generation: u64, message: String) {
        let pending_matches = self
            .pending_preview
            .is_some_and(|pending| pending.generation == generation);
        if !pending_matches && self.pending_preview.is_some() {
            return;
        }
        self.brush_preview_generation = self.brush_preview_generation.saturating_add(1);
        self.last_preview_request = None;
        self.pending_preview = None;
        self.deferred_bridge_release = None;
        self.bridge_anchor = None;
        self.engine.cancel_preview();
        self.discard_current_brush_preview();
        if self.stroke.is_some() {
            let _ = self.complete_active_stroke(None);
        }
        self.error_message = Some(message);
    }

    fn discard_current_brush_preview(&mut self) {
        self.brush_preview_kind = None;
        self.brush_preview_target = None;
        self.brush_preview_voxels.clear();
        let revision = self.summary.as_ref().map_or(0, |summary| summary.revision);
        self.refresh_scene_brush_preview(self.epoch, revision);
        self.egui_ctx.request_repaint();
    }

    fn refresh_scene_brush_preview(&self, epoch: u64, revision: u64) {
        let mut highlights = Vec::new();
        if let Some(kind) = self.brush_preview_kind {
            highlights.extend(
                self.brush_preview_voxels
                    .iter()
                    .copied()
                    .map(|voxel| (voxel, kind)),
            );
        }
        if let Some(anchor) = self.bridge_anchor {
            highlights.push((anchor.voxel, VoxelHighlightKind::BridgeAnchor));
        }
        if highlights.is_empty() {
            self.scene.clear_voxel_highlight();
            return;
        }
        let _ = self.scene.set_voxel_highlight(epoch, revision, highlights);
    }

    fn request_bridge_commit(&mut self, mut release: DeferredBridgeRelease) {
        if self.edit_input_blocked() {
            self.cancel_edit_interaction();
            return;
        }
        let Some(anchor) = self.bridge_anchor else {
            self.deferred_bridge_release = Some(release);
            return;
        };
        release.spec = anchor.spec;
        if self.bridge_commit.is_some() || self.stroke.is_some() {
            return;
        }
        let edit_id = self.allocate_edit_id();
        self.brush_preview_generation = self.brush_preview_generation.saturating_add(1);
        self.engine.cancel_preview();
        self.last_preview_request = None;
        self.pending_preview = None;
        self.deferred_bridge_release = None;
        self.bridge_anchor = None;
        self.discard_current_brush_preview();
        self.bridge_commit = Some(PendingBridgeCommit {
            edit_id,
            anchor,
            release,
            phase: BridgeCommitPhase::Pending,
            cancel: CancellationToken::default(),
        });
        self.retry_pending_bridge_commit();
    }

    fn clear_brush_preview(&mut self) {
        self.bridge_notice = None;
        if self.last_preview_request.is_none()
            && self.brush_preview_kind.is_none()
            && self.brush_preview_voxels.is_empty()
            && self.pending_preview.is_none()
            && self.deferred_bridge_release.is_none()
        {
            return;
        }
        self.brush_preview_generation = self.brush_preview_generation.saturating_add(1);
        self.engine.cancel_preview();
        self.last_preview_request = None;
        self.pending_preview = None;
        self.deferred_bridge_release = None;
        self.discard_current_brush_preview();
    }

    fn set_maximized_pane(&mut self, pane: Option<WorkspacePane>) {
        if self.maximized_pane == pane {
            return;
        }
        if self.has_edit_interaction() {
            self.cancel_edit_interaction();
        } else {
            self.clear_brush_preview();
        }
        self.maximized_pane = pane;
        self.egui_ctx.request_repaint();
    }

    fn cancel_edit_interaction(&mut self) {
        self.bridge_notice = None;
        self.brush_preview_generation = self.brush_preview_generation.saturating_add(1);
        self.engine.cancel_preview();
        self.last_preview_request = None;
        self.pending_preview = None;
        self.deferred_bridge_release = None;
        self.bridge_anchor = None;
        if let Some(commit) = self.bridge_commit.as_ref() {
            commit.cancel.cancel();
            if commit.phase == BridgeCommitPhase::Pending {
                self.bridge_commit = None;
            }
        }
        if let Some(stroke) = self.stroke.as_mut()
            && stroke.phase != UiStrokePhase::AwaitingAcknowledgement
        {
            stroke.cancel.cancel();
            stroke.phase = UiStrokePhase::Pending(StrokeDisposition::Cancel);
            self.retry_pending_stroke_terminal();
        }
        self.discard_current_brush_preview();
    }

    fn finish_stroke_pointer_release(&mut self, final_sample: Option<PointerSample>) {
        let _ = self.complete_active_stroke(final_sample);
    }

    fn has_edit_interaction(&self) -> bool {
        self.pending_preview.is_some()
            || self.deferred_bridge_release.is_some()
            || self.bridge_anchor.is_some()
            || self.stroke.is_some()
            || self.bridge_commit.is_some()
    }

    fn edit_input_blocked(&self) -> bool {
        !self.busy.is_empty()
            || self.dialog.is_some()
            || self.prompt.is_some()
            || self.error_message.is_some()
            || self.allow_exit
            || !self.egui_ctx.input(|input| input.focused)
    }

    fn open_stroke_id(&self, space: StrokeSpace) -> Option<EditId> {
        self.stroke.as_ref().and_then(|stroke| {
            (stroke.space == space && stroke.phase == UiStrokePhase::Open).then_some(stroke.edit_id)
        })
    }

    fn summary_revision(&self) -> u64 {
        self.summary.as_ref().map_or(0, |summary| summary.revision)
    }

    fn begin_stroke(
        &mut self,
        tool: Tool,
        spec: BrushSpec,
        space: StrokeSpace,
        initial_sample: PointerSample,
    ) -> bool {
        if self.stroke.is_some() || self.bridge_commit.is_some() || self.edit_input_blocked() {
            return false;
        }
        if matches!(tool, Tool::Paint | Tool::Bridge)
            && self
                .summary
                .as_ref()
                .is_some_and(|summary| !summary.active_label_visible())
        {
            self.preview_notice = Some("Active label is hidden — show it to edit.".into());
            return false;
        }
        self.clear_brush_preview();
        let edit_id = self.allocate_edit_id();
        let cancel = CancellationToken::default();
        if self.send_command(EngineCommand::BeginStroke {
            edit_id,
            tool,
            spec,
            space,
            initial_sample,
            cancel: cancel.clone(),
        }) {
            self.stroke = Some(UiStroke {
                edit_id,
                space,
                last_submitted: initial_sample,
                cancel,
                phase: UiStrokePhase::Open,
            });
            true
        } else {
            false
        }
    }

    fn complete_active_stroke(&mut self, final_sample: Option<PointerSample>) -> bool {
        let Some(stroke) = self.stroke.as_mut() else {
            return true;
        };
        match stroke.phase {
            UiStrokePhase::Open => {
                stroke.phase = UiStrokePhase::Pending(StrokeDisposition::Complete {
                    final_sample: final_sample.or(Some(stroke.last_submitted)),
                });
            }
            UiStrokePhase::Pending(StrokeDisposition::Complete { .. }) => {}
            UiStrokePhase::Pending(StrokeDisposition::Cancel) => return false,
            UiStrokePhase::AwaitingAcknowledgement => return true,
        }
        self.retry_pending_stroke_terminal()
    }

    fn retry_pending_stroke_terminal(&mut self) -> bool {
        let Some((edit_id, disposition)) = self.stroke.as_ref().and_then(|stroke| {
            if let UiStrokePhase::Pending(disposition) = stroke.phase {
                Some((stroke.edit_id, disposition))
            } else {
                None
            }
        }) else {
            return true;
        };
        match self.engine.send(EngineCommand::EndStroke {
            edit_id,
            disposition,
        }) {
            Ok(()) => {
                if let Some(stroke) = self
                    .stroke
                    .as_mut()
                    .filter(|stroke| stroke.edit_id == edit_id)
                {
                    stroke.phase = UiStrokePhase::AwaitingAcknowledgement;
                }
                true
            }
            Err(error) => {
                self.error_message = Some(error.to_string());
                self.egui_ctx.request_repaint();
                false
            }
        }
    }

    fn send_stroke_sample(&mut self, edit_id: EditId, sample: PointerSample) -> crate::Result<()> {
        self.engine.send_latest_sample(edit_id, sample)?;
        if let Some(stroke) = self
            .stroke
            .as_mut()
            .filter(|stroke| stroke.edit_id == edit_id)
        {
            stroke.last_submitted = sample;
        }
        Ok(())
    }

    fn retry_pending_bridge_commit(&mut self) {
        let Some(commit) = self
            .bridge_commit
            .as_ref()
            .filter(|commit| commit.phase == BridgeCommitPhase::Pending)
            .cloned()
        else {
            return;
        };
        match self.engine.send(EngineCommand::CommitBridge {
            edit_id: commit.edit_id,
            anchor: commit.anchor.voxel,
            plane_normal: commit.anchor.plane_normal,
            sample: commit.release.sample,
            spec: commit.release.spec,
            space: commit.release.space,
            cancel: commit.cancel.clone(),
        }) {
            Ok(()) => {
                if let Some(queued) = self
                    .bridge_commit
                    .as_mut()
                    .filter(|queued| queued.edit_id == commit.edit_id)
                {
                    queued.phase = BridgeCommitPhase::AwaitingAcknowledgement;
                }
            }
            Err(error) => {
                self.error_message = Some(error.to_string());
                self.egui_ctx.request_repaint();
            }
        }
    }

    fn retry_pending_edit_commands(&mut self) {
        let _ = self.retry_pending_stroke_terminal();
        self.retry_pending_bridge_commit();
    }

    fn allocate_edit_id(&mut self) -> EditId {
        let edit_id = self.next_edit_id;
        self.next_edit_id = self.next_edit_id.wrapping_add(1).max(1);
        edit_id
    }

    const fn background_color(&self) -> Color32 {
        if self.forced_colors {
            Color32::BLACK
        } else {
            BACKGROUND
        }
    }

    const fn surface_color(&self) -> Color32 {
        if self.forced_colors {
            Color32::BLACK
        } else {
            SURFACE
        }
    }

    const fn line_color(&self) -> Color32 {
        if self.forced_colors {
            Color32::WHITE
        } else {
            LINE
        }
    }

    fn start_save(&mut self, request: SaveRequest) {
        match self
            .engine
            .start_save(request.destination.clone(), request.mode)
        {
            Ok(job_id) => {
                self.pending_saves.insert(job_id, request);
            }
            Err(error) => {
                self.restore_save_prompt(request);
                self.error_message = Some(error.to_string());
            }
        }
    }

    fn restore_save_prompt(&mut self, request: SaveRequest) {
        match request.restore_prompt {
            SavePromptKind::None => {}
            SavePromptKind::Unsaved(action) => self.prompt = Some(Prompt::Unsaved(action)),
            SavePromptKind::Normalized => self.prompt = Some(Prompt::Normalized(request)),
            SavePromptKind::SourceChanged => self.prompt = Some(Prompt::SourceChanged(request)),
        }
    }

    fn open_file_dialog(&mut self) {
        if self.dialog.is_some() || self.has_edit_interaction() || !self.busy.is_empty() {
            return;
        }
        let ctx = self.egui_ctx.clone();
        self.release_fly_cursor(&ctx);
        let (sender, receiver) = bounded(1);
        let repaint = self.egui_ctx.clone();
        let dialog = rfd::AsyncFileDialog::new()
            .set_title("Open volume")
            .add_filter("Supported volumes", &["nii", "gz", "binvox", "vox"])
            .add_filter("NIfTI", &["nii", "gz"])
            .add_filter("BINVOX", &["binvox"])
            .add_filter("MagicaVoxel", &["vox"])
            .pick_file();
        std::thread::spawn(move || {
            let result = pollster::block_on(dialog).map(|file| file.path().to_path_buf());
            let _ = sender.send(result);
            repaint.request_repaint();
        });
        self.dialog = Some((DialogPurpose::Open, receiver));
    }

    fn open_save_dialog(&mut self, purpose: DialogPurpose) {
        if self.has_edit_interaction() {
            return;
        }
        if self.dialog.is_some() || self.summary.is_none() {
            return;
        }
        let ctx = self.egui_ctx.clone();
        self.release_fly_cursor(&ctx);
        let summary = self.summary.as_ref().expect("checked above").clone();
        let (sender, receiver) = bounded(1);
        let repaint = self.egui_ctx.clone();
        let mut dialog = rfd::AsyncFileDialog::new()
            .set_title(match purpose {
                DialogPurpose::SaveAs => "Save volume as",
                DialogPurpose::SaveCopy => "Save a copy",
                DialogPurpose::Open => "Open volume",
            })
            .set_file_name(suggested_save_name(&summary, purpose));
        dialog = match summary.source_variant.family() {
            FormatFamily::Nifti => dialog.add_filter("NIfTI", &["nii", "gz"]),
            FormatFamily::Binvox => dialog.add_filter("BINVOX", &["binvox"]),
            FormatFamily::Vox => dialog.add_filter("MagicaVoxel", &["vox"]),
        };
        let future = dialog.save_file();
        std::thread::spawn(move || {
            let result = pollster::block_on(future).map(|file| file.path().to_path_buf());
            let _ = sender.send(result);
            repaint.request_repaint();
        });
        self.dialog = Some((purpose, receiver));
    }

    fn replace_slices(
        &mut self,
        slices: Vec<SliceImage>,
        uploads: &mut PendingSliceTextureUploads,
    ) {
        for slice in slices {
            let axis = slice.axis;
            self.slices.insert(axis, slice);
            uploads.full(axis);
        }
    }

    fn apply_slice_patch(&mut self, patch: &SlicePatch) -> Option<SliceTextureRegion> {
        let slice = self.slices.get_mut(&patch.axis)?;
        apply_slice_patch_pixels(slice, patch).then(|| SliceTextureRegion::from(patch))
    }

    fn flush_slice_texture_uploads(
        &mut self,
        ctx: &egui::Context,
        uploads: PendingSliceTextureUploads,
    ) {
        for (axis, upload) in uploads.axes {
            match upload {
                PendingSliceTextureUpload::Full => self.refresh_texture(ctx, axis),
                PendingSliceTextureUpload::Patches(regions) => {
                    let can_patch_existing_texture = self
                        .slices
                        .get(&axis)
                        .zip(self.textures.get(&axis))
                        .is_some_and(|(slice, texture)| {
                            texture.size() == [slice.width as usize, slice.height as usize]
                        });
                    if !can_patch_existing_texture {
                        self.refresh_texture(ctx, axis);
                        continue;
                    }
                    for region in regions {
                        self.upload_slice_texture_region(region);
                    }
                }
            }
        }
    }

    fn upload_slice_texture_region(&mut self, region: SliceTextureRegion) {
        let Some(pixel_count) = (region.width as usize).checked_mul(region.height as usize) else {
            return;
        };
        let Some(slice) = self.slices.get(&region.axis) else {
            return;
        };
        if slice.coordinate != region.coordinate
            || region
                .x
                .checked_add(region.width)
                .is_none_or(|right| right > slice.width)
            || region
                .y
                .checked_add(region.height)
                .is_none_or(|bottom| bottom > slice.height)
        {
            return;
        }
        let lut = self.slice_color_lut();
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(pixel_count).is_err() {
            self.error_message = Some(format!(
                "not enough memory to allocate {pixel_count} pixels for a slice texture patch"
            ));
            return;
        }
        for row in 0..region.height {
            let source = (region.y + row) as usize * slice.width as usize + region.x as usize;
            pixels.extend(
                slice.pixels[source..source + region.width as usize]
                    .iter()
                    .map(|&value| lut[usize::from(value)]),
            );
        }
        if let Some(texture) = self.textures.get_mut(&region.axis) {
            texture.set_partial(
                [region.x as usize, region.y as usize],
                egui::ColorImage::new([region.width as usize, region.height as usize], pixels),
                SLICE_TEXTURE_OPTIONS,
            );
        }
    }

    fn refresh_texture(&mut self, ctx: &egui::Context, axis: SliceAxis) {
        let Some(slice) = self.slices.get(&axis) else {
            return;
        };
        let lut = self.slice_color_lut();
        let pixel_count = match (slice.width as usize).checked_mul(slice.height as usize) {
            Some(pixel_count) => pixel_count,
            None => {
                self.error_message = Some("slice texture dimensions overflow memory limits".into());
                return;
            }
        };
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(pixel_count).is_err() {
            self.error_message = Some(format!(
                "not enough memory to allocate {pixel_count} pixels for a slice texture"
            ));
            return;
        }
        pixels.extend(slice.pixels.iter().map(|&value| lut[usize::from(value)]));
        let image = egui::ColorImage::new([slice.width as usize, slice.height as usize], pixels);
        if let Some(texture) = self.textures.get_mut(&axis) {
            if texture.size() == image.size {
                // A full `set` makes egui-wgpu recreate the GPU texture. A
                // same-sized full-region patch updates the existing allocation.
                texture.set_partial([0, 0], image, SLICE_TEXTURE_OPTIONS);
            } else {
                texture.set(image, SLICE_TEXTURE_OPTIONS);
            }
        } else {
            let texture = ctx.load_texture(
                format!("voxel-slice-{axis:?}"),
                image,
                SLICE_TEXTURE_OPTIONS,
            );
            self.textures.insert(axis, texture);
        }
    }

    fn slice_color_lut(&self) -> [Color32; 256] {
        let empty = if self.forced_colors {
            Color32::BLACK
        } else {
            BACKGROUND
        };
        let binary_filled = if self.forced_colors {
            Color32::WHITE
        } else {
            TEAL
        };
        let mut lut = [empty; 256];
        let Some(summary) = &self.summary else {
            lut[1..].fill(binary_filled);
            return lut;
        };
        if !summary.is_multilabel {
            for entry in &summary.labels {
                if entry.visible {
                    lut[usize::from(entry.id)] = binary_filled;
                }
            }
            return lut;
        }
        for entry in &summary.labels {
            if entry.visible {
                lut[usize::from(entry.id)] =
                    Color32::from_rgb(entry.color[0], entry.color[1], entry.color[2]);
            }
        }
        lut
    }

    #[allow(clippy::too_many_lines)]
    fn labels_card(&mut self, ui: &mut egui::Ui, card: egui::Frame, ready: bool) {
        let Some(summary) = self.summary.clone() else {
            return;
        };
        let card_width = ui.available_width();
        let multiple_labels = summary.labels.len() > 1;
        let visible_count = summary.labels.iter().filter(|entry| entry.visible).count();
        let any_hidden = visible_count < summary.labels.len();
        let visible_mask = summary.visible_mask();
        let supports_multilabel =
            !matches!(summary.source_variant, SourceVariant::Binvox { version: 1 });
        let next_free_id = next_available_label_id(&summary.labels);

        let mut select_label: Option<u8> = None;
        let mut set_visible_mask: Option<LabelMask> = None;
        let mut set_protect: Option<bool> = None;
        let mut add_label_request: Option<(u8, String)> = None;

        let labels_card = card.show(ui, |ui| {
            ui.set_width((card_width - card.total_margin().sum().x).max(1.0));
            ui.horizontal(|ui| {
                ui.strong("Labels");
                if multiple_labels {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let response = ui
                            .add_enabled(
                                ready && any_hidden,
                                egui::Button::new(egui::RichText::new("Show all").small())
                                    .corner_radius(if self.forced_colors {
                                        0
                                    } else {
                                        CONTROL_RADIUS
                                    })
                                    .min_size(egui::vec2(60.0, 24.0)),
                            )
                            .on_hover_text("Show every label in slices and the 3D view");
                        if response.clicked() {
                            set_visible_mask = Some(LabelMask::ALL_NONZERO);
                        }
                    });
                }
            });
            ui.add_space(6.0);

            ui.add_enabled_ui(ready, |ui| {
                for entry in &summary.labels {
                    let is_active = entry.id == summary.active_label;
                    let is_solo = multiple_labels && entry.visible && visible_count == 1;
                    let swatch = if !summary.is_multilabel {
                        if self.forced_colors {
                            Color32::WHITE
                        } else {
                            TEAL
                        }
                    } else {
                        Color32::from_rgb(entry.color[0], entry.color[1], entry.color[2])
                    };

                    ui.allocate_ui_with_layout(
                        egui::vec2(ui.available_width(), 28.0),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if multiple_labels {
                                let solo_response = with_button_palette(
                                    ui,
                                    selection_button_palette(is_solo, TEAL, self.forced_colors),
                                    |ui| {
                                        ui.add(
                                            egui::Button::new(egui::RichText::new("Solo").small())
                                                .corner_radius(if self.forced_colors {
                                                    0
                                                } else {
                                                    CONTROL_RADIUS
                                                })
                                                .min_size(egui::vec2(38.0, 26.0)),
                                        )
                                    },
                                )
                                .on_hover_text(if is_solo {
                                    "Show all labels again"
                                } else {
                                    "Show only this label (click again to show all)"
                                });
                                solo_response.widget_info(|| {
                                    egui::WidgetInfo::selected(
                                        egui::WidgetType::Button,
                                        ui.is_enabled(),
                                        is_solo,
                                        if is_solo {
                                            format!("Show all labels (exit solo {})", entry.name)
                                        } else {
                                            format!("Solo {}", entry.name)
                                        },
                                    )
                                });
                                if solo_response.clicked() {
                                    set_visible_mask = Some(if is_solo {
                                        LabelMask::ALL_NONZERO
                                    } else {
                                        LabelMask::single(entry.id)
                                    });
                                }
                            }

                            let eye_response = visibility_eye_button(
                                ui,
                                entry.visible,
                                &entry.name,
                                self.forced_colors,
                            );
                            if eye_response.clicked() {
                                let mut next_mask = visible_mask;
                                next_mask.set(entry.id, !entry.visible);
                                set_visible_mask = Some(next_mask);
                            }

                            let row_width = ui.available_width().max(1.0);
                            let select_response = label_select_button(
                                ui,
                                entry,
                                swatch,
                                is_active,
                                row_width,
                                self.forced_colors,
                            );
                            if select_response.clicked() {
                                select_label = Some(entry.id);
                                if !entry.visible {
                                    let mut next_mask = visible_mask;
                                    next_mask.insert(entry.id);
                                    set_visible_mask = Some(next_mask);
                                }
                            }
                        },
                    );
                }
            });

            if !summary.active_label_visible() {
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(
                            "Active label is hidden — show it to paint, bridge, or fill cavities.",
                        )
                        .small()
                        .color(if self.forced_colors {
                            Color32::WHITE
                        } else {
                            YELLOW
                        }),
                    )
                    .wrap(),
                );
            }

            if multiple_labels {
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);
                let mut protect = summary.protect_other_labels;
                ui.add_enabled_ui(ready, |ui| {
                    if ui
                        .checkbox(&mut protect, "Protect other labels")
                        .on_hover_text(
                            "When checked, Paint, Bridge, and Erase only affect empty voxels and the active label. Hidden labels are never modified.",
                        )
                        .changed()
                    {
                        set_protect = Some(protect);
                    }
                });
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(if protect {
                            "Paint, Bridge, and Erase only touch empty space and the active label."
                        } else {
                            "Paint, Bridge, and Erase can modify any visible label."
                        })
                        .small()
                        .color(MUTED),
                    )
                    .wrap(),
                );
            }

            ui.add_space(8.0);
            if !self.adding_label {
                let can_add = ready && supports_multilabel && next_free_id.is_some();
                let tooltip = if !supports_multilabel {
                    "BINVOX version 1 supports only one label; use NIfTI, VOX, or BINVOX version 2 for multiple labels"
                } else if next_free_id.is_none() {
                    "All 255 label IDs are already in use"
                } else {
                    "Add a new label to this volume"
                };
                if ui
                    .add_enabled(
                        can_add,
                        egui::Button::new("+ Add label")
                            .corner_radius(if self.forced_colors { 0 } else { CONTROL_RADIUS })
                            .min_size(egui::vec2(ui.available_width(), 28.0)),
                    )
                    .on_hover_text(tooltip)
                    .clicked()
                {
                    self.adding_label = true;
                    self.new_label_id = next_free_id.unwrap_or(2);
                    self.new_label_name.clear();
                }
            } else {
                let mut submit = false;
                let mut cancel = false;
                ui.add_enabled_ui(ready, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut self.new_label_id)
                                .range(1..=u8::MAX)
                                .prefix("ID "),
                        )
                        .on_hover_text("Numeric label ID (1–255)");
                        let name_width = ui.available_width().max(40.0);
                        let response = ui.add_sized(
                            egui::vec2(name_width, 26.0),
                            egui::TextEdit::singleline(&mut self.new_label_name)
                                .hint_text("Label name"),
                        );
                        if response.has_focus() {
                            self.label_text_edit_focused = true;
                            if ui.input(|input| input.key_pressed(egui::Key::Enter)) {
                                submit = true;
                            }
                            if ui.input(|input| input.key_pressed(egui::Key::Escape)) {
                                cancel = true;
                            }
                        }
                    });
                    ui.add_space(4.0);
                    let id_in_use = summary
                        .labels
                        .iter()
                        .any(|entry| entry.id == self.new_label_id);
                    if id_in_use {
                        ui.label(
                            egui::RichText::new(format!(
                                "Label ID {} already exists.",
                                self.new_label_id
                            ))
                            .small()
                            .color(if self.forced_colors {
                                Color32::WHITE
                            } else {
                                YELLOW
                            }),
                        );
                    }
                    ui.columns(2, |columns| {
                        if columns[0]
                            .add_enabled(
                                !id_in_use,
                                egui::Button::new("Add")
                                    .min_size(egui::vec2(columns[0].available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            submit = true;
                        }
                        if columns[1]
                            .add(
                                egui::Button::new("Cancel")
                                    .min_size(egui::vec2(columns[1].available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            cancel = true;
                        }
                    });
                    if submit && !id_in_use {
                        add_label_request =
                            Some((self.new_label_id, self.new_label_name.clone()));
                    }
                });
                if cancel || add_label_request.is_some() {
                    self.adding_label = false;
                    self.new_label_name.clear();
                    self.label_text_edit_focused = false;
                }
            }
        });
        labels_card.response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Other, true, "Label controls")
        });

        if let Some(id) = select_label {
            self.preview_notice = None;
            let _ = self.send_command(EngineCommand::SetActiveLabel(id));
        }
        if let Some(mask) = set_visible_mask {
            self.preview_notice = None;
            let _ = self.send_command(EngineCommand::SetVisibleLabels(mask));
        }
        if let Some(protect) = set_protect {
            let _ = self.send_command(EngineCommand::SetProtectOtherLabels(protect));
        }
        if let Some((id, name)) = add_label_request {
            self.preview_notice = None;
            let _ = self.send_command(EngineCommand::AddLabel { id: Some(id), name });
        }
    }
}

fn label_display_changed(before: &[LabelEntry], after: &[LabelEntry]) -> bool {
    before.len() != after.len()
        || before.iter().zip(after).any(|(left, right)| {
            left.id != right.id || left.color != right.color || left.visible != right.visible
        })
}

fn next_available_label_id(labels: &[LabelEntry]) -> Option<u8> {
    (1..=u8::MAX).find(|id| !labels.iter().any(|entry| entry.id == *id))
}

fn label_select_button(
    ui: &mut egui::Ui,
    entry: &LabelEntry,
    swatch: Color32,
    selected: bool,
    width: f32,
    forced_colors: bool,
) -> egui::Response {
    let palette = selection_button_palette(selected, swatch, forced_colors);
    let radius = if forced_colors { 0 } else { CONTROL_RADIUS };
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, 26.0), egui::Sense::click());
    let appearance = if response.is_pointer_button_down_on() {
        palette.active
    } else if response.hovered() || response.has_focus() {
        palette.hovered
    } else {
        palette.inactive
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        radius,
        appearance.fill,
        appearance.stroke,
        egui::StrokeKind::Inside,
    );
    let swatch_rect = egui::Rect::from_center_size(
        egui::pos2(rect.left() + 12.0, rect.center().y),
        egui::vec2(10.0, 10.0),
    );
    painter.rect(
        swatch_rect,
        if forced_colors { 0.0 } else { 2.0 },
        if entry.visible {
            swatch
        } else {
            translucent(swatch, 80)
        },
        egui::Stroke::new(
            1.0,
            if forced_colors {
                Color32::WHITE
            } else {
                Color32::from_white_alpha(96)
            },
        ),
        egui::StrokeKind::Inside,
    );
    let text_left = swatch_rect.right() + 7.0;
    let text_max_width = (rect.right() - 6.0 - text_left).max(1.0);
    let text_color = if entry.visible || forced_colors {
        appearance.text
    } else {
        MUTED
    };
    let label_text = format!("{}: {}", entry.id, entry.name);
    let mut job = egui::text::LayoutJob::single_section(
        label_text,
        egui::TextFormat {
            font_id: egui::FontId::proportional(13.0),
            color: text_color,
            ..Default::default()
        },
    );
    job.wrap = egui::text::TextWrapping {
        max_width: text_max_width,
        max_rows: 1,
        break_anywhere: true,
        overflow_character: Some('…'),
    };
    let galley = ui.fonts_mut(|fonts| fonts.layout_job(job));
    let text_pos = egui::pos2(text_left, rect.center().y - galley.size().y * 0.5);
    painter.galley(text_pos, galley, text_color);

    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            ui.is_enabled(),
            selected,
            format!("Select label {}: {}", entry.id, entry.name),
        )
    });
    let hover = format!(
        "Label {}: {} — {} voxels{}",
        entry.id,
        entry.name,
        format_count(entry.voxel_count),
        if entry.visible { "" } else { " (hidden)" }
    );
    response.on_hover_text(hover)
}

fn visibility_eye_button(
    ui: &mut egui::Ui,
    visible: bool,
    label_name: &str,
    forced_colors: bool,
) -> egui::Response {
    let palette = selection_button_palette(false, TEAL, forced_colors);
    let radius = if forced_colors { 0 } else { CONTROL_RADIUS };
    let (rect, response) = ui.allocate_exact_size(egui::vec2(28.0, 26.0), egui::Sense::click());
    let appearance = if response.is_pointer_button_down_on() {
        palette.active
    } else if response.hovered() || response.has_focus() {
        palette.hovered
    } else {
        palette.inactive
    };
    let painter = ui.painter();
    painter.rect(
        rect,
        radius,
        appearance.fill,
        appearance.stroke,
        egui::StrokeKind::Inside,
    );
    let center = rect.center();
    let icon_color = if visible {
        if forced_colors { appearance.text } else { TEXT }
    } else if forced_colors {
        appearance.text
    } else {
        MUTED
    };
    let stroke = egui::Stroke::new(1.35, icon_color);
    let left = egui::pos2(center.x - 7.0, center.y);
    let right = egui::pos2(center.x + 7.0, center.y);
    let top_mid = egui::pos2(center.x, center.y - 4.2);
    let bot_mid = egui::pos2(center.x, center.y + 4.2);
    painter.line_segment([left, top_mid], stroke);
    painter.line_segment([top_mid, right], stroke);
    painter.line_segment([right, bot_mid], stroke);
    painter.line_segment([bot_mid, left], stroke);
    if visible {
        painter.circle_filled(center, 2.2, icon_color);
    } else {
        painter.line_segment(
            [
                egui::pos2(center.x - 6.0, center.y + 5.0),
                egui::pos2(center.x + 6.0, center.y - 5.0),
            ],
            stroke,
        );
    }
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            ui.is_enabled(),
            visible,
            if visible {
                format!("Hide {label_name}")
            } else {
                format!("Show {label_name}")
            },
        )
    });
    response.on_hover_text(if visible {
        format!("Hide {label_name}")
    } else {
        format!("Show {label_name}")
    })
}

impl eframe::App for VoxelInkApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.suppress_fly_vertical_this_frame = false;
        self.process_engine_events(&ctx);
        let _ = self.scene.reconcile_fly_collision();
        self.enforce_fly_capture_invariants(&ctx);
        let close_requested = ctx.input(|input| input.viewport().close_requested());
        let had_edit_interaction = self.has_edit_interaction();
        let captured_escape = self.fly_captured && consume_fly_key(&ctx, egui::Key::Escape);
        if captured_escape {
            self.cancel_edit_and_release_fly(&ctx);
        }
        let escape_requested = !captured_escape
            && had_edit_interaction
            && ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        let focus_lost = had_edit_interaction && ctx.input(|input| !input.focused);
        if escape_requested || focus_lost || (close_requested && had_edit_interaction) {
            self.cancel_edit_interaction();
        }
        if close_requested {
            self.release_fly_cursor(&ctx);
        }
        self.process_dialog();
        self.enforce_fly_capture_invariants(&ctx);
        self.retry_pending_edit_commands();
        if close_requested {
            if self.allow_exit {
                return;
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if had_edit_interaction {
                self.preview_notice = Some("Current edit cancelled; close again to exit".into());
            } else if self.prompt.is_none() {
                self.guard_or_execute(GuardAction::Exit);
            }
        }
        if self.allow_exit {
            self.cancel_edit_and_release_fly(&ctx);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        // Tool selection must precede pane input so a shortcut and edit click
        // delivered in one frame cannot start a stroke with the previous tool.
        if !self.shortcuts_blocked() && !self.text_input_focused() {
            self.handle_tool_shortcuts(&ctx);
            self.handle_setting_shortcuts(&ctx);
        }
        if self.dialog.is_some() {
            ui.disable();
        }
        self.label_text_edit_focused = false;
        self.toolbar(ui);
        self.status_bar(ui);
        self.repair_panel(ui);
        self.workspace(ui);
        self.enforce_fly_capture_invariants(&ctx);
        if !self.text_input_focused() {
            self.handle_shortcuts(&ctx);
        }
        self.show_prompts(&ctx);
        self.enforce_fly_capture_invariants(&ctx);
    }
}

fn selection_button(
    ui: &mut egui::Ui,
    label: &str,
    selected: bool,
    accent: Color32,
    forced_colors: bool,
) -> egui::Response {
    let width = ui.available_width();
    let response = with_button_palette(
        ui,
        selection_button_palette(selected, accent, forced_colors),
        |ui| {
            ui.add(
                egui::Button::new(label)
                    .corner_radius(if forced_colors { 0 } else { CONTROL_RADIUS })
                    .min_size(egui::vec2(width, 34.0)),
            )
        },
    );
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, ui.is_enabled(), selected, label)
    });
    response
}

const fn tool_accent(tool: Tool) -> Color32 {
    match tool {
        Tool::Inspect => TEAL,
        Tool::Paint => PAINT_GREEN,
        Tool::Erase => ERASE_RED,
        Tool::Bridge => BRIDGE_AMBER,
    }
}

fn compact_selection_button(
    ui: &mut egui::Ui,
    label: &str,
    selected: bool,
    accent: Color32,
    forced_colors: bool,
) -> egui::Response {
    let response = with_button_palette(
        ui,
        selection_button_palette(selected, accent, forced_colors),
        |ui| {
            ui.add(
                egui::Button::new(egui::RichText::new(label).small())
                    .corner_radius(if forced_colors { 0 } else { CONTROL_RADIUS })
                    .min_size(egui::vec2(if label == "mm" { 42.0 } else { 58.0 }, 26.0)),
            )
        },
    );
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, ui.is_enabled(), selected, label)
    });
    response
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ButtonAppearance {
    fill: Color32,
    stroke: egui::Stroke,
    text: Color32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ButtonPalette {
    inactive: ButtonAppearance,
    hovered: ButtonAppearance,
    active: ButtonAppearance,
}

fn with_button_palette<R>(
    ui: &mut egui::Ui,
    palette: ButtonPalette,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    ui.scope(|ui| {
        let visuals = ui.visuals_mut();
        visuals.override_text_color = None;
        apply_button_appearance(&mut visuals.widgets.inactive, palette.inactive);
        apply_button_appearance(&mut visuals.widgets.hovered, palette.hovered);
        apply_button_appearance(&mut visuals.widgets.active, palette.active);
        add(ui)
    })
    .inner
}

fn apply_button_appearance(visuals: &mut egui::style::WidgetVisuals, appearance: ButtonAppearance) {
    visuals.weak_bg_fill = appearance.fill;
    visuals.bg_fill = appearance.fill;
    visuals.bg_stroke = appearance.stroke;
    visuals.fg_stroke = egui::Stroke::new(1.0, appearance.text);
    visuals.expansion = 0.0;
}

fn selection_button_palette(selected: bool, accent: Color32, forced_colors: bool) -> ButtonPalette {
    if forced_colors {
        let inactive = if selected {
            ButtonAppearance {
                fill: Color32::WHITE,
                stroke: egui::Stroke::new(1.0, Color32::WHITE),
                text: Color32::BLACK,
            }
        } else {
            ButtonAppearance {
                fill: Color32::BLACK,
                stroke: egui::Stroke::new(1.0, Color32::WHITE),
                text: Color32::WHITE,
            }
        };
        let inverted = ButtonAppearance {
            fill: if selected {
                Color32::BLACK
            } else {
                Color32::WHITE
            },
            stroke: egui::Stroke::new(1.0, Color32::WHITE),
            text: if selected {
                Color32::WHITE
            } else {
                Color32::BLACK
            },
        };
        return ButtonPalette {
            inactive,
            hovered: inverted,
            active: inverted,
        };
    }

    let stroke_width = if selected { 1.5 } else { 1.0 };
    let inactive = ButtonAppearance {
        fill: if selected {
            translucent(accent, 52)
        } else {
            RAISED
        },
        stroke: egui::Stroke::new(stroke_width, if selected { accent } else { LINE }),
        text: if selected { TEXT } else { MUTED },
    };
    let hovered = ButtonAppearance {
        fill: translucent(accent, if selected { 82 } else { 34 }),
        stroke: egui::Stroke::new(stroke_width, accent),
        text: TEXT,
    };
    let active = ButtonAppearance {
        fill: translucent(accent, if selected { 112 } else { 72 }),
        stroke: egui::Stroke::new(stroke_width, accent),
        text: TEXT,
    };
    ButtonPalette {
        inactive,
        hovered,
        active,
    }
}

fn view_mode_button_palette(selected: bool, forced_colors: bool) -> ButtonPalette {
    if !selected {
        return selection_button_palette(false, TEAL, forced_colors);
    }
    if forced_colors {
        return selection_button_palette(true, TEAL, true);
    }
    accent_action_button_palette(false)
}

fn accent_action_button_palette(forced_colors: bool) -> ButtonPalette {
    if forced_colors {
        return selection_button_palette(true, TEAL, true);
    }
    ButtonPalette {
        inactive: ButtonAppearance {
            fill: TEAL,
            stroke: egui::Stroke::new(1.0, TEAL),
            text: BACKGROUND,
        },
        hovered: ButtonAppearance {
            fill: TEAL_HOVERED,
            stroke: egui::Stroke::new(1.0, TEAL),
            text: BACKGROUND,
        },
        active: ButtonAppearance {
            fill: TEAL_ACTIVE,
            stroke: egui::Stroke::new(1.0, TEAL),
            text: BACKGROUND,
        },
    }
}

fn translucent(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

fn status_chip(ui: &mut egui::Ui, label: &str, value: String, forced_colors: bool) {
    egui::Frame::new()
        .fill(if forced_colors {
            Color32::BLACK
        } else {
            BACKGROUND
        })
        .stroke(egui::Stroke::new(
            1.0,
            if forced_colors { Color32::WHITE } else { LINE },
        ))
        .corner_radius(if forced_colors { 0 } else { CONTROL_RADIUS })
        .inner_margin(egui::Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(label).small().color(if forced_colors {
                    Color32::WHITE
                } else {
                    MUTED
                }));
                ui.label(egui::RichText::new(value).small().strong());
            });
        });
}

const fn cavity_fill_action_text_color(ready: bool, forced_colors: bool) -> Option<Color32> {
    if ready && !forced_colors {
        Some(BACKGROUND)
    } else {
        None
    }
}

fn configure_style(ctx: &egui::Context, forced_colors: bool, reduced_motion: bool) {
    ctx.set_theme(egui::Theme::Dark);
    let mut visuals = egui::Visuals::dark();
    let control_radius = if forced_colors {
        egui::CornerRadius::ZERO
    } else {
        egui::CornerRadius::same(CONTROL_RADIUS)
    };
    visuals.window_corner_radius = if forced_colors {
        egui::CornerRadius::ZERO
    } else {
        egui::CornerRadius::same(8)
    };
    visuals.menu_corner_radius = if forced_colors {
        egui::CornerRadius::ZERO
    } else {
        egui::CornerRadius::same(CARD_RADIUS)
    };
    visuals.widgets.noninteractive.corner_radius = control_radius;
    visuals.widgets.inactive.corner_radius = control_radius;
    visuals.widgets.hovered.corner_radius = control_radius;
    visuals.widgets.active.corner_radius = control_radius;
    visuals.widgets.open.corner_radius = control_radius;
    visuals.panel_fill = if forced_colors {
        Color32::BLACK
    } else {
        BACKGROUND
    };
    visuals.window_fill = if forced_colors {
        Color32::BLACK
    } else {
        SURFACE
    };
    visuals.extreme_bg_color = if forced_colors {
        Color32::BLACK
    } else {
        RAISED
    };
    visuals.override_text_color = Some(if forced_colors { Color32::WHITE } else { TEXT });
    visuals.selection.bg_fill = if forced_colors { Color32::WHITE } else { TEAL };
    visuals.selection.stroke = egui::Stroke::new(
        2.0,
        if forced_colors {
            Color32::BLACK
        } else {
            BACKGROUND
        },
    );
    visuals.widgets.inactive.bg_fill = if forced_colors {
        Color32::BLACK
    } else {
        RAISED
    };
    visuals.widgets.inactive.weak_bg_fill = visuals.widgets.inactive.bg_fill;
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, TEXT);
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, LINE);
    visuals.widgets.hovered.bg_fill = if forced_colors {
        Color32::WHITE
    } else {
        Color32::from_gray(36)
    };
    visuals.widgets.hovered.weak_bg_fill = visuals.widgets.hovered.bg_fill;
    visuals.widgets.hovered.fg_stroke =
        egui::Stroke::new(1.5, if forced_colors { Color32::BLACK } else { TEXT });
    visuals.widgets.hovered.bg_stroke =
        egui::Stroke::new(1.0, if forced_colors { Color32::WHITE } else { LINE });
    visuals.widgets.active.bg_fill = if forced_colors { Color32::WHITE } else { TEAL };
    visuals.widgets.active.weak_bg_fill = visuals.widgets.active.bg_fill;
    visuals.widgets.noninteractive.expansion = 0.0;
    visuals.widgets.inactive.expansion = 0.0;
    visuals.widgets.hovered.expansion = 0.0;
    visuals.widgets.active.expansion = 0.0;
    visuals.widgets.open.expansion = 0.0;
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, MUTED);
    ctx.set_visuals(visuals);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        style.spacing.item_spacing = egui::vec2(8.0, 7.0);
        style.spacing.button_padding = egui::vec2(10.0, 6.0);
        style.spacing.interact_size.y = CONTROL_MIN_HEIGHT;
        if reduced_motion {
            style.animation_time = 0.0;
        }
    });
}

fn repair_scroll_bar_style(base: &egui::Style, forced_colors: bool) -> egui::Style {
    let mut style = base.clone();
    style.spacing.scroll = egui::style::ScrollStyle::solid();
    style.visuals.widgets.inactive.bg_fill = if forced_colors {
        Color32::WHITE
    } else {
        SCROLL_HANDLE_IDLE
    };
    style.visuals.widgets.hovered.bg_fill = if forced_colors {
        Color32::WHITE
    } else {
        SCROLL_HANDLE_HOVERED
    };
    style
}

fn cavities_filled_notice(summary: Option<&DocumentSummary>, added_voxels: u64) -> String {
    let count = format_count(added_voxels);
    let voxel_label = if added_voxels == 1 { "voxel" } else { "voxels" };
    let physical_volume = summary.and_then(|summary| {
        let voxel_volume = summary.spacing.into_iter().product::<f64>();
        let cubic_centimeters = match summary.units {
            SpatialUnits::Meter => voxel_volume * 1_000_000.0,
            SpatialUnits::Millimeter => voxel_volume / 1_000.0,
            SpatialUnits::Micron => voxel_volume / 1_000_000_000_000.0,
            SpatialUnits::Unknown => return None,
        } * added_voxels as f64;
        cubic_centimeters.is_finite().then_some(cubic_centimeters)
    });
    physical_volume.map_or_else(
        || format!("Filled {count} enclosed {voxel_label} · Undo restores them"),
        |volume| {
            let volume = if volume >= 0.1 {
                format!("{volume:.1}")
            } else {
                format!("{volume:.3}")
            };
            format!("Filled {count} enclosed {voxel_label} ({volume} cm³) · Undo restores them")
        },
    )
}

fn leak_light_reach_range(summary: &DocumentSummary) -> [f64; 2] {
    let minimum = summary
        .spacing
        .into_iter()
        .fold(f64::INFINITY, f64::min)
        .max(f64::EPSILON);
    let diagonal = summary
        .dimensions
        .into_iter()
        .zip(summary.spacing)
        .map(|(dimension, spacing)| (f64::from(dimension) * spacing).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(minimum);
    [minimum, diagonal]
}

fn default_leak_light_reach(summary: &DocumentSummary) -> f64 {
    let [minimum, maximum] = leak_light_reach_range(summary);
    (maximum * 0.1).clamp(minimum, maximum)
}

const fn leak_light_unit_label(units: SpatialUnits) -> &'static str {
    match units {
        SpatialUnits::Meter => "metres",
        SpatialUnits::Millimeter => "millimetres",
        SpatialUnits::Micron => "microns",
        SpatialUnits::Unknown => "world units",
    }
}

fn format_count(value: u64) -> String {
    let digits = value.to_string();
    let mut formatted = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index != 0 && (digits.len() - index).is_multiple_of(3) {
            formatted.push(',');
        }
        formatted.push(digit);
    }
    formatted
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "yes"))
}

fn adjusted_voxel_diameter(current: u8, direction: i8) -> u8 {
    if direction < 0 {
        current.saturating_sub(2)
    } else if direction > 0 {
        current.saturating_add(2)
    } else {
        current
    }
    .clamp(BrushSize::MIN_VOXELS, BrushSize::MAX_VOXELS)
}

fn adjusted_millimetre_diameter(current: f32, direction: i8) -> f32 {
    (current + f32::from(direction.signum()) * 0.5)
        .clamp(BrushSize::MIN_MILLIMETERS, BrushSize::MAX_MILLIMETERS)
}

fn consume_shortcut(ctx: &egui::Context, modifiers: egui::Modifiers, key: egui::Key) -> bool {
    ctx.input_mut(|input| input.consume_shortcut(&egui::KeyboardShortcut::new(modifiers, key)))
}

fn consume_fly_key(ctx: &egui::Context, key: egui::Key) -> bool {
    ctx.input_mut(|input| {
        input.consume_key(egui::Modifiers::CTRL, key)
            || input.consume_key(egui::Modifiers::NONE, key)
    })
}

fn consume_setting_key(
    ctx: &egui::Context,
    key: egui::Key,
    fly_captured: bool,
    allow_shift: bool,
) -> bool {
    ctx.input_mut(|input| {
        if allow_shift
            && (input.consume_key(egui::Modifiers::SHIFT, key)
                || (fly_captured
                    && input.consume_key(
                        egui::Modifiers {
                            ctrl: true,
                            shift: true,
                            ..Default::default()
                        },
                        key,
                    )))
        {
            return true;
        }
        if fly_captured && input.consume_key(egui::Modifiers::CTRL, key) {
            return true;
        }
        input.consume_key(egui::Modifiers::NONE, key)
    })
}

fn primary_pointer_event_positions(
    events: &[egui::Event],
) -> (Option<egui::Pos2>, Option<egui::Pos2>) {
    let mut pressed = None;
    let mut released = None;
    for event in events {
        let egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: is_pressed,
            ..
        } = event
        else {
            continue;
        };
        if *is_pressed {
            pressed.get_or_insert(*pos);
        } else {
            released = Some(*pos);
        }
    }
    (pressed, released)
}

fn fly_speed_wheel_delta(events: &[egui::Event]) -> f32 {
    events
        .iter()
        .filter_map(|event| {
            let egui::Event::MouseWheel {
                unit, delta, phase, ..
            } = event
            else {
                return None;
            };
            if matches!(phase, egui::TouchPhase::End | egui::TouchPhase::Cancel) {
                return None;
            }
            let dominant = if delta.y.abs() >= delta.x.abs() {
                delta.y
            } else {
                delta.x
            };
            Some(
                match unit {
                    egui::MouseWheelUnit::Point => dominant,
                    egui::MouseWheelUnit::Line => dominant * 40.0,
                    egui::MouseWheelUnit::Page => dominant * 240.0,
                }
                .clamp(
                    -MAX_FLY_WHEEL_DELTA_PER_FRAME,
                    MAX_FLY_WHEEL_DELTA_PER_FRAME,
                ),
            )
        })
        .sum::<f32>()
        .clamp(
            -MAX_FLY_WHEEL_DELTA_PER_FRAME,
            MAX_FLY_WHEEL_DELTA_PER_FRAME,
        )
}

fn preview_with_generation(request: BrushPreviewRequest, generation: u64) -> BrushPreviewRequest {
    match request {
        BrushPreviewRequest::Brush {
            tool,
            spec,
            space,
            sample,
            ..
        } => BrushPreviewRequest::Brush {
            generation,
            tool,
            spec,
            space,
            sample,
        },
        BrushPreviewRequest::Bridge {
            spec,
            space,
            anchor,
            plane_normal,
            sample,
            ..
        } => BrushPreviewRequest::Bridge {
            generation,
            spec,
            space,
            anchor,
            plane_normal,
            sample,
        },
    }
}

const fn preview_request_space(request: BrushPreviewRequest) -> StrokeSpace {
    match request {
        BrushPreviewRequest::Brush { space, .. } | BrushPreviewRequest::Bridge { space, .. } => {
            space
        }
    }
}

fn slice_physical_aspect(axis: SliceAxis, width: u32, height: u32, spacing: [f64; 3]) -> f32 {
    let [horizontal_axis, vertical_axis] = match axis {
        SliceAxis::Axial => [0, 1],
        SliceAxis::Coronal => [0, 2],
        SliceAxis::Sagittal => [1, 2],
    };
    let physical_width = f64::from(width) * spacing[horizontal_axis];
    let physical_height = f64::from(height) * spacing[vertical_axis];
    if physical_width.is_finite() && physical_height.is_finite() && physical_height > 0.0 {
        (physical_width / physical_height) as f32
    } else {
        width as f32 / height.max(1) as f32
    }
}

fn step_slice_coordinate(current: u32, last: u32, steps: i32) -> u32 {
    if steps >= 0 {
        current.saturating_add(steps as u32).min(last)
    } else {
        current.saturating_sub(steps.unsigned_abs())
    }
}

fn workspace_grid(workspace: egui::Rect, column_ratio: f32, row_ratio: f32) -> WorkspaceGrid {
    let column_gap = WORKSPACE_GAP.min(workspace.width().max(0.0));
    let row_gap = WORKSPACE_GAP.min(workspace.height().max(0.0));
    let left_width = split_extent(workspace.width(), column_ratio, WORKSPACE_MIN_PANE_WIDTH);
    let top_height = split_extent(workspace.height(), row_ratio, WORKSPACE_MIN_PANE_HEIGHT);
    let left_edge = workspace.left() + left_width;
    let right_edge = left_edge + column_gap;
    let top_edge = workspace.top() + top_height;
    let bottom_edge = top_edge + row_gap;

    WorkspaceGrid {
        axial: egui::Rect::from_min_max(workspace.min, egui::pos2(left_edge, top_edge)),
        coronal: egui::Rect::from_min_max(
            egui::pos2(right_edge, workspace.top()),
            egui::pos2(workspace.right(), top_edge),
        ),
        sagittal: egui::Rect::from_min_max(
            egui::pos2(workspace.left(), bottom_edge),
            egui::pos2(left_edge, workspace.bottom()),
        ),
        volume: egui::Rect::from_min_max(egui::pos2(right_edge, bottom_edge), workspace.max),
        column_splitter: egui::Rect::from_min_max(
            egui::pos2(left_edge, workspace.top()),
            egui::pos2(right_edge, workspace.bottom()),
        ),
        row_splitter: egui::Rect::from_min_max(
            egui::pos2(workspace.left(), top_edge),
            egui::pos2(workspace.right(), bottom_edge),
        ),
    }
}

fn split_extent(span: f32, ratio: f32, minimum: f32) -> f32 {
    let gap = WORKSPACE_GAP.min(span.max(0.0));
    let usable = (span - gap).max(0.0);
    if usable == 0.0 {
        return 0.0;
    }
    let minimum = minimum.min(usable * 0.5);
    let ratio = if ratio.is_finite() {
        ratio.clamp(0.0, 1.0)
    } else {
        0.5
    };
    (usable * ratio).clamp(minimum, usable - minimum)
}

fn split_ratio_at_pointer(pointer: f32, start: f32, span: f32, minimum: f32) -> f32 {
    let gap = WORKSPACE_GAP.min(span.max(0.0));
    let usable = (span - gap).max(0.0);
    if usable == 0.0 || !pointer.is_finite() || !start.is_finite() {
        return 0.5;
    }
    let requested_extent = pointer - start - gap * 0.5;
    let minimum = minimum.min(usable * 0.5);
    requested_extent.clamp(minimum, usable - minimum) / usable
}

fn split_ratio_after_delta(span: f32, ratio: f32, minimum: f32, delta: f32) -> f32 {
    let gap = WORKSPACE_GAP.min(span.max(0.0));
    let extent = split_extent(span, ratio, minimum);
    split_ratio_at_pointer(extent + gap * 0.5 + delta, 0.0, span, minimum)
}

fn fit_rect(available: egui::Rect, aspect: f32) -> egui::Rect {
    let size = if available.width() / available.height().max(1.0) > aspect {
        Vec2::new(available.height() * aspect, available.height())
    } else {
        Vec2::new(available.width(), available.width() / aspect.max(0.001))
    };
    egui::Rect::from_center_size(available.center(), size)
}

fn slice_pointer_to_voxel(
    axis: SliceAxis,
    position: egui::Pos2,
    rect: egui::Rect,
    width: u32,
    height: u32,
    cursor: [u32; 3],
) -> Option<[u32; 3]> {
    if width == 0 || height == 0 || !rect_contains_half_open(rect, position) {
        return None;
    }
    let u = ((position.x - rect.left()) / rect.width() * width as f32) as u32;
    let v = ((position.y - rect.top()) / rect.height() * height as f32) as u32;
    Some(match axis {
        SliceAxis::Axial => [u, v, cursor[2]],
        SliceAxis::Coronal => [u, cursor[1], v],
        SliceAxis::Sagittal => [cursor[0], u, v],
    })
}

fn rect_contains_half_open(rect: egui::Rect, position: egui::Pos2) -> bool {
    position.x >= rect.left()
        && position.x < rect.right()
        && position.y >= rect.top()
        && position.y < rect.bottom()
}

fn persistent_hover_position(response: &egui::Response) -> Option<egui::Pos2> {
    response.hover_pos()
}

fn paint_crosshair(
    painter: &egui::Painter,
    rect: egui::Rect,
    axis: SliceAxis,
    cursor: [u32; 3],
    width: u32,
    height: u32,
) {
    let (u, v) = match axis {
        SliceAxis::Axial => (cursor[0], cursor[1]),
        SliceAxis::Coronal => (cursor[0], cursor[2]),
        SliceAxis::Sagittal => (cursor[1], cursor[2]),
    };
    let x = rect.left() + (u as f32 + 0.5) / width as f32 * rect.width();
    let y = rect.top() + (v as f32 + 0.5) / height as f32 * rect.height();
    let stroke = egui::Stroke::new(1.0, YELLOW);
    painter.line_segment(
        [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
        stroke,
    );
    painter.line_segment(
        [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
        stroke,
    );
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SlicePreviewCell {
    u: u32,
    v: u32,
}

impl SlicePreviewCell {
    fn rect(self, image_rect: egui::Rect, width: u32, height: u32) -> egui::Rect {
        egui::Rect::from_min_max(
            egui::pos2(
                image_rect.left() + self.u as f32 / width as f32 * image_rect.width(),
                image_rect.top() + self.v as f32 / height as f32 * image_rect.height(),
            ),
            egui::pos2(
                image_rect.left() + (self.u + 1) as f32 / width as f32 * image_rect.width(),
                image_rect.top() + (self.v + 1) as f32 / height as f32 * image_rect.height(),
            ),
        )
    }
}

fn slice_preview_cells(
    axis: SliceAxis,
    coordinate: u32,
    width: u32,
    height: u32,
    voxels: &[[u32; 3]],
) -> Vec<SlicePreviewCell> {
    let normal_axis = axis.normal_axis();
    let mut cells = voxels
        .iter()
        .filter_map(|&voxel| {
            if voxel[normal_axis] != coordinate {
                return None;
            }
            let [u, v] = match axis {
                SliceAxis::Axial => [voxel[0], voxel[1]],
                SliceAxis::Coronal => [voxel[0], voxel[2]],
                SliceAxis::Sagittal => [voxel[1], voxel[2]],
            };
            (u < width && v < height).then_some(SlicePreviewCell { u, v })
        })
        .collect::<Vec<_>>();
    cells.sort_unstable_by_key(|cell| (cell.v, cell.u));
    cells.dedup();
    cells
}

#[allow(clippy::too_many_arguments)]
fn paint_brush_preview(
    painter: &egui::Painter,
    image_rect: egui::Rect,
    axis: SliceAxis,
    coordinate: u32,
    width: u32,
    height: u32,
    voxels: &[[u32; 3]],
    kind: VoxelHighlightKind,
    forced_colors: bool,
) {
    let painter = painter.with_clip_rect(painter.clip_rect().intersect(image_rect));
    let color = if forced_colors {
        [u8::MAX; 3]
    } else {
        kind.color()
    };
    let fill = Color32::from_rgba_unmultiplied(color[0], color[1], color[2], kind.fill_alpha());
    let outline =
        Color32::from_rgba_unmultiplied(color[0], color[1], color[2], kind.outline_alpha());
    let cells = slice_preview_cells(axis, coordinate, width, height, voxels);
    if cells.is_empty() {
        return;
    }

    let members = cells.iter().copied().collect::<HashSet<_>>();
    let mut fill_mesh = egui::Mesh::default();
    let mut outlines = Vec::with_capacity(cells.len().saturating_mul(4));
    let stroke = egui::Stroke::new(SLICE_PREVIEW_OUTLINE_WIDTH, outline);
    for cell in cells {
        let cell_rect = cell.rect(image_rect, width, height);
        fill_mesh.add_colored_rect(cell_rect, fill);

        outlines.push(egui::Shape::line_segment(
            [cell_rect.left_top(), cell_rect.right_top()],
            stroke,
        ));
        outlines.push(egui::Shape::line_segment(
            [cell_rect.left_top(), cell_rect.left_bottom()],
            stroke,
        ));
        if cell.v + 1 >= height
            || !members.contains(&SlicePreviewCell {
                u: cell.u,
                v: cell.v + 1,
            })
        {
            outlines.push(egui::Shape::line_segment(
                [cell_rect.left_bottom(), cell_rect.right_bottom()],
                stroke,
            ));
        }
        if cell.u + 1 >= width
            || !members.contains(&SlicePreviewCell {
                u: cell.u + 1,
                v: cell.v,
            })
        {
            outlines.push(egui::Shape::line_segment(
                [cell_rect.right_top(), cell_rect.right_bottom()],
                stroke,
            ));
        }
    }
    painter.add(fill_mesh);
    painter.extend(outlines);
}

fn paint_fly_reticle(painter: &egui::Painter, content: egui::Rect, forced_colors: bool) {
    let painter = painter.with_clip_rect(content);
    let center = content.center();
    let gap = 3.0;
    let radius = 10.0;
    let segments = [
        [
            center - egui::vec2(radius, 0.0),
            center - egui::vec2(gap, 0.0),
        ],
        [
            center + egui::vec2(gap, 0.0),
            center + egui::vec2(radius, 0.0),
        ],
        [
            center - egui::vec2(0.0, radius),
            center - egui::vec2(0.0, gap),
        ],
        [
            center + egui::vec2(0.0, gap),
            center + egui::vec2(0.0, radius),
        ],
    ];
    for segment in segments {
        painter.line_segment(segment, egui::Stroke::new(3.5, Color32::BLACK));
        painter.line_segment(
            segment,
            egui::Stroke::new(1.5, if forced_colors { Color32::WHITE } else { TEAL }),
        );
    }
}

fn paint_interaction_hint(
    painter: &egui::Painter,
    content: egui::Rect,
    text: &str,
    forced_colors: bool,
) {
    let text_color = if forced_colors { Color32::WHITE } else { MUTED };
    let galley = painter.layout_no_wrap(
        text.to_owned(),
        egui::FontId::proportional(12.0),
        text_color,
    );
    let size = galley.size() + egui::vec2(12.0, 6.0);
    let rect = egui::Rect::from_min_size(
        egui::pos2(content.left() + 6.0, content.bottom() - size.y - 6.0),
        size,
    );
    painter.rect_filled(
        rect,
        if forced_colors { 0 } else { CONTROL_RADIUS },
        if forced_colors {
            Color32::BLACK
        } else {
            Color32::from_rgba_unmultiplied(SURFACE.r(), SURFACE.g(), SURFACE.b(), 232)
        },
    );
    painter.rect_stroke(
        rect,
        if forced_colors { 0 } else { CONTROL_RADIUS },
        egui::Stroke::new(1.0, if forced_colors { Color32::WHITE } else { LINE }),
        egui::StrokeKind::Inside,
    );
    painter.galley(rect.min + egui::vec2(6.0, 3.0), galley, text_color);
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .map_or_else(|| path.display().to_string(), str::to_owned)
}

fn suggested_save_name(summary: &DocumentSummary, purpose: DialogPurpose) -> String {
    let current = display_name(&summary.source_path);
    if matches!(purpose, DialogPurpose::SaveAs) {
        return current;
    }
    let suffix = match summary.source_variant {
        SourceVariant::Nifti { .. } => {
            if current.to_ascii_lowercase().ends_with(".nii.gz") {
                ".nii.gz"
            } else {
                ".nii"
            }
        }
        SourceVariant::Binvox { .. } => ".binvox",
        SourceVariant::Vox => ".vox",
    };
    let stem = current.strip_suffix(suffix).unwrap_or(&current);
    format!("{stem}-copy{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::Ray;

    #[test]
    fn pending_full_slice_upload_dominates_same_frame_patches() {
        let axial_patch = SliceTextureRegion {
            axis: SliceAxis::Axial,
            coordinate: 3,
            x: 1,
            y: 2,
            width: 3,
            height: 4,
        };
        let coronal_patch = SliceTextureRegion {
            axis: SliceAxis::Coronal,
            coordinate: 5,
            x: 2,
            y: 3,
            width: 4,
            height: 5,
        };
        let later_coronal_patch = SliceTextureRegion {
            x: 7,
            ..coronal_patch
        };
        let mut uploads = PendingSliceTextureUploads::default();

        uploads.patch(axial_patch);
        uploads.full(SliceAxis::Axial);
        uploads.patch(axial_patch);
        uploads.full(SliceAxis::Axial);
        uploads.patch(coronal_patch);
        uploads.patch(coronal_patch);
        uploads.patch(later_coronal_patch);

        assert!(matches!(
            uploads.axes.get(&SliceAxis::Axial),
            Some(PendingSliceTextureUpload::Full)
        ));
        let Some(PendingSliceTextureUpload::Patches(coronal_patches)) =
            uploads.axes.get(&SliceAxis::Coronal)
        else {
            panic!("coronal patches should remain incremental");
        };
        assert_eq!(coronal_patches, &[coronal_patch, later_coronal_patch]);
    }

    #[test]
    fn slice_patch_pixels_preserve_event_order_for_overlapping_regions() {
        let mut slice = SliceImage {
            axis: SliceAxis::Axial,
            coordinate: 3,
            width: 4,
            height: 2,
            pixels: vec![0; 8],
        };
        let first = SlicePatch {
            axis: SliceAxis::Axial,
            coordinate: 3,
            x: 1,
            y: 0,
            width: 2,
            height: 1,
            pixels: vec![1, 1],
        };
        let second = SlicePatch {
            axis: SliceAxis::Axial,
            coordinate: 3,
            x: 2,
            y: 0,
            width: 2,
            height: 2,
            pixels: vec![0, 1, 1, 1],
        };

        assert!(apply_slice_patch_pixels(&mut slice, &first));
        assert!(apply_slice_patch_pixels(&mut slice, &second));
        assert_eq!(slice.pixels, vec![0, 1, 0, 1, 0, 0, 1, 1]);

        let before_invalid_patch = slice.pixels.clone();
        let invalid = SlicePatch {
            coordinate: 4,
            ..first
        };
        assert!(!apply_slice_patch_pixels(&mut slice, &invalid));
        assert_eq!(slice.pixels, before_invalid_patch);
    }

    #[test]
    fn every_button_palette_changes_fill_without_changing_border_width() {
        let palettes = [
            selection_button_palette(false, ERASE_RED, false),
            selection_button_palette(true, ERASE_RED, false),
            view_mode_button_palette(false, false),
            view_mode_button_palette(true, false),
            accent_action_button_palette(false),
        ];

        for palette in palettes {
            assert_ne!(palette.inactive.fill, palette.hovered.fill);
            assert_eq!(palette.inactive.stroke.width, palette.hovered.stroke.width);
            assert_eq!(palette.inactive.stroke.width, palette.active.stroke.width);
        }
    }

    #[test]
    fn repair_scroll_bar_has_distinct_idle_hover_and_active_states() {
        let mut base = egui::Style::default();
        base.visuals.extreme_bg_color = RAISED;
        base.visuals.widgets.inactive.bg_fill = RAISED;
        base.visuals.widgets.hovered.bg_fill = Color32::from_gray(36);
        base.visuals.widgets.active.bg_fill = TEAL;

        let styled = repair_scroll_bar_style(&base, false);

        assert!(!styled.spacing.scroll.floating);
        assert_eq!(styled.visuals.extreme_bg_color, RAISED);
        assert_eq!(styled.visuals.widgets.inactive.bg_fill, SCROLL_HANDLE_IDLE);
        assert_eq!(
            styled.visuals.widgets.hovered.bg_fill,
            SCROLL_HANDLE_HOVERED
        );
        assert_eq!(styled.visuals.widgets.active.bg_fill, TEAL);
        assert_ne!(styled.visuals.widgets.inactive.bg_fill, RAISED);
        assert_ne!(styled.visuals.widgets.hovered.bg_fill, SCROLL_HANDLE_IDLE);
        assert_eq!(base.visuals.widgets.inactive.bg_fill, RAISED);

        let forced = repair_scroll_bar_style(&base, true);
        assert_eq!(forced.visuals.widgets.inactive.bg_fill, Color32::WHITE);
        assert_eq!(forced.visuals.widgets.hovered.bg_fill, Color32::WHITE);
    }

    #[test]
    fn replacing_hover_preview_clears_stale_voxels_until_latest_result_arrives() {
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1_200.0, 800.0])
            .build_eframe(|creation_context| VoxelInkApp::new(creation_context, None));
        let old_request = BrushPreviewRequest::Brush {
            generation: 0,
            tool: Tool::Erase,
            spec: BrushSpec::default(),
            space: StrokeSpace::Volume3D,
            sample: PointerSample::Ray {
                ray: Ray {
                    origin: [0.0, 0.0, 0.0],
                    direction: [1.0, 0.0, 0.0],
                },
            },
        };
        let replacement = BrushPreviewRequest::Brush {
            generation: 0,
            tool: Tool::Erase,
            spec: BrushSpec::default(),
            space: StrokeSpace::Volume3D,
            sample: PointerSample::Ray {
                ray: Ray {
                    origin: [1.0, 0.0, 0.0],
                    direction: [1.0, 0.0, 0.0],
                },
            },
        };
        let app = harness.state_mut();
        app.brush_preview_generation = 7;
        app.last_preview_request = Some(old_request);
        app.brush_preview_kind = Some(VoxelHighlightKind::Erase);
        app.brush_preview_target = Some([2, 3, 4]);
        app.brush_preview_voxels = vec![[2, 3, 4], [2, 3, 5]];

        app.request_brush_preview(replacement);

        assert_eq!(app.brush_preview_generation, 8);
        assert_eq!(app.last_preview_request, Some(replacement));
        assert_eq!(app.brush_preview_kind, None);
        assert_eq!(app.brush_preview_target, None);
        assert!(app.brush_preview_voxels.is_empty());

        app.accept_brush_preview(0, 0, 7, Tool::Erase, Some([8, 8, 8]), vec![[8, 8, 8]]);
        assert!(
            app.brush_preview_voxels.is_empty(),
            "the superseded result must not restore its stale highlight"
        );

        app.accept_brush_preview(0, 0, 8, Tool::Erase, Some([5, 3, 4]), vec![[5, 3, 4]]);
        assert_eq!(app.brush_preview_kind, Some(VoxelHighlightKind::Erase));
        assert_eq!(app.brush_preview_target, Some([5, 3, 4]));
        assert_eq!(app.brush_preview_voxels, vec![[5, 3, 4]]);
    }

    #[test]
    fn replacing_slice_hover_preview_keeps_valid_voxels_until_latest_result_arrives() {
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1_200.0, 800.0])
            .build_eframe(|creation_context| VoxelInkApp::new(creation_context, None));
        let old_request = BrushPreviewRequest::Brush {
            generation: 0,
            tool: Tool::Paint,
            spec: BrushSpec::default(),
            space: StrokeSpace::Slice(SliceAxis::Axial),
            sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [2, 3, 4],
            },
        };
        let replacement = BrushPreviewRequest::Brush {
            generation: 0,
            tool: Tool::Paint,
            spec: BrushSpec::default(),
            space: StrokeSpace::Slice(SliceAxis::Axial),
            sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [3, 3, 4],
            },
        };
        let app = harness.state_mut();
        app.brush_preview_generation = 7;
        app.last_preview_request = Some(old_request);
        app.brush_preview_kind = Some(VoxelHighlightKind::Paint);
        app.brush_preview_target = Some([2, 3, 4]);
        app.brush_preview_voxels = vec![[2, 3, 4], [2, 4, 4]];

        app.request_brush_preview(replacement);

        assert_eq!(app.brush_preview_generation, 8);
        assert_eq!(app.last_preview_request, Some(replacement));
        assert_eq!(app.brush_preview_kind, Some(VoxelHighlightKind::Paint));
        assert_eq!(app.brush_preview_target, Some([2, 3, 4]));
        assert_eq!(app.brush_preview_voxels, vec![[2, 3, 4], [2, 4, 4]]);

        app.accept_brush_preview(0, 0, 7, Tool::Paint, Some([8, 8, 8]), vec![[8, 8, 8]]);
        assert_eq!(
            app.brush_preview_voxels,
            vec![[2, 3, 4], [2, 4, 4]],
            "the superseded result must not replace the retained slice preview"
        );

        app.accept_brush_preview(0, 0, 8, Tool::Paint, Some([3, 3, 4]), vec![[3, 3, 4]]);
        assert_eq!(app.brush_preview_target, Some([3, 3, 4]));
        assert_eq!(app.brush_preview_voxels, vec![[3, 3, 4]]);
    }

    #[test]
    fn changing_workspace_layout_invalidates_in_flight_3d_preview_work() {
        let mut harness = egui_kittest::Harness::builder()
            .with_size([1_200.0, 800.0])
            .build_eframe(|creation_context| VoxelInkApp::new(creation_context, None));
        let request = BrushPreviewRequest::Brush {
            generation: 0,
            tool: Tool::Erase,
            spec: BrushSpec::default(),
            space: StrokeSpace::Volume3D,
            sample: PointerSample::Ray {
                ray: Ray {
                    origin: [0.0, 0.0, 0.0],
                    direction: [1.0, 0.0, 0.0],
                },
            },
        };
        let app = harness.state_mut();
        app.maximized_pane = Some(WorkspacePane::Volume3D);
        app.brush_preview_generation = 11;
        app.last_preview_request = Some(request);
        app.brush_preview_kind = Some(VoxelHighlightKind::Erase);
        app.brush_preview_target = Some([2, 3, 4]);
        app.brush_preview_voxels = vec![[2, 3, 4]];

        app.set_maximized_pane(None);

        assert_eq!(app.maximized_pane, None);
        assert_eq!(app.brush_preview_generation, 12);
        assert_eq!(app.last_preview_request, None);
        assert_eq!(app.brush_preview_kind, None);
        assert_eq!(app.brush_preview_target, None);
        assert!(app.brush_preview_voxels.is_empty());

        app.accept_brush_preview(0, 0, 11, Tool::Erase, Some([8, 8, 8]), vec![[8, 8, 8]]);
        assert!(
            app.brush_preview_voxels.is_empty(),
            "a stale 3D result must not repopulate the restored slice workspace"
        );
    }

    #[test]
    fn stationary_pointer_remains_available_for_hover_picking() {
        let context = egui::Context::default();
        let pointer = egui::pos2(40.0, 30.0);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(100.0, 80.0));
        let mut hovered = None;
        for events in [vec![egui::Event::PointerMoved(pointer)], Vec::new()] {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ui| {
                    let response = ui.interact(
                        screen,
                        ui.id().with("stationary-hover-target"),
                        egui::Sense::click_and_drag(),
                    );
                    hovered = persistent_hover_position(&response);
                },
            );
        }
        assert_eq!(hovered, Some(pointer));
    }

    #[test]
    fn slice_pointer_mapping_keeps_synchronized_normal_coordinate() {
        let rect = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(100.0, 50.0));
        assert_eq!(
            slice_pointer_to_voxel(
                SliceAxis::Coronal,
                egui::pos2(75.0, 25.0),
                rect,
                20,
                10,
                [3, 7, 2],
            ),
            Some([15, 7, 5])
        );
    }

    #[test]
    fn slice_preview_projection_filters_planes_bounds_and_duplicates() {
        let voxels = [
            [2, 3, 4],
            [2, 3, 4],
            [5, 3, 4],
            [2, 4, 4],
            [2, 3, 5],
            [20, 3, 4],
        ];

        assert_eq!(
            slice_preview_cells(SliceAxis::Axial, 4, 10, 10, &voxels),
            vec![
                SlicePreviewCell { u: 2, v: 3 },
                SlicePreviewCell { u: 5, v: 3 },
                SlicePreviewCell { u: 2, v: 4 },
            ]
        );
        assert_eq!(
            slice_preview_cells(SliceAxis::Coronal, 3, 10, 10, &voxels),
            vec![
                SlicePreviewCell { u: 2, v: 4 },
                SlicePreviewCell { u: 5, v: 4 },
                SlicePreviewCell { u: 2, v: 5 },
            ]
        );
        assert_eq!(
            slice_preview_cells(SliceAxis::Sagittal, 2, 10, 10, &voxels),
            vec![
                SlicePreviewCell { u: 3, v: 4 },
                SlicePreviewCell { u: 4, v: 4 },
                SlicePreviewCell { u: 3, v: 5 },
            ]
        );
    }

    #[test]
    fn slice_preview_cell_projection_tracks_the_zoomed_image_rect() {
        let image_rect = egui::Rect::from_min_max(egui::pos2(-20.0, 10.0), egui::pos2(80.0, 60.0));
        let projected = SlicePreviewCell { u: 2, v: 1 }.rect(image_rect, 10, 5);
        let expected = egui::Rect::from_min_max(egui::pos2(0.0, 20.0), egui::pos2(10.0, 30.0));

        assert!(
            (projected.min - expected.min).length() < 0.001
                && (projected.max - expected.max).length() < 0.001,
            "projected preview cell {projected:?} did not match {expected:?}"
        );
    }

    #[test]
    fn slice_pointer_outside_image_does_not_clamp_to_border_voxel() {
        let rect = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(100.0, 50.0));
        assert_eq!(
            slice_pointer_to_voxel(
                SliceAxis::Axial,
                egui::pos2(100.0, 25.0),
                rect,
                20,
                10,
                [3, 7, 2],
            ),
            None
        );
        assert_eq!(
            slice_pointer_to_voxel(
                SliceAxis::Axial,
                egui::pos2(-0.1, 25.0),
                rect,
                20,
                10,
                [3, 7, 2],
            ),
            None
        );
    }

    #[test]
    fn primary_press_and_release_keep_their_own_same_frame_positions() {
        let events = [
            egui::Event::PointerButton {
                pos: egui::pos2(12.0, 18.0),
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerMoved(egui::pos2(42.0, 36.0)),
            egui::Event::PointerButton {
                pos: egui::pos2(42.0, 36.0),
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ];

        assert_eq!(
            primary_pointer_event_positions(&events),
            (Some(egui::pos2(12.0, 18.0)), Some(egui::pos2(42.0, 36.0)))
        );
    }

    #[test]
    fn raw_wheel_notch_moves_once_without_smoothed_frame_replay() {
        let mut view = SliceViewState::default();
        let event = egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        };

        assert_eq!(view.wheel_steps(&[event]), 1);
        assert_eq!(view.wheel_steps(&[]), 0);
    }

    #[test]
    fn fly_speed_uses_raw_wheel_units_without_replaying_empty_frames() {
        let line = egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, 2.0),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        };
        let point = egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(-12.0, 4.0),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        };

        assert_eq!(fly_speed_wheel_delta(&[line, point]), 68.0);
        assert_eq!(fly_speed_wheel_delta(&[]), 0.0);
    }

    #[test]
    fn fly_speed_caps_platform_wheel_spikes_per_frame() {
        let spike = egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, f32::MAX),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        };
        let page = egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Page,
            delta: egui::vec2(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        };

        assert_eq!(
            fly_speed_wheel_delta(&[spike]),
            MAX_FLY_WHEEL_DELTA_PER_FRAME
        );
        assert_eq!(
            fly_speed_wheel_delta(&[page.clone(), page]),
            MAX_FLY_WHEEL_DELTA_PER_FRAME
        );
    }

    #[test]
    fn control_wheel_is_reported_as_zoom_instead_of_smooth_scroll() {
        let context = egui::Context::default();
        let modifiers = egui::Modifiers {
            ctrl: true,
            ..Default::default()
        };
        let mut observed = (egui::Vec2::ZERO, 1.0);
        let _ = context.run_ui(
            egui::RawInput {
                modifiers,
                events: vec![egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Line,
                    delta: egui::vec2(0.0, 1.0),
                    phase: egui::TouchPhase::Move,
                    modifiers,
                }],
                ..Default::default()
            },
            |ui| {
                observed = ui.input(|input| (input.smooth_scroll_delta, input.zoom_delta()));
            },
        );

        assert_eq!(observed.0, egui::Vec2::ZERO);
        assert!(observed.1 > 1.0);
    }

    #[test]
    fn slice_zoom_keeps_the_voxel_under_the_pointer_stationary() {
        let fitted_center = egui::pos2(50.0, 40.0);
        let pointer = egui::pos2(75.0, 55.0);
        let mut view = SliceViewState::default();
        let before = (pointer - (fitted_center + view.pan)) / view.zoom;

        view.zoom_at(2.0, pointer, fitted_center);

        let after = (pointer - (fitted_center + view.pan)) / view.zoom;
        assert!((view.zoom - 2.0).abs() < f32::EPSILON);
        assert!((after - before).length() < f32::EPSILON);
    }

    #[test]
    fn point_scroll_accumulates_to_one_controlled_step() {
        let mut view = SliceViewState::default();
        let point = |amount| egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, amount),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        };

        assert_eq!(view.wheel_steps(&[point(8.0)]), 0);
        assert_eq!(view.wheel_steps(&[point(8.0)]), 0);
        assert_eq!(view.wheel_steps(&[point(8.0)]), 1);
        assert_eq!(view.wheel_steps(&[]), 0);
        assert_eq!(view.wheel_steps(&[point(-8.0)]), 0);
        assert_eq!(view.wheel_steps(&[point(-16.0)]), -1);
    }

    #[test]
    fn workspace_grid_accounts_for_the_splitter_gap_and_minimum_sizes() {
        let workspace =
            egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(1_000.0, 700.0));
        let centered = workspace_grid(workspace, 0.5, 0.5);
        assert!((centered.axial.width() - 496.0).abs() < f32::EPSILON);
        assert!((centered.coronal.width() - 496.0).abs() < f32::EPSILON);
        assert!((centered.axial.height() - 346.0).abs() < f32::EPSILON);
        assert!((centered.sagittal.height() - 346.0).abs() < f32::EPSILON);
        assert!((centered.column_splitter.width() - WORKSPACE_GAP).abs() < f32::EPSILON);
        assert!((centered.row_splitter.height() - WORKSPACE_GAP).abs() < f32::EPSILON);

        let minimum = workspace_grid(workspace, 0.0, 1.0);
        assert!((minimum.axial.width() - WORKSPACE_MIN_PANE_WIDTH).abs() < f32::EPSILON);
        assert!((minimum.sagittal.height() - WORKSPACE_MIN_PANE_HEIGHT).abs() < f32::EPSILON);
        assert!(
            (minimum.coronal.width() - (1_000.0 - WORKSPACE_GAP - WORKSPACE_MIN_PANE_WIDTH)).abs()
                < f32::EPSILON
        );
        assert!(
            (minimum.axial.height() - (700.0 - WORKSPACE_GAP - WORKSPACE_MIN_PANE_HEIGHT)).abs()
                < f32::EPSILON
        );
    }

    #[test]
    fn workspace_grid_stays_valid_when_the_window_is_smaller_than_both_minimums() {
        let workspace = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 200.0));
        let grid = workspace_grid(workspace, f32::NAN, f32::INFINITY);
        for pane in [grid.axial, grid.coronal, grid.sagittal, grid.volume] {
            assert!(pane.width() >= 0.0);
            assert!(pane.height() >= 0.0);
        }
        assert!((grid.axial.width() - grid.coronal.width()).abs() < f32::EPSILON);
        assert!((grid.axial.height() - grid.sagittal.height()).abs() < f32::EPSILON);
    }

    #[test]
    fn slice_aspect_uses_physical_spacing() {
        let aspect = slice_physical_aspect(SliceAxis::Coronal, 617, 231, [0.315, 0.315, 0.8]);
        assert!((aspect - 1.051_7).abs() < 0.001);
        assert_eq!(
            SLICE_TEXTURE_OPTIONS.magnification,
            egui::TextureFilter::Nearest
        );
        assert_eq!(
            SLICE_TEXTURE_OPTIONS.minification,
            egui::TextureFilter::Linear
        );
    }

    #[test]
    fn copy_name_preserves_double_nifti_extension() {
        let summary = DocumentSummary {
            dimensions: [1; 3],
            spacing: [1.0; 3],
            units: crate::volume::SpatialUnits::Millimeter,
            source_path: PathBuf::from("face.nii.gz"),
            source_variant: SourceVariant::Nifti {
                version: crate::codecs::NiftiVersion::Two,
                compression: crate::codecs::Compression::Gzip,
            },
            cursor: [0; 3],
            occupied_count: 0,
            normalized_non_binary: false,
            revision: 1,
            saved_revision: 1,
            label_table_dirty: false,
            can_undo: false,
            can_redo: false,
            labels: Vec::new(),
            active_label: 1,
            protect_other_labels: true,
            is_multilabel: false,
        };
        assert_eq!(
            suggested_save_name(&summary, DialogPurpose::SaveCopy),
            "face-copy.nii.gz"
        );
    }

    #[test]
    fn enabled_cavity_fill_action_uses_black_text_only_on_the_teal_fill() {
        assert_eq!(
            cavity_fill_action_text_color(true, false),
            Some(Color32::BLACK)
        );
        assert_eq!(cavity_fill_action_text_color(false, false), None);
        assert_eq!(cavity_fill_action_text_color(true, true), None);
        assert_eq!(cavity_fill_action_text_color(false, true), None);
    }

    #[test]
    fn keyboard_diameter_steps_preserve_units_and_bounds() {
        assert_eq!(adjusted_voxel_diameter(5, -1), 3);
        assert_eq!(adjusted_voxel_diameter(5, 1), 7);
        assert_eq!(adjusted_voxel_diameter(BrushSize::MIN_VOXELS, -1), 1);
        assert_eq!(adjusted_voxel_diameter(BrushSize::MAX_VOXELS, 1), 101);
        assert_eq!(adjusted_millimetre_diameter(3.0, -1), 2.5);
        assert_eq!(adjusted_millimetre_diameter(3.0, 1), 3.5);
        assert_eq!(
            adjusted_millimetre_diameter(BrushSize::MIN_MILLIMETERS, -1),
            BrushSize::MIN_MILLIMETERS
        );
        assert_eq!(
            adjusted_millimetre_diameter(BrushSize::MAX_MILLIMETERS, 1),
            BrushSize::MAX_MILLIMETERS
        );
    }
}
