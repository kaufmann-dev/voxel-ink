//! Headless UI tests. `VOXEL_INK_PICTURES=<folder>` saves pictures of the main screens.

mod common;

use std::{
    fs,
    path::PathBuf,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use eframe::App as _;
use egui::accesskit::{Role, Toggled};
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};
use tempfile::tempdir;
use voxel_ink::{VoxelInkApp, renderer::VoxelHighlightKind};

use common::write_binvox;

const FOCUS: egui::Color32 = egui::Color32::from_rgb(220, 226, 238);
const CORONAL: egui::Color32 = egui::Color32::from_rgb(86, 196, 222);
const SAGITTAL: egui::Color32 = egui::Color32::from_rgb(232, 124, 176);

#[test]
fn toolbar_exposes_names_disabled_state_focus_order_and_tool_state() {
    let mut harness = app_harness(None);

    assert_eq!(
        harness
            .get_by_role_and_label(Role::Image, "VoxelInk logo")
            .accesskit_node()
            .label(),
        Some("VoxelInk logo".to_owned())
    );
    assert!(!harness.get_by_label("Open…").accesskit_node().is_disabled());
    for label in ["Save", "Save as…", "Close", "Undo", "Redo"] {
        assert!(
            harness.get_by_label(label).accesskit_node().is_disabled(),
            "{label} should be disabled without a document"
        );
    }
    assert!(
        harness
            .get_by_label("Fill enclosed cavities")
            .accesskit_node()
            .is_disabled()
    );

    assert_eq!(tool_toggled(&harness, "Inspect (I)"), Some(Toggled::True));
    assert_eq!(tool_toggled(&harness, "Paint (B)"), Some(Toggled::False));
    assert_eq!(tool_toggled(&harness, "Erase (E)"), Some(Toggled::False));
    assert_eq!(tool_toggled(&harness, "Bridge (L)"), Some(Toggled::False));

    harness.get_by_label("Open…").focus();
    harness.step();
    assert_eq!(focused_label(&harness).as_deref(), Some("Open…"));
    harness.key_press(egui::Key::Tab);
    harness.step();
    assert_eq!(
        focused_label(&harness).as_deref(),
        Some("Inspect (I)"),
        "disabled toolbar actions must be skipped in focus order"
    );
    harness.key_press(egui::Key::Tab);
    harness.step();
    assert_eq!(focused_label(&harness).as_deref(), Some("Paint (B)"));

    harness.key_press(egui::Key::B);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Paint (B)"), Some(Toggled::True));
    assert!(
        harness
            .get_by_role_and_label(Role::Slider, "Brush diameter in voxels (- / +)")
            .accesskit_node()
            .is_disabled(),
        "brush settings should stay disabled until a volume is loaded"
    );

    harness.key_press(egui::Key::E);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Erase (E)"), Some(Toggled::True));
    assert!(
        harness
            .query_by_role_and_label(Role::Slider, "Brush diameter in voxels (- / +)")
            .is_some(),
        "Erase should expose brush settings"
    );
    harness.key_press(egui::Key::L);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Bridge (L)"), Some(Toggled::True));
    assert!(
        harness
            .query_by_role_and_label(Role::Slider, "Brush diameter in voxels (- / +)")
            .is_some(),
        "Bridge should expose brush settings"
    );
    harness.key_press(egui::Key::I);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Inspect (I)"), Some(Toggled::True));
    assert!(
        harness
            .query_by_role_and_label(Role::Slider, "Brush diameter in voxels (- / +)")
            .is_none(),
        "Inspect should hide brush-only settings"
    );
}

#[test]
fn enabled_button_families_react_to_hover_and_keep_their_size() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("button-hover.binvox");
    write_binvox(&path, [5, 5, 5], &[0; 125]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "5 × 5 × 5");

    for label in [
        "Open…",
        "Inspect (I)",
        "Paint (B)",
        "Orbit view",
        "Fill enclosed cavities",
    ] {
        harness.get_by_label(label).scroll_to_me();
        harness.hover_at(egui::pos2(1.0, 1.0));
        harness.step();
        harness.step();
        let idle = painted_button_frame(&harness, label);

        let center = harness.get_by_label(label).rect().center();
        harness.hover_at(center);
        harness.step();
        harness.step();
        let hovered = painted_button_frame(&harness, label);

        assert_ne!(
            (idle.fill, idle.stroke.color),
            (hovered.fill, hovered.stroke.color),
            "{label} should visibly react to hover"
        );
        assert_eq!(
            idle.stroke.width, hovered.stroke.width,
            "{label} should not gain a thicker hover border"
        );
        assert!(
            (idle.rect.min - hovered.rect.min).length() < 0.1
                && (idle.rect.max - hovered.rect.max).length() < 0.1,
            "{label} should not expand on hover: {:?} -> {:?}",
            idle.rect,
            hovered.rect
        );
    }
}

fn painted_button_frame(
    harness: &Harness<'_, VoxelInkApp>,
    label: &str,
) -> egui::epaint::RectShape {
    fn collect_rects(shape: &egui::epaint::Shape, rects: &mut Vec<egui::epaint::RectShape>) {
        match shape {
            egui::epaint::Shape::Rect(rect) => rects.push(rect.clone()),
            egui::epaint::Shape::Vec(children) => {
                for child in children {
                    collect_rects(child, rects);
                }
            }
            _ => {}
        }
    }

    let target = harness.get_by_label(label).rect();
    let mut rects = Vec::new();
    for clipped in &harness.output().shapes {
        collect_rects(&clipped.shape, &mut rects);
    }
    rects
        .into_iter()
        .filter(|shape| {
            shape.fill != egui::Color32::TRANSPARENT
                && shape.rect.contains(target.center())
                && (shape.rect.width() - target.width()).abs() < 4.0
                && (shape.rect.height() - target.height()).abs() < 4.0
        })
        .min_by(|left, right| {
            let left_delta = (left.rect.width() - target.width()).abs()
                + (left.rect.height() - target.height()).abs();
            let right_delta = (right.rect.width() - target.width()).abs()
                + (right.rect.height() - target.height()).abs();
            left_delta.total_cmp(&right_delta)
        })
        .unwrap_or_else(|| panic!("could not find the painted frame for {label} at {target:?}"))
}

#[test]
fn repair_panel_guidance_and_controls_stay_inside_the_panel() {
    let harness = app_harness_with_size(None, [900.0, 620.0]);
    let panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    let content_right = panel.right() - 12.0;

    for label in [
        "Choose the repair workflow that fits the volume.",
        "Paint missing voxels or bridge gaps.",
        "Adjust flight movement, collision, and voxel surface detail.",
        "Collide with solid voxels",
        "Show voxel outlines (V)",
        "Show leak light (C)",
        "Fill empty regions that cannot reach a volume boundary.",
        "Fill enclosed cavities",
    ] {
        let rect = harness.get_by_label(label).rect();
        assert!(
            rect.right() <= content_right,
            "{label:?} extends beyond the repair panel {panel:?}: {rect:?}"
        );
    }
    for removed_label in ["01", "02", "No point selection is needed."] {
        assert!(
            harness.query_by_label_contains(removed_label).is_none(),
            "obsolete workflow sequencing text {removed_label:?} should not be shown"
        );
    }
}

#[test]
fn loaded_repair_cards_keep_their_gutter_when_the_scrollbar_appears() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("scrolling-repair-panel.binvox");
    write_binvox(&path, [5, 5, 5], &[0; 125]);
    let mut harness = app_harness_with_size(Some(path), [900.0, 620.0]);
    wait_for_label(&mut harness, "5 × 5 × 5");

    let panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    let inspect_card = harness.get_by_label("Seal openings workflow").rect();
    let inspect_left_margin = inspect_card.left() - panel.left();
    let inspect_right_margin = panel.right() - inspect_card.right();
    let scroll_bar_width = egui::style::ScrollStyle::solid().allocated_width();
    assert!(
        inspect_left_margin >= 11.0
            && inspect_right_margin >= inspect_left_margin + scroll_bar_width - 1.0,
        "Inspect lost its content gutter or scrollbar rail: {inspect_left_margin} vs {inspect_right_margin}"
    );

    harness.key_press(egui::Key::B);
    for _ in 0..4 {
        harness.step();
    }

    let paint_card = harness.get_by_label("Seal openings workflow").rect();
    assert!(
        paint_card.height() > inspect_card.height() + 100.0,
        "Paint should reveal its brush settings below the compact Inspect card: {inspect_card:?} -> {paint_card:?}"
    );
    for label in [
        "Seal openings workflow",
        "3D view settings",
        "Fill interior workflow",
    ] {
        let card = harness.get_by_label(label).rect();
        let left_margin = card.left() - panel.left();
        let right_margin = panel.right() - card.right();
        assert!(
            left_margin >= 11.0 && right_margin >= 11.0,
            "{label:?} lost its panel margin after scrolling: panel {panel:?}, card {card:?}"
        );
        assert!(
            right_margin >= left_margin + scroll_bar_width - 1.0,
            "{label:?} does not reserve its scrollbar outside the content gutter: {left_margin} vs {right_margin}"
        );
    }
}

#[test]
fn expanded_workspace_keeps_repair_cards_inside_the_parent_gutter() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("expanded-repair-panel.nii");
    write_nifti_u8(&path, [5, 5, 5], &[0; 125]);
    let mut harness = app_harness_with_size(Some(path), [1_293.0, 816.0]);
    wait_for_label(&mut harness, "5 × 5 × 5");
    let initial_panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    assert!(
        initial_panel.width() <= 321.0,
        "millimetre controls expanded the repair panel without user input: {initial_panel:?}"
    );
    let resize_start = egui::pos2(initial_panel.right(), initial_panel.center().y);
    let resize_target = resize_start + egui::vec2(160.0, 0.0);
    harness.hover_at(resize_start);
    harness.step();
    harness.drag_at(resize_start);
    harness.step();
    harness.hover_at(resize_target);
    harness.step();
    harness.drop_at(resize_target);
    for _ in 0..3 {
        harness.step();
    }
    let resized_panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    assert!(
        resized_panel.width() > initial_panel.width() + 50.0,
        "the regression must exercise a wide repair panel: {initial_panel:?} -> {resized_panel:?}"
    );
    harness.key_press(egui::Key::B);
    harness.step();
    harness.get_by_label("Full screen 3D").click_accesskit();
    for _ in 0..4 {
        harness.step();
    }

    let panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    let scroll_bar_width = egui::style::ScrollStyle::solid().allocated_width();
    for label in [
        "Seal openings workflow",
        "3D view settings",
        "Fill interior workflow",
    ] {
        let card = harness.get_by_label(label).rect();
        let left_margin = card.left() - panel.left();
        let right_margin = panel.right() - card.right();
        assert!(
            left_margin >= 11.0 && right_margin >= left_margin + scroll_bar_width - 1.0,
            "{label:?} escaped the repair panel gutter in the expanded workspace: panel {panel:?}, card {card:?}"
        );
    }
}

#[test]
fn zoomed_focused_slice_outline_is_clipped_to_its_editor() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("focused-slice-outline.binvox");
    write_binvox(&path, [4, 3, 2], &[0; 24]);
    let mut harness = app_harness_with_size(Some(path), [900.0, 700.0]);
    wait_for_label(&mut harness, "4 × 3 × 2");

    let editor = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .click();
    harness.step();
    harness.hover_at(editor.center());
    harness
        .input_mut()
        .events
        .push(egui::Event::ModifiersChanged(egui::Modifiers::CTRL));
    harness.input_mut().events.push(egui::Event::Zoom(2.5));
    harness.step();
    harness
        .input_mut()
        .events
        .push(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
    harness.step();

    fn collect_focus_outlines(
        shape: &egui::epaint::Shape,
        clip_rect: egui::Rect,
        outlines: &mut Vec<(egui::Rect, egui::Rect)>,
    ) {
        match shape {
            egui::epaint::Shape::Rect(rect)
                if rect.stroke.width == 2.0 && rect.stroke.color == FOCUS =>
            {
                outlines.push((rect.rect, clip_rect));
            }
            egui::epaint::Shape::Vec(shapes) => {
                for shape in shapes {
                    collect_focus_outlines(shape, clip_rect, outlines);
                }
            }
            _ => {}
        }
    }

    let mut outlines = Vec::new();
    for clipped in &harness.output().shapes {
        collect_focus_outlines(&clipped.shape, clipped.clip_rect, &mut outlines);
    }
    let (outline, clip_rect) = outlines
        .into_iter()
        .find(|(outline, _)| outline.width() > editor.width() || outline.height() > editor.height())
        .expect("the focused zoomed slice should paint an oversized focus outline");
    let editor = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    assert!(
        !clip_rect.contains_rect(outline),
        "the regression needs an outline that actually crosses its clip: {outline:?} inside {clip_rect:?}"
    );
    assert!(
        (clip_rect.min - editor.min).length() < 1.0 && (clip_rect.max - editor.max).length() < 1.0,
        "the focused slice outline clip {clip_rect:?} does not match its editor {editor:?}"
    );

    fn collect_painted_shapes<'a>(
        shape: &'a egui::epaint::Shape,
        shapes: &mut Vec<&'a egui::epaint::Shape>,
    ) {
        if let egui::epaint::Shape::Vec(children) = shape {
            for child in children {
                collect_painted_shapes(child, shapes);
            }
        } else {
            shapes.push(shape);
        }
    }

    let mut painted_shapes = Vec::new();
    for clipped in &harness.output().shapes {
        collect_painted_shapes(&clipped.shape, &mut painted_shapes);
    }
    let (hint_text_index, hint_text) = painted_shapes
        .iter()
        .enumerate()
        .find_map(|(index, shape)| match shape {
            egui::epaint::Shape::Text(text) if text.galley.text().starts_with("Wheel") => {
                Some((index, text))
            }
            _ => None,
        })
        .expect("the slice interaction hint should be painted");
    let hint_text_rect = hint_text.visual_bounding_rect();
    let (hint_background_index, hint_rect) = painted_shapes[..hint_text_index]
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, shape)| match shape {
            egui::epaint::Shape::Rect(rect)
                if rect.fill.a() > 200 && rect.rect.contains_rect(hint_text_rect) =>
            {
                Some((index, rect.rect))
            }
            _ => None,
        })
        .expect("the slice interaction hint should have an opaque background");
    let marks = [FOCUS, CORONAL, SAGITTAL];
    let overlapping_slice_marks = painted_shapes
        .iter()
        .enumerate()
        .filter_map(|(index, shape)| match shape {
            egui::epaint::Shape::LineSegment { points, stroke }
                if marks.contains(&stroke.color)
                    && egui::Rect::from_two_pos(points[0], points[1])
                        .expand(stroke.width.max(0.5))
                        .intersects(hint_rect) =>
            {
                Some(index)
            }
            egui::epaint::Shape::Rect(rect)
                if marks.contains(&rect.stroke.color) && rect.rect.intersects(hint_rect) =>
            {
                Some(index)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(
        overlapping_slice_marks.len() >= 2,
        "the regression needs both focused-slice and crosshair marks under the hint: {overlapping_slice_marks:?}"
    );
    assert!(
        overlapping_slice_marks
            .iter()
            .all(|index| *index < hint_background_index),
        "slice marks were painted above the interaction hint: marks {overlapping_slice_marks:?}, hint background {hint_background_index}"
    );
}

#[test]
fn slice_hover_previews_paint_and_erase_in_every_intersected_pane() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("slice-tool-previews.binvox");
    write_binvox(&path, [512, 512, 3], &vec![0; 512 * 512 * 3]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "512 × 512 × 3");
    let pane_labels = [
        "Axial slice editor",
        "Coronal slice editor",
        "Sagittal slice editor",
    ];
    let axial = harness
        .get_by_role_and_label(Role::Image, pane_labels[0])
        .rect();

    harness.key_press(egui::Key::B);
    harness.step();
    harness.hover_at(axial.center());
    wait_for_slice_preview_kind(
        &mut harness,
        VoxelHighlightKind::Paint,
        &pane_labels,
        Duration::from_secs(3),
    );
    assert!(
        painted_slice_preview_lines(&harness, VoxelHighlightKind::Paint)
            .iter()
            .any(|(bounds, _, segment_length, stroke_width)| {
                bounds.intersects(axial)
                    && *segment_length < 1.0
                    && (*stroke_width - 1.35).abs() < f32::EPSILON
            }),
        "the high-resolution slice should retain a screen-space outline when a voxel projects below one pixel"
    );

    queue_same_frame_primary_click(&mut harness, axial.center());
    harness.step();
    wait_for_occupied_count_above(&mut harness, 0, Duration::from_secs(3));
    harness.key_press(egui::Key::E);
    harness.step();
    harness.hover_at(axial.center());
    wait_for_slice_preview_kind(
        &mut harness,
        VoxelHighlightKind::Erase,
        &pane_labels,
        Duration::from_secs(3),
    );

    harness.hover_at(egui::pos2(1.0, 1.0));
    wait_for_slice_preview_absence(
        &mut harness,
        &[VoxelHighlightKind::Paint, VoxelHighlightKind::Erase],
        &pane_labels,
        Duration::from_secs(3),
    );
}

#[test]
fn slice_bridge_preview_keeps_anchor_and_path_visible_across_intersections() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("slice-bridge-preview.binvox");
    write_binvox(&path, [33, 9, 3], &[0; 33 * 9 * 3]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "33 × 9 × 3");
    harness.key_press(egui::Key::L);
    harness.step();

    let pane_labels = [
        "Axial slice editor",
        "Coronal slice editor",
        "Sagittal slice editor",
    ];
    let axial = harness
        .get_by_role_and_label(Role::Image, pane_labels[0])
        .rect();
    let start = axial.center();
    let end = egui::pos2(axial.left() + axial.width() * 0.8, axial.center().y);
    harness.hover_at(start);
    wait_for_slice_preview_kind(
        &mut harness,
        VoxelHighlightKind::BridgeAnchor,
        &pane_labels,
        Duration::from_secs(3),
    );

    queue_primary_button(&mut harness, start, true);
    harness.step();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    harness.hover_at(end);
    wait_for_slice_preview_kind(
        &mut harness,
        VoxelHighlightKind::BridgePath,
        &pane_labels,
        Duration::from_secs(3),
    );
    assert_slice_preview_kind_in_panes(&harness, VoxelHighlightKind::BridgeAnchor, &pane_labels);

    harness.key_press(egui::Key::Escape);
    harness.step();
    wait_for_slice_preview_absence(
        &mut harness,
        &[
            VoxelHighlightKind::BridgeAnchor,
            VoxelHighlightKind::BridgePath,
        ],
        &pane_labels,
        Duration::from_secs(3),
    );
}

#[test]
fn slice_tool_previews_recover_after_restoring_the_3d_view() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("slice-preview-after-3d.binvox");
    let dimensions = [33, 33, 33];
    let mut occupancy = vec![0; 33 * 33 * 33];
    occupancy[16 + 33 * (16 + 33 * 16)] = 1;
    write_binvox(&path, dimensions, &occupancy);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "33 × 33 × 33");
    harness.get_by_label("Fly view").click_accesskit();
    harness.step();
    let pane_labels = [
        "Axial slice editor",
        "Coronal slice editor",
        "Sagittal slice editor",
    ];

    for (tool_key, kind) in [
        (egui::Key::B, VoxelHighlightKind::Paint),
        (egui::Key::E, VoxelHighlightKind::Erase),
        (egui::Key::L, VoxelHighlightKind::BridgeAnchor),
    ] {
        harness.key_press(tool_key);
        harness.step();
        harness.get_by_label("Full screen 3D").click_accesskit();
        harness.step();
        harness.step();
        let volume = harness.get_by_label("Interactive 3D volume editor").rect();
        harness.hover_at(volume.center());
        harness.step();

        harness.get_by_label("Restore four views").click_accesskit();
        harness.step();
        harness.step();
        let axial = harness
            .get_by_role_and_label(Role::Image, pane_labels[0])
            .rect();
        harness.hover_at(axial.center());
        wait_for_slice_preview_kind(&mut harness, kind, &pane_labels, Duration::from_secs(3));
    }
}

#[test]
fn loaded_document_has_synchronized_named_panes_and_keyboard_editing() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("keyboard.binvox");
    write_binvox(&path, [4, 3, 2], &[0; 24]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "4 × 3 × 2");

    assert!(!harness.get_by_label("Save").accesskit_node().is_disabled());
    for (role, label) in [
        (Role::Image, "Axial slice editor"),
        (Role::Image, "Coronal slice editor"),
        (Role::Image, "Sagittal slice editor"),
        (Role::Unknown, "Interactive 3D volume editor"),
    ] {
        assert_eq!(
            harness
                .get_by_role_and_label(role, label)
                .accesskit_node()
                .label(),
            Some(label.to_owned())
        );
    }

    harness.key_press(egui::Key::ArrowRight);
    harness.step();
    wait_for_label(&mut harness, "cursor 3, 1, 1");
    harness.key_press(egui::Key::PageDown);
    harness.step();
    wait_for_label(&mut harness, "cursor 3, 1, 0");

    harness.key_press(egui::Key::B);
    harness.step();
    harness.key_press(egui::Key::Space);
    harness.step();
    wait_for_label(&mut harness, "7 occupied");
    wait_for_label(&mut harness, "modified");
    assert_eq!(tool_toggled(&harness, "Paint (B)"), Some(Toggled::True));
}

#[test]
fn a_same_frame_slice_click_applies_and_completes_one_edit() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("quick-click.binvox");
    write_binvox(&path, [5, 5, 1], &[0; 25]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "5 × 5 × 1");
    harness.key_press(egui::Key::B);
    harness.step();

    harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .click();
    harness.step();

    wait_for_label(&mut harness, "13 occupied");
    wait_for_label(&mut harness, "modified");
}

#[test]
fn a_same_frame_slice_drag_keeps_distinct_press_and_release_samples() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("quick-drag.binvox");
    write_binvox(&path, [20, 7, 1], &[0; 140]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "20 × 7 × 1");
    harness.key_press(egui::Key::B);
    harness.step();

    let rect = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    let press = egui::pos2(rect.left() + rect.width() * 0.2, rect.center().y);
    let release = egui::pos2(rect.left() + rect.width() * 0.8, rect.center().y);
    for (pos, pressed) in [(press, true), (release, false)] {
        harness.input_mut().events.push(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        });
    }
    harness.step();

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if current_occupied_count(&harness).is_some_and(|count| count > 13) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "same-frame drag collapsed to one brush footprint: {:?}",
            current_occupied_count(&harness)
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    wait_for_label(&mut harness, "modified");
}

#[test]
fn fly_selector_is_accessible_without_resizing_and_expand_stays_independent() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("fly-selector.binvox");
    write_binvox(&path, [4, 3, 2], &[0; 24]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "4 × 3 × 2");

    let orbit = harness.get_by_label("Orbit view");
    let fly = harness.get_by_label("Fly view");
    let reset = harness.get_by_label("Reset view (Home)");
    let expand = harness.get_by_label("Full screen 3D");
    let selector_gap = fly.rect().left() - orbit.rect().right();
    let reset_gap = reset.rect().left() - fly.rect().right();
    let expand_gap = expand.rect().left() - reset.rect().right();
    // Orbit and Fly are one switch whose frame reaches 2 pt past its segments.
    assert!(
        (selector_gap - 2.0).abs() < 0.1 && (reset_gap - 2.0 - expand_gap).abs() < 0.1,
        "uneven 3D header: Orbit/Fly={selector_gap}, Fly/Reset={reset_gap}, Reset/Expand={expand_gap}"
    );
    assert_eq!(orbit.accesskit_node().toggled(), Some(Toggled::True));
    assert_eq!(fly.accesskit_node().toggled(), Some(Toggled::False));
    assert_selected_view_button_text(&harness, "Orbit view", "Orbit");

    let level_movement = harness.get_by_label("Level");
    let view_relative_movement = harness.get_by_label("Free flight");
    assert_eq!(
        level_movement.accesskit_node().toggled(),
        Some(Toggled::True)
    );
    assert_eq!(
        view_relative_movement.accesskit_node().toggled(),
        Some(Toggled::False)
    );
    assert_eq!(
        harness
            .get_by_label("Collide with solid voxels")
            .accesskit_node()
            .toggled(),
        Some(Toggled::False)
    );

    let initial_editor = harness.get_by_label("Interactive 3D volume editor").rect();
    view_relative_movement.click_accesskit();
    harness.step();
    harness.step();
    assert_eq!(
        harness
            .get_by_label("Free flight")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );
    assert_eq!(
        harness.get_by_label("Level").accesskit_node().toggled(),
        Some(Toggled::False)
    );
    assert_rect_near(
        harness.get_by_label("Interactive 3D volume editor").rect(),
        initial_editor,
    );

    harness.get_by_label("Level").click_accesskit();
    harness.step();
    harness.step();
    assert_eq!(
        harness.get_by_label("Level").accesskit_node().toggled(),
        Some(Toggled::True)
    );

    harness
        .get_by_label("Collide with solid voxels")
        .click_accesskit();
    harness.step();
    assert_eq!(
        harness
            .get_by_label("Collide with solid voxels")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );
    assert_rect_near(
        harness.get_by_label("Interactive 3D volume editor").rect(),
        initial_editor,
    );
    harness
        .get_by_label("Collide with solid voxels")
        .click_accesskit();
    harness.step();
    assert_eq!(
        harness
            .get_by_label("Collide with solid voxels")
            .accesskit_node()
            .toggled(),
        Some(Toggled::False)
    );

    let fly_speed = harness.get_by_role_and_label(Role::Slider, "Flight speed");
    assert!(
        fly_speed.accesskit_node().is_disabled(),
        "flight speed must wait until the first Fly viewpoint is initialized"
    );
    assert_eq!(
        harness
            .get_by_label("Show voxel outlines (V)")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );

    harness.get_by_label("Fly view").click_accesskit();
    harness.step();
    harness.step();

    assert_eq!(
        harness
            .get_by_label("Orbit view")
            .accesskit_node()
            .toggled(),
        Some(Toggled::False)
    );
    assert_eq!(
        harness.get_by_label("Fly view").accesskit_node().toggled(),
        Some(Toggled::True)
    );
    assert_selected_view_button_text(&harness, "Fly view", "Fly");
    let fly_speed = harness.get_by_role_and_label(Role::Slider, "Flight speed");
    assert!(!fly_speed.accesskit_node().is_disabled());
    let speed = fly_speed.accesskit_node().numeric_value().unwrap();
    let minimum = fly_speed.accesskit_node().min_numeric_value().unwrap();
    let maximum = fly_speed.accesskit_node().max_numeric_value().unwrap();
    assert!(
        speed >= maximum * 0.074 && speed <= maximum * 0.076,
        "the initial Fly speed should be 7.5% of the available maximum: {speed} / {maximum}"
    );
    assert!(
        minimum >= maximum * 0.000_99 && minimum <= maximum * 0.001_01,
        "the minimum Fly speed should be 0.1% of the available maximum: {minimum} / {maximum}"
    );

    harness
        .get_by_label("Show voxel outlines (V)")
        .click_accesskit();
    harness.step();
    assert_eq!(
        harness
            .get_by_label("Show voxel outlines (V)")
            .accesskit_node()
            .toggled(),
        Some(Toggled::False)
    );
    assert_rect_near(
        harness.get_by_label("Interactive 3D volume editor").rect(),
        initial_editor,
    );
    assert!(
        harness
            .query_by_label("Click the 3D view to capture the mouse")
            .is_some()
    );

    harness.get_by_label("Full screen 3D").click_accesskit();
    harness.step();
    harness.step();

    let expanded_editor = harness.get_by_label("Interactive 3D volume editor").rect();
    assert!(
        expanded_editor.width() > initial_editor.width()
            && expanded_editor.height() > initial_editor.height(),
        "Expand did not remain independent of Fly mode: {initial_editor:?} -> {expanded_editor:?}"
    );
    assert!(harness.query_by_label("Restore four views").is_some());
    assert_eq!(
        harness.get_by_label("Fly view").accesskit_node().toggled(),
        Some(Toggled::True)
    );
}

#[test]
fn leak_light_control_prepares_once_and_reach_changes_immediately() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("leak-light-controls.nii");
    let dimensions = [7, 7, 7];
    let mut occupancy = vec![1; 343];
    let index = |voxel: [u32; 3]| {
        (voxel[0] + dimensions[0] * (voxel[1] + dimensions[1] * voxel[2])) as usize
    };
    for voxel in [[0, 3, 3], [1, 3, 3], [2, 3, 3], [2, 2, 3], [2, 2, 2]] {
        occupancy[index(voxel)] = 0;
    }
    write_nifti_u8(&path, dimensions, &occupancy);
    let mut harness = app_harness_with_size(Some(path), [900.0, 620.0]);
    wait_for_label(&mut harness, "7 × 7 × 7");

    let control = harness.get_by_label("Show leak light (C)");
    assert_eq!(control.accesskit_node().toggled(), Some(Toggled::False));
    control.scroll_to_me();
    for _ in 0..3 {
        harness.step();
    }
    wait_for_label(&mut harness, "Leak light is ready to show.");
    harness
        .get_by_label("Show leak light (C)")
        .click_accesskit();
    wait_for_label(&mut harness, "Leak light is ready.");
    assert!(harness.query_by_label("Computing leak paths…").is_none());
    assert_eq!(
        harness
            .get_by_label("Show leak light (C)")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );
    let reach_label = "Light reach in millimetres (half-brightness distance)";
    let slider = harness.get_by_role_and_label(Role::Slider, reach_label);
    let value = harness.get_by_role_and_label(Role::SpinButton, reach_label);
    assert!(!slider.accesskit_node().is_disabled());
    let panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    assert!(
        slider.rect().right() <= value.rect().left()
            && value.rect().right() <= panel.right() - 12.0,
        "the light-reach controls overlapped or escaped the repair-panel gutter: {:?}, {:?} outside {panel:?}",
        slider.rect(),
        value.rect()
    );
    let selected_reach = drag_slider_to_minimum(&mut harness, reach_label);
    assert!(harness.query_by_label("Leak light is ready.").is_some());
    assert!(harness.query_by_label("Computing leak paths…").is_none());
    assert!(
        harness
            .query_by_label("Preparing leak-light shading…")
            .is_none()
    );
    assert_eq!(
        harness
            .get_by_role_and_label(Role::Slider, reach_label)
            .accesskit_node()
            .numeric_value(),
        Some(selected_reach),
        "the renderer-only reach update moved the slider away from its selected minimum"
    );

    harness.key_press(egui::Key::C);
    harness.step();
    assert_eq!(
        harness
            .get_by_label("Show leak light (C)")
            .accesskit_node()
            .toggled(),
        Some(Toggled::False)
    );

    harness.key_press(egui::Key::C);
    wait_for_label(&mut harness, "Leak light is ready.");
    assert_eq!(
        harness
            .get_by_label("Show leak light (C)")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );
}

#[test]
fn fly_speed_slider_keeps_its_minimum_when_the_viewport_captures() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("fly-speed-capture.binvox");
    write_binvox(&path, [9, 9, 9], &[1; 729]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "729 occupied");

    harness.get_by_label("Fly view").click_accesskit();
    harness.step();
    harness.step();

    let selected_speed = drag_slider_to_minimum(&mut harness, "Flight speed");

    let viewport_center = harness
        .get_by_label("Interactive 3D volume editor")
        .rect()
        .center();
    queue_primary_button(&mut harness, viewport_center, true);
    harness.step();
    queue_primary_button(&mut harness, viewport_center, false);
    harness.input_mut().events.push(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, f32::MAX),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: egui::Modifiers::NONE,
    });
    harness.step();
    harness.step();

    let captured_speed = harness
        .get_by_role_and_label(Role::Slider, "Flight speed")
        .accesskit_node()
        .numeric_value()
        .unwrap();
    assert_eq!(
        captured_speed, selected_speed,
        "a pointer-lock wheel spike during the capture release changed the selected speed"
    );

    harness.input_mut().events.push(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, 120.0),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: egui::Modifiers::NONE,
    });
    harness.step();
    harness.step();
    let adjusted_speed = harness
        .get_by_role_and_label(Role::Slider, "Flight speed")
        .accesskit_node()
        .numeric_value()
        .unwrap();
    assert!(
        adjusted_speed > selected_speed,
        "the wheel should adjust speed after the capture click is fully released"
    );
}

#[test]
fn brush_diameter_sliders_keep_their_minimum_when_fly_captures() {
    let directory = tempdir().unwrap();
    let binvox_path = directory.path().join("brush-capture.binvox");
    write_binvox(&binvox_path, [5, 5, 5], &[1; 125]);
    assert_brush_minimum_survives_fly_capture(
        binvox_path,
        "125 occupied",
        "Brush diameter in voxels (- / +)",
    );

    let nifti_path = directory.path().join("brush-capture.nii");
    write_nifti_u8(&nifti_path, [5, 5, 5], &[1; 125]);
    assert_brush_minimum_survives_fly_capture(
        nifti_path,
        "125 occupied",
        "Brush diameter in millimetres (- / +)",
    );
}

#[test]
fn captured_fly_shortcuts_change_editing_and_view_settings_without_releasing() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("fly-settings-shortcuts.nii");
    write_nifti_u8(&path, [9, 9, 9], &[1; 729]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "729 occupied");
    harness.key_press(egui::Key::B);
    harness.step();
    harness.get_by_label("Fly view").click_accesskit();
    harness.step();

    let viewport_center = harness
        .get_by_label("Interactive 3D volume editor")
        .rect()
        .center();
    queue_same_frame_primary_click(&mut harness, viewport_center);
    harness.step();
    assert!(
        harness
            .query_by_label("Mouse captured; press Escape to release")
            .is_some()
    );

    let millimetre_label = "Brush diameter in millimetres (- / +)";
    let initial_diameter = harness
        .get_by_role_and_label(Role::Slider, millimetre_label)
        .accesskit_node()
        .numeric_value()
        .unwrap();
    harness.key_press(egui::Key::Plus);
    harness.step();
    assert_eq!(
        harness
            .get_by_role_and_label(Role::Slider, millimetre_label)
            .accesskit_node()
            .numeric_value(),
        Some(initial_diameter + 0.5)
    );
    harness.key_press(egui::Key::Minus);
    harness.step();
    assert_eq!(
        harness
            .get_by_role_and_label(Role::Slider, millimetre_label)
            .accesskit_node()
            .numeric_value(),
        Some(initial_diameter)
    );

    harness.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::Q);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Square (Q)"), Some(Toggled::True));
    harness.key_press(egui::Key::R);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Round (R)"), Some(Toggled::True));
    harness.key_press(egui::Key::Num3);
    harness.step();
    assert_eq!(tool_toggled(&harness, "3D volume (3)"), Some(Toggled::True));
    harness.key_press(egui::Key::Num1);
    harness.step();
    assert_eq!(tool_toggled(&harness, "One slice (1)"), Some(Toggled::True));

    harness.key_press(egui::Key::U);
    harness.step();
    assert!(
        harness
            .query_by_role_and_label(Role::Slider, "Brush diameter in voxels (- / +)")
            .is_some()
    );
    harness.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::Plus);
    harness.step();
    assert_eq!(
        harness
            .get_by_role_and_label(Role::Slider, "Brush diameter in voxels (- / +)")
            .accesskit_node()
            .numeric_value(),
        Some(7.0),
        "Shift+Plus should adjust the brush on layouts that require Shift for +"
    );
    let outlines_before = harness
        .get_by_label("Show voxel outlines (V)")
        .accesskit_node()
        .toggled();
    harness.key_press(egui::Key::V);
    harness.step();
    assert_ne!(
        harness
            .get_by_label("Show voxel outlines (V)")
            .accesskit_node()
            .toggled(),
        outlines_before
    );

    harness.key_press(egui::Key::Home);
    harness.step();
    assert!(
        harness
            .query_by_label("Mouse captured; press Escape to release")
            .is_some(),
        "settings shortcuts and Home must retain Fly capture"
    );
}

#[test]
fn bridge_keeps_its_starting_brush_when_a_shortcut_changes_the_next_stroke() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("bridge-frozen-shortcut.binvox");
    write_binvox(&path, [15, 5, 1], &[0; 75]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "0 occupied");
    harness.key_press(egui::Key::L);
    harness.step();
    harness.key_press(egui::Key::U);
    harness.step();
    assert!(
        harness
            .query_by_label_contains("no physical units")
            .is_some(),
        "U should explain why millimetre sizing is unavailable"
    );

    let slice = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    let start = egui::pos2(slice.left() + slice.width() * 0.15, slice.center().y);
    let end = egui::pos2(slice.left() + slice.width() * 0.85, slice.center().y);
    queue_primary_button(&mut harness, start, true);
    harness.step();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    harness.key_press(egui::Key::Plus);
    harness.step();
    assert!(
        harness
            .query_by_label_contains("updated for the next stroke")
            .is_some()
    );
    assert_eq!(
        harness
            .get_by_role_and_label(Role::Slider, "Brush diameter in voxels (- / +)")
            .accesskit_node()
            .numeric_value(),
        Some(7.0)
    );
    harness.hover_at(end);
    harness.step();
    queue_primary_button(&mut harness, end, false);
    wait_for_occupied_count_above(&mut harness, 0, Duration::from_secs(3));
    assert_eq!(
        current_occupied_count(&harness),
        Some(63),
        "the in-progress bridge should retain its starting five-voxel brush"
    );
}

#[test]
fn paint_keeps_its_starting_brush_when_diameter_changes_while_held() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("paint-frozen-shortcut.binvox");
    write_binvox(&path, [15, 15, 1], &[0; 225]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "0 occupied");
    harness.key_press(egui::Key::B);
    harness.step();

    let center = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect()
        .center();
    queue_primary_button(&mut harness, center, true);
    harness.step();
    harness.key_press(egui::Key::Plus);
    harness.step();
    assert!(
        harness
            .query_by_label_contains("updated for the next stroke")
            .is_some()
    );
    queue_primary_button(&mut harness, center, false);
    wait_for_occupied_count_above(&mut harness, 0, Duration::from_secs(3));
    assert_eq!(
        current_occupied_count(&harness),
        Some(13),
        "the active Paint stroke should retain its starting five-voxel round brush"
    );
}

#[test]
fn fly_capture_is_first_click_safe_edits_with_erase_and_suppresses_shortcuts() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("fly-edit.binvox");
    let dimensions = [9, 9, 9];
    let initial_occupied = u64::from(dimensions.into_iter().product::<u32>());
    write_binvox(
        &path,
        dimensions,
        &vec![1; usize::try_from(initial_occupied).unwrap()],
    );
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "729 occupied");

    harness.key_press(egui::Key::E);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Erase (E)"), Some(Toggled::True));
    harness.get_by_label("Fly view").click_accesskit();
    harness.step();
    harness.get_by_label("Full screen 3D").click_accesskit();
    harness.step();
    harness.step();

    let capture_position = harness
        .get_by_label("Interactive 3D volume editor")
        .rect()
        .center();
    queue_same_frame_primary_click(&mut harness, capture_position);
    harness.step();

    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::Locked),
            egui::ViewportCommand::CursorVisible(false),
        ],
    );
    assert!(
        harness
            .query_by_label("Mouse captured; press Escape to release")
            .is_some()
    );
    assert!(
        harness
            .query_by_label("Click the 3D view to capture the mouse")
            .is_none()
    );
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    assert_eq!(
        current_occupied_count(&harness),
        Some(initial_occupied),
        "the click that captured the cursor must never edit"
    );

    queue_same_frame_primary_click(&mut harness, capture_position);
    harness.step();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if current_occupied_count(&harness).is_some_and(|count| count < initial_occupied) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "a captured Erase click did not edit the center-ray surface: {:?}",
            current_occupied_count(&harness)
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    wait_for_label(&mut harness, "modified");
    let erased_occupied = current_occupied_count(&harness).unwrap();

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
    harness.step();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if current_occupied_count(&harness) == Some(initial_occupied) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Ctrl+Z did not undo while Fly capture remained active: {:?}",
            current_occupied_count(&harness)
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    assert!(
        harness
            .query_by_label("Mouse captured; press Escape to release")
            .is_some(),
        "undo must not release Fly capture"
    );

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Y);
    harness.step();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if current_occupied_count(&harness) == Some(erased_occupied) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Ctrl+Y did not redo while Fly capture remained active: {:?}",
            current_occupied_count(&harness)
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::W);
    harness.step();
    assert!(
        harness.query_by_label("Save changes?").is_none(),
        "Ctrl+W must be suppressed while Ctrl is the Fly boost modifier"
    );
    assert!(
        harness
            .query_by_label("Mouse captured; press Escape to release")
            .is_some()
    );

    harness.key_press(egui::Key::B);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Paint (B)"), Some(Toggled::True));

    harness.key_down(egui::Key::Escape);
    harness.step();
    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::None),
            egui::ViewportCommand::CursorVisible(true),
        ],
    );
    assert!(
        harness
            .query_by_label("Click the 3D view to capture the mouse")
            .is_some()
    );
    assert!(
        harness.query_by_label("Restore four views").is_some(),
        "the Escape that releases Fly capture must not also restore the grid"
    );
    harness.key_up(egui::Key::Escape);
    harness.step();

    harness.key_down(egui::Key::Escape);
    harness.step();
    harness.key_up(egui::Key::Escape);
    harness.step();
    harness.step();
    for editor in [
        "Axial slice editor",
        "Coronal slice editor",
        "Sagittal slice editor",
        "Interactive 3D volume editor",
    ] {
        assert!(
            harness.query_by_label(editor).is_some(),
            "the second, uncaptured Escape did not restore {editor}"
        );
    }
}

#[test]
fn fly_tool_shortcut_and_click_in_one_frame_use_the_new_tool() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("fly-same-frame-tool-switch.binvox");
    let dimensions = [9, 9, 9];
    let mut occupancy = vec![0; dimensions.into_iter().product::<u32>() as usize];
    for z in 3..=5 {
        for y in 3..=5 {
            for x in 3..=5 {
                occupancy[(x + dimensions[0] * (y + dimensions[1] * z)) as usize] = 1;
            }
        }
    }
    let initial_occupied = occupancy.iter().map(|&value| u64::from(value)).sum::<u64>();
    write_binvox(&path, dimensions, &occupancy);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "27 occupied");

    harness.key_press(egui::Key::E);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Erase (E)"), Some(Toggled::True));
    harness.get_by_label("Fly view").click_accesskit();
    harness.step();
    let viewport_center = harness
        .get_by_label("Interactive 3D volume editor")
        .rect()
        .center();
    queue_same_frame_primary_click(&mut harness, viewport_center);
    harness.step();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    assert_eq!(current_occupied_count(&harness), Some(initial_occupied));

    harness.key_press(egui::Key::B);
    queue_same_frame_primary_click(&mut harness, viewport_center);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Paint (B)"), Some(Toggled::True));

    let deadline = Instant::now() + Duration::from_secs(3);
    let painted_occupied = loop {
        let occupied = current_occupied_count(&harness);
        if occupied.is_some_and(|count| count != initial_occupied) {
            assert!(
                occupied.unwrap() > initial_occupied,
                "Paint was selected in the click frame, but the old Erase tool removed voxels"
            );
            break occupied.unwrap();
        }
        assert!(
            Instant::now() < deadline,
            "the same-frame Paint click did not edit the center-ray surface"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    };
    let deadline = Instant::now() + Duration::from_secs(3);
    while harness.get_by_label("Undo").accesskit_node().is_disabled() {
        assert!(
            Instant::now() < deadline,
            "the same-frame Paint stroke did not finish"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }

    harness.key_press(egui::Key::E);
    queue_same_frame_primary_click(&mut harness, viewport_center);
    harness.step();
    assert_eq!(tool_toggled(&harness, "Erase (E)"), Some(Toggled::True));

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let occupied = current_occupied_count(&harness);
        if occupied.is_some_and(|count| count != painted_occupied) {
            assert!(
                occupied.unwrap() < painted_occupied,
                "Erase was selected in the click frame, but the old Paint tool added voxels"
            );
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the same-frame Erase click did not edit the center-ray surface"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
}

#[test]
fn fly_held_erase_stroke_updates_center_rays_and_completes() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("fly-held-erase.binvox");
    let dimensions = [15, 15, 15];
    let initial_occupied = u64::from(dimensions.into_iter().product::<u32>());
    write_binvox(
        &path,
        dimensions,
        &vec![1; usize::try_from(initial_occupied).unwrap()],
    );
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "3,375 occupied");

    harness.key_press(egui::Key::E);
    harness.step();
    harness.get_by_label("Fly view").click_accesskit();
    harness.step();

    let viewport_center = harness
        .get_by_label("Interactive 3D volume editor")
        .rect()
        .center();
    queue_same_frame_primary_click(&mut harness, viewport_center);
    harness.step();
    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::Locked),
            egui::ViewportCommand::CursorVisible(false),
        ],
    );

    queue_primary_button(&mut harness, viewport_center, true);
    harness.step();
    let deadline = Instant::now() + Duration::from_secs(3);
    let count_after_press = loop {
        if let Some(count) = current_occupied_count(&harness)
            && count < initial_occupied
        {
            break count;
        }
        assert!(
            Instant::now() < deadline,
            "the held Erase stroke did not apply its initial center ray: {:?}",
            current_occupied_count(&harness)
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    };
    assert!(
        harness.get_by_label("Undo").accesskit_node().is_disabled(),
        "Undo must remain unavailable until the held stroke is released"
    );

    harness.key_down(egui::Key::W);
    harness.step();
    for _ in 0..4 {
        harness
            .input_mut()
            .events
            .push(egui::Event::MouseMoved(egui::vec2(20.0, 0.0)));
        harness.step();
        thread::sleep(Duration::from_millis(2));
    }
    harness.key_up(egui::Key::W);
    harness.step();
    queue_primary_button(&mut harness, viewport_center, false);
    harness.step();

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let occupied = current_occupied_count(&harness);
        let undo_ready = !harness.get_by_label("Undo").accesskit_node().is_disabled();
        let modified = harness.query_by_label_contains("modified").is_some();
        if occupied.is_some_and(|count| count < count_after_press) && undo_ready && modified {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the moved held stroke did not add another footprint and complete: initial {initial_occupied}, after press {count_after_press}, current {occupied:?}, undo ready {undo_ready}, modified {modified}"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }

    harness.key_down(egui::Key::Escape);
    harness.step();
    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::None),
            egui::ViewportCommand::CursorVisible(true),
        ],
    );
    harness.key_up(egui::Key::Escape);
    harness.step();
}

#[test]
fn fly_capture_releases_on_focus_loss_and_mode_switch() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("fly-release.binvox");
    write_binvox(&path, [5, 5, 5], &[1; 125]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "125 occupied");

    harness.get_by_label("Fly view").click_accesskit();
    harness.step();
    let capture_position = harness
        .get_by_label("Interactive 3D volume editor")
        .rect()
        .center();
    queue_same_frame_primary_click(&mut harness, capture_position);
    harness.step();
    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::Locked),
            egui::ViewportCommand::CursorVisible(false),
        ],
    );

    harness
        .input_mut()
        .events
        .push(egui::Event::WindowFocused(false));
    harness.input_mut().focused = false;
    harness.step();
    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::None),
            egui::ViewportCommand::CursorVisible(true),
        ],
    );
    assert!(
        harness
            .query_by_label("Click the 3D view to capture the mouse")
            .is_some()
    );

    harness
        .input_mut()
        .events
        .push(egui::Event::WindowFocused(true));
    harness.input_mut().focused = true;
    harness.step();
    queue_same_frame_primary_click(&mut harness, capture_position);
    harness.step();
    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::Locked),
            egui::ViewportCommand::CursorVisible(false),
        ],
    );

    harness.get_by_label("Orbit view").click_accesskit();
    harness.step();
    assert_root_viewport_commands(
        &harness,
        &[
            egui::ViewportCommand::CursorGrab(egui::viewport::CursorGrab::None),
            egui::ViewportCommand::CursorVisible(true),
        ],
    );
    harness.step();
    assert_eq!(
        harness
            .get_by_label("Orbit view")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );
    assert!(
        harness
            .query_by_label("Mouse captured; press Escape to release")
            .is_none()
    );
    assert!(
        harness
            .query_by_label("Click the 3D view to capture the mouse")
            .is_none()
    );
}

#[test]
fn oversized_bridge_preview_is_nonmodal_recovers_and_commits_on_release() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("oversized-bridge-preview.binvox");
    let dimensions = [2_000, 101, 1];
    write_binvox(&path, dimensions, &vec![0; 2_000 * 101]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "0 occupied");
    harness.key_press(egui::Key::L);
    harness.step();
    drag_slider_to_maximum(&mut harness, "Brush diameter in voxels (- / +)");

    let slice = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    let start = egui::pos2(slice.left() + 1.0, slice.center().y);
    let far = egui::pos2(slice.right() - 1.0, slice.center().y);
    let near = egui::pos2(slice.left() + slice.width() * 0.2, slice.center().y);
    queue_primary_button(&mut harness, start, true);
    harness.step();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }

    harness.hover_at(far);
    wait_for_label_with_timeout(
        &mut harness,
        "Exact bridge preview unavailable",
        Duration::from_secs(30),
    );
    assert!(
        harness
            .query_by_label_contains("VoxelInk could not complete the operation")
            .is_none(),
        "an expected preview limit must not open an error dialog"
    );

    harness.hover_at(near);
    wait_for_label_absence_with_timeout(
        &mut harness,
        "Exact bridge preview unavailable",
        Duration::from_secs(30),
    );
    queue_primary_button(&mut harness, near, false);
    wait_for_occupied_count_above(&mut harness, 0, Duration::from_secs(20));
    assert!(
        harness
            .query_by_label_contains("VoxelInk could not complete the operation")
            .is_none(),
        "a bounded bridge commit should finish without a modal error"
    );
}

#[test]
fn local_sinus_nifti_keeps_an_oversized_bridge_drag_nonmodal() {
    let Some(source) = std::env::var_os("VOXEL_INK_CRANIOFACIAL_NIFTI") else {
        return;
    };
    let directory = tempdir().unwrap();
    let path = directory.path().join("sinus-bridge-regression.nii.gz");
    fs::copy(source, &path).unwrap();
    let mut harness = app_harness(Some(path));
    wait_for_label_with_timeout(&mut harness, "617 × 560 × 231", Duration::from_secs(15));
    harness.key_press(egui::Key::L);
    harness.step();
    drag_slider_to_maximum(&mut harness, "Brush diameter in millimetres (- / +)");

    let slice = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    let start = slice.left_top() + egui::vec2(2.0, 2.0);
    let far = slice.right_bottom() - egui::vec2(2.0, 2.0);
    queue_primary_button(&mut harness, start, true);
    harness.step();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
    harness.hover_at(far);
    wait_for_label_with_timeout(
        &mut harness,
        "Exact bridge preview unavailable",
        Duration::from_secs(20),
    );
    assert!(
        harness
            .query_by_label_contains("VoxelInk could not complete the operation")
            .is_none(),
        "the supplied NIfTI must not turn an unfinished oversized bridge into a modal error"
    );
    harness.key_press(egui::Key::Escape);
    harness.step();
    assert!(
        harness
            .query_by_label_contains("Exact bridge preview unavailable")
            .is_none(),
        "Escape should cancel the oversized bridge gesture"
    );
}

#[test]
fn every_view_can_use_the_full_workspace_and_escape_restores_the_grid() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("maximize.binvox");
    write_binvox(&path, [4, 3, 2], &[0; 24]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "4 × 3 × 2");

    for (button, visible_editor) in [
        ("Full screen Axial", "Axial slice editor"),
        ("Full screen Coronal", "Coronal slice editor"),
        ("Full screen Sagittal", "Sagittal slice editor"),
        ("Full screen 3D", "Interactive 3D volume editor"),
    ] {
        harness.get_by_label(button).click_accesskit();
        harness.step();
        harness.step();
        assert!(harness.query_by_label("Restore four views").is_some());
        for editor in [
            "Axial slice editor",
            "Coronal slice editor",
            "Sagittal slice editor",
            "Interactive 3D volume editor",
        ] {
            assert_eq!(
                harness.query_by_label(editor).is_some(),
                editor == visible_editor,
                "{button} showed the wrong workspace content"
            );
        }

        harness.key_press(egui::Key::Escape);
        harness.step();
        harness.step();
        for editor in [
            "Axial slice editor",
            "Coronal slice editor",
            "Sagittal slice editor",
            "Interactive 3D volume editor",
        ] {
            assert!(harness.query_by_label(editor).is_some());
        }
    }
    assert!(harness.query_by_label("Reset view (Home)").is_some());
}

#[test]
fn four_view_splitters_resize_the_grid_and_survive_full_screen_restore() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("resize-panes.binvox");
    write_binvox(&path, [4, 3, 2], &[0; 24]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "4 × 3 × 2");

    let column = harness
        .get_by_role_and_label(Role::Splitter, "Resize workspace columns")
        .rect();
    let row = harness
        .get_by_role_and_label(Role::Splitter, "Resize workspace rows")
        .rect();
    let column_grab = egui::pos2(column.center().x, column.top() + column.height() * 0.25);
    harness.hover_at(column_grab);
    harness.step();
    assert_eq!(
        harness.output().platform_output.cursor_icon,
        egui::CursorIcon::ResizeHorizontal
    );

    let target = column_grab + egui::vec2(120.0, 0.0);
    harness.drag_at(column_grab);
    harness.step();
    harness.hover_at(target);
    harness.step();
    harness.drop_at(target);
    harness.step();
    harness.step();

    let resized_column = harness
        .get_by_role_and_label(Role::Splitter, "Resize workspace columns")
        .rect();
    let resized_row = harness
        .get_by_role_and_label(Role::Splitter, "Resize workspace rows")
        .rect();
    assert!(
        resized_column.center().x > column.center().x + 100.0,
        "column splitter did not follow the drag: {column:?} -> {resized_column:?}"
    );
    assert!(
        (resized_row.center().y - row.center().y).abs() < 1.0,
        "column resizing unexpectedly moved the row splitter"
    );

    let saved_column_x = resized_column.center().x;
    let saved_panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    harness.get_by_label("Full screen Axial").click_accesskit();
    harness.step();
    harness.step();
    assert!(
        harness
            .query_by_role_and_label(Role::Splitter, "Resize workspace columns")
            .is_none()
    );
    assert!(
        harness
            .query_by_role_and_label(Role::Splitter, "Resize workspace rows")
            .is_none()
    );

    harness.key_press(egui::Key::Escape);
    harness.step();
    harness.step();
    let restored_column_x = harness
        .get_by_role_and_label(Role::Splitter, "Resize workspace columns")
        .rect()
        .center()
        .x;
    let restored_panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    assert!(
        (restored_column_x - saved_column_x).abs() < 1.0,
        "column splitter moved across full-screen restore: {saved_column_x} -> {restored_column_x}; panel {saved_panel:?} -> {restored_panel:?}"
    );

    harness.hover_at(egui::pos2(1.0, 1.0));
    harness
        .get_by_role_and_label(Role::Splitter, "Resize workspace columns")
        .focus();
    harness.step();
    assert!(
        harness.try_run().is_ok(),
        "a focused idle splitter must not keep the entire application repainting"
    );
}

#[test]
fn arrow_keys_in_a_focused_pane_move_the_cursor_without_resizing_the_grid() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("arrow-focus.binvox");
    write_binvox(&path, [9, 9, 9], &[0; 729]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "9 × 9 × 9");

    let splitters = |harness: &Harness<'_, VoxelInkApp>| {
        ["Resize workspace rows", "Resize workspace columns"].map(|label| {
            harness
                .get_by_role_and_label(Role::Splitter, label)
                .rect()
                .center()
        })
    };
    let before = splitters(&harness);
    harness
        .get_by_role_and_label(Role::Image, "Coronal slice editor")
        .click();
    harness.step();
    harness.step();
    wait_for_label(&mut harness, "cursor 4, 4, 4");

    for (key, cursors) in [
        (
            egui::Key::ArrowDown,
            ["cursor 4, 4, 3", "cursor 4, 4, 2", "cursor 4, 4, 1"],
        ),
        (
            egui::Key::ArrowUp,
            ["cursor 4, 4, 2", "cursor 4, 4, 3", "cursor 4, 4, 4"],
        ),
        (
            egui::Key::ArrowLeft,
            ["cursor 3, 4, 4", "cursor 2, 4, 4", "cursor 1, 4, 4"],
        ),
        (
            egui::Key::ArrowRight,
            ["cursor 2, 4, 4", "cursor 3, 4, 4", "cursor 4, 4, 4"],
        ),
    ] {
        for cursor in cursors {
            harness.key_press(key);
            harness.step();
            wait_for_label(&mut harness, cursor);
            assert!(
                harness
                    .get_by_role_and_label(Role::Image, "Coronal slice editor")
                    .accesskit_node()
                    .is_focused(),
                "{key:?} moved the keyboard focus out of the pane"
            );
        }
    }
    assert_eq!(splitters(&harness), before);
}

#[test]
fn arrow_keys_keep_a_focused_splitter_focused() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("splitter-focus.binvox");
    write_binvox(&path, [4, 3, 2], &[0; 24]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "4 × 3 × 2");

    for (label, key) in [
        ("Resize workspace rows", egui::Key::ArrowDown),
        ("Resize workspace columns", egui::Key::ArrowRight),
    ] {
        harness.get_by_role_and_label(Role::Splitter, label).focus();
        harness.step();
        harness.step();
        for _ in 0..3 {
            let before = harness.get_by_role_and_label(Role::Splitter, label).rect();
            harness.key_press(key);
            harness.step();
            harness.step();
            let splitter = harness.get_by_role_and_label(Role::Splitter, label);
            assert!(splitter.accesskit_node().is_focused());
            assert_ne!(splitter.rect(), before, "{label} ignored {key:?}");
        }
    }
}

#[test]
fn fill_enclosed_cavities_is_a_single_clear_action_with_visible_feedback() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("make-solid.binvox");
    let dimensions = [5, 5, 5];
    let mut occupancy = vec![0; 125];
    for voxel in [
        [1, 2, 2],
        [3, 2, 2],
        [2, 1, 2],
        [2, 3, 2],
        [2, 2, 1],
        [2, 2, 3],
    ] {
        occupancy[(voxel[0] + dimensions[0] * (voxel[1] + dimensions[1] * voxel[2])) as usize] = 1;
    }
    write_binvox(&path, dimensions, &occupancy);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "6 occupied");

    assert!(
        !harness
            .get_by_label("Fill enclosed cavities")
            .accesskit_node()
            .is_disabled()
    );
    harness
        .get_by_label("Fill enclosed cavities")
        .scroll_to_me();
    for _ in 0..4 {
        harness.step();
    }
    harness
        .get_by_label("Fill enclosed cavities")
        .click_accesskit();
    harness.step();

    wait_for_label(&mut harness, "7 occupied");
    wait_for_label(&mut harness, "Filled 1 enclosed voxel");
    wait_for_label(&mut harness, "modified");
    assert!(!harness.get_by_label("Undo").accesskit_node().is_disabled());
}

#[test]
fn dirty_close_prompt_is_non_destructive_until_discard_is_chosen() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("dirty.binvox");
    write_binvox(&path, [2, 2, 1], &[0; 4]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "2 × 2 × 1");

    harness.key_press(egui::Key::B);
    harness.step();
    harness.key_press(egui::Key::Enter);
    harness.step();
    wait_for_label(&mut harness, "4 occupied");
    wait_for_label(&mut harness, "modified");
    wait_for_enabled(&mut harness, "Save");

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::W);
    harness.step();
    assert!(harness.query_by_label("Save changes?").is_some());
    for label in ["Save", "Discard", "Cancel"] {
        assert!(
            !harness
                .query_all_by_label(label)
                .collect::<Vec<_>>()
                .is_empty()
        );
    }

    harness.get_by_label("Cancel").click();
    harness.step();
    wait_for_label_absence(&mut harness, "Save changes?");
    assert!(harness.query_by_label_contains("4 occupied").is_some());

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::W);
    harness.step();
    harness.get_by_label("Discard").click();
    harness.step();
    wait_for_label(&mut harness, "Open a NIfTI, BINVOX, or VOX volume to begin");
    assert!(harness.query_by_label("Axial slice editor").is_none());
}

#[test]
fn raw_pane_clicks_cannot_edit_behind_a_modal_prompt() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("modal-blocks-edit.binvox");
    write_binvox(&path, [20, 7, 1], &[0; 140]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "20 × 7 × 1");

    harness.key_press(egui::Key::B);
    harness.step();
    harness.key_press(egui::Key::Space);
    harness.step();
    wait_for_label(&mut harness, "13 occupied");
    wait_for_enabled(&mut harness, "Save");

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::W);
    harness.step();
    assert!(harness.query_by_label("Save changes?").is_some());
    let rect = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    let position = egui::pos2(rect.left() + rect.width() * 0.8, rect.center().y);
    for pressed in [true, false] {
        harness.input_mut().events.push(egui::Event::PointerButton {
            pos: position,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        });
    }
    harness.step();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }

    assert_eq!(current_occupied_count(&harness), Some(13));
}

#[test]
fn a_same_frame_focus_loss_prevents_a_new_raw_stroke() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("focus-loss.binvox");
    write_binvox(&path, [20, 7, 1], &[0; 140]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "20 × 7 × 1");
    harness.key_press(egui::Key::B);
    harness.step();

    let rect = harness
        .get_by_role_and_label(Role::Image, "Axial slice editor")
        .rect();
    let position = rect.center();
    harness.input_mut().events.push(egui::Event::PointerButton {
        pos: position,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    });
    harness
        .input_mut()
        .events
        .push(egui::Event::WindowFocused(false));
    harness.input_mut().focused = false;
    harness.step();
    harness.input_mut().events.push(egui::Event::PointerButton {
        pos: position,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    harness
        .input_mut()
        .events
        .push(egui::Event::WindowFocused(true));
    harness.input_mut().focused = true;
    harness.step();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }

    assert_eq!(current_occupied_count(&harness), Some(0));
}

#[test]
fn normalized_overwrite_requires_an_explicit_native_prompt_choice() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("normalized.nii");
    write_nifti_f32(&path, [1, 1, 1], &[2.5]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "non-binary source normalized; save required");

    harness.get_by_label("Save").click();
    harness.step();
    assert!(
        harness
            .query_by_label("Normalized non-binary source")
            .is_some()
    );
    assert!(harness.query_by_label("Save a copy…").is_some());
    assert!(harness.query_by_label("Overwrite").is_some());
    assert!(harness.query_by_label("Cancel").is_some());

    harness.get_by_label("Cancel").click();
    harness.step();
    wait_for_label_absence(&mut harness, "Normalized non-binary source");
    assert!(
        harness
            .query_by_label("non-binary source normalized; save required")
            .is_some()
    );
}

#[test]
fn multilabel_nifti_exposes_labels_visibility_protection_and_add_label_in_ui() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("cranio-ui.nii");
    let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<CaretExtension><VolumeInformation Index="0"><LabelTable><Label Key="1" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[mandible]]></Label><Label Key="3" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[skull]]></Label></LabelTable></VolumeInformation></CaretExtension>"#;
    write_nifti_multilabel_u8(
        &path,
        [5, 5, 1],
        &{
            let mut voxels = vec![0_u8; 25];
            voxels[0] = 1;
            voxels[12] = 3;
            voxels
        },
        xml,
    );

    let mut harness = app_harness_with_size(Some(path), [900.0, 620.0]);
    wait_for_label(&mut harness, "2 occupied");
    picture(&mut harness, "labels");
    assert!(
        harness
            .query_by_label("non-binary source normalized; save required")
            .is_none(),
        "integer multilabel NIfTI must not trigger binary normalization"
    );
    assert!(harness.query_by_label("Select label 1: mandible").is_some());
    assert!(harness.query_by_label("Select label 3: skull").is_some());
    assert_eq!(
        harness
            .get_by_label("Select label 1: mandible")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );
    assert_eq!(
        harness
            .get_by_label("Protect other labels")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );

    // Ensure the Labels card fits cleanly within the minimum-width repair panel.
    let panel = harness
        .get_by_role_and_label(Role::Pane, "Repair volume controls")
        .rect();
    let labels_card = harness.get_by_label("Label controls").rect();
    assert!(
        labels_card.left() >= panel.left() + 11.0 && labels_card.right() <= panel.right() - 11.0,
        "Labels card escaped panel margins: panel {panel:?}, card {labels_card:?}"
    );

    // Hide active label 1: displays hidden warning and disables Fill enclosed cavities.
    harness.get_by_label("Hide mandible").click_accesskit();
    wait_for_label(&mut harness, "Show mandible");
    wait_for_label(&mut harness, "Active label is hidden");
    assert!(
        harness
            .get_by_label("Fill enclosed cavities")
            .accesskit_node()
            .is_disabled()
    );

    // Selecting skull makes it active and restores Fill enclosed cavities.
    harness
        .get_by_label("Select label 3: skull")
        .click_accesskit();
    wait_for_label_absence(&mut harness, "Active label is hidden");
    assert_eq!(
        harness
            .get_by_label("Select label 3: skull")
            .accesskit_node()
            .toggled(),
        Some(Toggled::True)
    );

    // Show all restores mandible visibility.
    harness.get_by_label("Show all").click_accesskit();
    wait_for_label(&mut harness, "Hide mandible");

    // Toggle Protect other labels off.
    harness
        .get_by_label("Protect other labels")
        .click_accesskit();
    wait_for_label(&mut harness, "can modify any visible label");

    // Add a new label while verifying typing 'b'/'e' in the text field does not switch tools.
    harness.get_by_label("+ Add label").scroll_to_me();
    for _ in 0..3 {
        harness.step();
    }
    harness.get_by_label("+ Add label").click_accesskit();
    harness.step();
    harness.step();
    harness.get_by_role(Role::TextInput).focus();
    harness.step();
    harness.key_press(egui::Key::B);
    harness
        .input_mut()
        .events
        .push(egui::Event::Text("bone".into()));
    harness.step();
    assert_eq!(
        tool_toggled(&harness, "Inspect (I)"),
        Some(Toggled::True),
        "typing inside the label name field must not trigger tool shortcuts"
    );
    harness.get_by_label("Add").click_accesskit();
    harness.step();
    wait_for_label(&mut harness, "Select label 2: bone");
    wait_for_label(&mut harness, "modified");
}

#[test]
fn enter_adds_the_typed_label_and_escape_closes_the_form() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("label-form.nii");
    write_nifti_u8(&path, [5, 5, 5], &[0; 125]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "5 × 5 × 5");

    for (key, added) in [(egui::Key::Escape, false), (egui::Key::Enter, true)] {
        harness.get_by_label("+ Add label").scroll_to_me();
        harness.step();
        harness.step();
        harness.get_by_label("+ Add label").click_accesskit();
        harness.step();
        harness.step();
        harness.get_by_role(Role::TextInput).focus();
        harness.step();
        harness
            .input_mut()
            .events
            .push(egui::Event::Text("bone".into()));
        harness.step();
        harness.key_press(key);
        harness.step();
        wait_for_label(&mut harness, "+ Add label");
        if added {
            wait_for_label(&mut harness, "Select label 2: bone");
        }
        assert_eq!(
            harness.query_by_label("Select label 2: bone").is_some(),
            added
        );
    }
}

#[test]
fn a_disabled_fill_action_explains_itself_on_hover() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("hidden-label.nii");
    write_nifti_u8(&path, [5, 5, 5], &[1; 125]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "5 × 5 × 5");
    harness.get_by_label("Hide Label 1").click_accesskit();
    wait_for_label(&mut harness, "Active label is hidden");

    harness
        .get_by_label("Fill enclosed cavities")
        .scroll_to_me();
    for _ in 0..8 {
        harness.step();
    }
    let center = harness
        .get_by_label("Fill enclosed cavities")
        .rect()
        .center();
    harness.hover_at(center);
    wait_for_label(
        &mut harness,
        "Show the active label before filling enclosed cavities.",
    );
}

#[test]
fn changed_source_surfaces_error_then_refuses_overwrite() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("changed.binvox");
    write_binvox(&path, [1, 1, 1], &[0]);
    let mut harness = app_harness(Some(path.clone()));
    wait_for_label(&mut harness, "1 × 1 × 1");

    harness.key_press(egui::Key::B);
    harness.step();
    harness.key_press(egui::Key::Space);
    harness.step();
    wait_for_label(&mut harness, "1 occupied");
    wait_for_label(&mut harness, "modified");
    wait_for_enabled(&mut harness, "Save");
    fs::write(&path, b"externally replaced").unwrap();

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::S);
    harness.step();
    wait_for_label(&mut harness, "VoxelInk could not complete the operation");
    assert!(
        harness
            .query_by_label_contains("source file changed outside VoxelInk")
            .is_some()
    );
    assert_eq!(fs::read(&path).unwrap(), b"externally replaced");

    harness.get_by_label("OK").click_accesskit();
    harness.step();
    wait_for_label(&mut harness, "Source changed outside VoxelInk");
    assert!(harness.query_by_label("Save a copy…").is_some());
    assert!(harness.query_by_label("Cancel").is_some());
    assert!(harness.query_by_label("Overwrite").is_none());
    harness.get_by_label("Cancel").click_accesskit();
    harness.step();
    assert!(harness.query_by_label_contains("1 occupied").is_some());
}

/// Saves what the app looks like, if pictures were asked for.
fn picture(harness: &mut Harness<'_, VoxelInkApp>, name: &str) {
    if let Some(folder) = std::env::var_os("VOXEL_INK_PICTURES") {
        harness
            .render()
            .unwrap()
            .save(PathBuf::from(folder).join(format!("{name}.png")))
            .unwrap();
    }
}

fn app_harness(initial_path: Option<PathBuf>) -> Harness<'static, VoxelInkApp> {
    app_harness_with_size(initial_path, [1_600.0, 900.0])
}

fn app_harness_with_size(
    initial_path: Option<PathBuf>,
    size: [f32; 2],
) -> Harness<'static, VoxelInkApp> {
    Harness::builder()
        .with_size(size)
        .with_max_steps(64)
        .build_eframe(move |creation_context| VoxelInkApp::new(creation_context, initial_path))
}

fn wait_for_label(harness: &mut Harness<'_, VoxelInkApp>, text: &str) {
    wait_for_label_with_timeout(harness, text, Duration::from_secs(3));
}

fn wait_for_enabled(harness: &mut Harness<'_, VoxelInkApp>, label: &str) {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if harness
            .query_by_label(label)
            .is_some_and(|node| !node.accesskit_node().is_disabled())
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for control {label:?} to become enabled"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
}

fn wait_for_label_with_timeout(
    harness: &mut Harness<'_, VoxelInkApp>,
    text: &str,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        if harness.query_by_label_contains(text).is_some() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for accessible label containing {text:?}"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
}

fn wait_for_label_absence(harness: &mut Harness<'_, VoxelInkApp>, text: &str) {
    wait_for_label_absence_with_timeout(harness, text, Duration::from_secs(3));
}

fn wait_for_label_absence_with_timeout(
    harness: &mut Harness<'_, VoxelInkApp>,
    text: &str,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        if harness.query_by_label_contains(text).is_none() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for accessible label containing {text:?} to disappear"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
}

fn painted_slice_preview_lines(
    harness: &Harness<'_, VoxelInkApp>,
    kind: VoxelHighlightKind,
) -> Vec<(egui::Rect, egui::Rect, f32, f32)> {
    fn collect_lines(
        shape: &egui::epaint::Shape,
        clip_rect: egui::Rect,
        color: egui::Color32,
        lines: &mut Vec<(egui::Rect, egui::Rect, f32, f32)>,
    ) {
        match shape {
            egui::epaint::Shape::LineSegment { points, stroke } if stroke.color == color => {
                lines.push((
                    egui::Rect::from_two_pos(points[0], points[1]).expand(stroke.width * 0.5),
                    clip_rect,
                    points[0].distance(points[1]),
                    stroke.width,
                ));
            }
            egui::epaint::Shape::Vec(children) => {
                for child in children {
                    collect_lines(child, clip_rect, color, lines);
                }
            }
            _ => {}
        }
    }

    let [red, green, blue] = kind.color();
    let outline = egui::Color32::from_rgba_unmultiplied(red, green, blue, kind.outline_alpha());
    let mut lines = Vec::new();
    for clipped in &harness.output().shapes {
        collect_lines(&clipped.shape, clipped.clip_rect, outline, &mut lines);
    }
    lines
}

fn assert_slice_preview_kind_in_panes(
    harness: &Harness<'_, VoxelInkApp>,
    kind: VoxelHighlightKind,
    pane_labels: &[&str],
) {
    let lines = painted_slice_preview_lines(harness, kind);
    for label in pane_labels {
        let editor = harness.get_by_role_and_label(Role::Image, label).rect();
        assert!(
            lines.iter().any(|(bounds, clip_rect, _, _)| {
                clip_rect.intersects(editor) && bounds.intersects(editor)
            }),
            "{kind:?} did not paint a visible outline in {label}: {lines:?}"
        );
    }
}

fn wait_for_slice_preview_kind(
    harness: &mut Harness<'_, VoxelInkApp>,
    kind: VoxelHighlightKind,
    pane_labels: &[&str],
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        let lines = painted_slice_preview_lines(harness, kind);
        let visible_in_every_pane = pane_labels.iter().all(|label| {
            let editor = harness.get_by_role_and_label(Role::Image, label).rect();
            lines.iter().any(|(bounds, clip_rect, _, _)| {
                clip_rect.intersects(editor) && bounds.intersects(editor)
            })
        });
        if visible_in_every_pane {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {kind:?} preview in {pane_labels:?}: {lines:?}"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
}

fn wait_for_slice_preview_absence(
    harness: &mut Harness<'_, VoxelInkApp>,
    kinds: &[VoxelHighlightKind],
    pane_labels: &[&str],
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        let any_visible = kinds.iter().any(|&kind| {
            let lines = painted_slice_preview_lines(harness, kind);
            pane_labels.iter().any(|label| {
                let editor = harness.get_by_role_and_label(Role::Image, label).rect();
                lines.iter().any(|(bounds, clip_rect, _, _)| {
                    clip_rect.intersects(editor) && bounds.intersects(editor)
                })
            })
        });
        if !any_visible {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {kinds:?} slice previews to clear"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
}

fn tool_toggled(harness: &Harness<'_, VoxelInkApp>, label: &str) -> Option<Toggled> {
    harness.get_by_label(label).accesskit_node().toggled()
}

fn focused_label(harness: &Harness<'_, VoxelInkApp>) -> Option<String> {
    harness
        .root()
        .children_recursive()
        .find(|node| node.is_focused())
        .and_then(|node| node.accesskit_node().label())
}

fn current_occupied_count(harness: &Harness<'_, VoxelInkApp>) -> Option<u64> {
    harness.root().children_recursive().find_map(|node| {
        let accessible = node.accesskit_node();
        let text = accessible.value().or_else(|| accessible.label())?;
        let words = text.split_whitespace().collect::<Vec<_>>();
        words
            .windows(2)
            .find(|pair| pair[1] == "occupied")
            .and_then(|pair| pair[0].replace(',', "").parse().ok())
    })
}

fn wait_for_occupied_count_above(
    harness: &mut Harness<'_, VoxelInkApp>,
    minimum: u64,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        if current_occupied_count(harness).is_some_and(|count| count > minimum) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for occupied count above {minimum}"
        );
        thread::sleep(Duration::from_millis(2));
        harness.step();
    }
}

fn root_viewport_commands<'h>(
    harness: &'h Harness<'_, VoxelInkApp>,
) -> &'h [egui::ViewportCommand] {
    &harness
        .output()
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .expect("the app should always render the root viewport")
        .commands
}

fn assert_root_viewport_commands(
    harness: &Harness<'_, VoxelInkApp>,
    expected: &[egui::ViewportCommand],
) {
    let actual = root_viewport_commands(harness);
    for command in expected {
        assert!(
            actual.contains(command),
            "root viewport commands {actual:?} did not include {command:?}"
        );
    }
}

fn queue_same_frame_primary_click(harness: &mut Harness<'_, VoxelInkApp>, position: egui::Pos2) {
    harness
        .input_mut()
        .events
        .push(egui::Event::PointerMoved(position));
    for pressed in [true, false] {
        queue_primary_button(harness, position, pressed);
    }
}

fn queue_primary_button(
    harness: &mut Harness<'_, VoxelInkApp>,
    position: egui::Pos2,
    pressed: bool,
) {
    harness.input_mut().events.push(egui::Event::PointerButton {
        pos: position,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    });
}

fn drag_slider_to_minimum(harness: &mut Harness<'_, VoxelInkApp>, accessible_label: &str) -> f64 {
    harness
        .get_by_role_and_label(Role::Slider, accessible_label)
        .scroll_to_me();
    for _ in 0..4 {
        harness.step();
    }
    let slider = harness
        .get_by_role_and_label(Role::Slider, accessible_label)
        .rect();
    let minimum_position = egui::pos2(slider.left() + 1.0, slider.center().y);
    harness.hover_at(slider.center());
    harness.step();
    harness.drag_at(slider.center());
    harness.step();
    harness.hover_at(minimum_position);
    harness.step();
    harness.drop_at(minimum_position);
    harness.step();

    let node = harness
        .get_by_role_and_label(Role::Slider, accessible_label)
        .accesskit_node();
    let minimum = node.min_numeric_value().unwrap();
    let selected = node.numeric_value().unwrap();
    assert!(
        (selected - minimum).abs() <= f64::EPSILON,
        "the regression must first select the minimum {accessible_label}: {selected} != {minimum}"
    );
    selected
}

fn drag_slider_to_maximum(harness: &mut Harness<'_, VoxelInkApp>, accessible_label: &str) -> f64 {
    harness
        .get_by_role_and_label(Role::Slider, accessible_label)
        .scroll_to_me();
    for _ in 0..4 {
        harness.step();
    }
    let slider = harness
        .get_by_role_and_label(Role::Slider, accessible_label)
        .rect();
    let maximum_position = egui::pos2(slider.right() - 1.0, slider.center().y);
    harness.hover_at(slider.center());
    harness.step();
    harness.drag_at(slider.center());
    harness.step();
    harness.hover_at(maximum_position);
    harness.step();
    harness.drop_at(maximum_position);
    harness.step();

    let node = harness
        .get_by_role_and_label(Role::Slider, accessible_label)
        .accesskit_node();
    let maximum = node.max_numeric_value().unwrap();
    let selected = node.numeric_value().unwrap();
    assert!(
        (selected - maximum).abs() <= f64::EPSILON,
        "the regression must first select the maximum {accessible_label}: {selected} != {maximum}"
    );
    selected
}

fn assert_brush_minimum_survives_fly_capture(
    path: PathBuf,
    occupied_label: &str,
    slider_label: &str,
) {
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, occupied_label);
    harness.key_press(egui::Key::B);
    harness.step();
    harness.get_by_label("Fly view").click_accesskit();
    harness.step();
    harness.step();

    let selected_diameter = drag_slider_to_minimum(&mut harness, slider_label);
    let viewport_center = harness
        .get_by_label("Interactive 3D volume editor")
        .rect()
        .center();
    queue_primary_button(&mut harness, viewport_center, true);
    harness.step();
    queue_primary_button(&mut harness, viewport_center, false);
    harness.input_mut().events.push(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, f32::MAX),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: egui::Modifiers::NONE,
    });
    harness.step();
    harness.step();

    let captured_diameter = harness
        .get_by_role_and_label(Role::Slider, slider_label)
        .accesskit_node()
        .numeric_value()
        .unwrap();
    assert_eq!(
        captured_diameter, selected_diameter,
        "capturing Fly changed {slider_label}"
    );
}

fn assert_rect_near(actual: egui::Rect, expected: egui::Rect) {
    let delta = (actual.min - expected.min).length() + (actual.max - expected.max).length();
    assert!(
        delta <= 0.1,
        "rect changed unexpectedly: {expected:?} -> {actual:?}"
    );
}

fn assert_selected_view_button_text(
    harness: &Harness<'_, VoxelInkApp>,
    accessible_label: &str,
    visible_text: &str,
) {
    fn collect_text_shapes<'a>(
        shape: &'a egui::epaint::Shape,
        text_shapes: &mut Vec<&'a egui::epaint::TextShape>,
    ) {
        match shape {
            egui::epaint::Shape::Text(text) => text_shapes.push(text),
            egui::epaint::Shape::Vec(children) => {
                for child in children {
                    collect_text_shapes(child, text_shapes);
                }
            }
            _ => {}
        }
    }

    let button_rect = harness.get_by_label(accessible_label).rect();
    let mut text_shapes = Vec::new();
    for clipped in &harness.output().shapes {
        collect_text_shapes(&clipped.shape, &mut text_shapes);
    }
    let text = text_shapes
        .into_iter()
        .find(|text| {
            text.galley.text() == visible_text
                && text.visual_bounding_rect().intersects(button_rect)
        })
        .unwrap_or_else(|| panic!("{accessible_label} did not paint {visible_text:?}"));
    assert_eq!(
        text.galley.rows.len(),
        1,
        "{visible_text} wrapped inside {button_rect:?}"
    );
    assert!(
        !text.galley.elided,
        "{visible_text} was truncated inside {button_rect:?}"
    );
    assert!(
        text.galley
            .job
            .sections
            .iter()
            .all(|section| section.format.color == egui::Color32::from_rgb(236, 238, 242)),
        "selected {visible_text} text does not use the text colour: {:?}",
        text.galley.job.sections
    );
}

fn write_nifti_u8(path: &std::path::Path, dimensions: [u32; 3], occupancy: &[u8]) {
    let expected_len = dimensions
        .into_iter()
        .map(|axis| axis as usize)
        .product::<usize>();
    assert_eq!(occupancy.len(), expected_len);

    let mut bytes = vec![0_u8; 352 + occupancy.len()];
    bytes[0..4].copy_from_slice(&348_i32.to_le_bytes());
    let dimensions = dimensions.map(|axis| i16::try_from(axis).unwrap());
    for (index, value) in [3_i16, dimensions[0], dimensions[1], dimensions[2]]
        .into_iter()
        .enumerate()
    {
        let offset = 40 + index * 2;
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    for index in 4..8 {
        let offset = 40 + index * 2;
        bytes[offset..offset + 2].copy_from_slice(&1_i16.to_le_bytes());
    }
    bytes[70..72].copy_from_slice(&2_i16.to_le_bytes());
    bytes[72..74].copy_from_slice(&8_i16.to_le_bytes());
    for index in 1..=3 {
        let offset = 76 + index * 4;
        bytes[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
    }
    bytes[108..112].copy_from_slice(&352.0_f32.to_le_bytes());
    bytes[123] = 2;
    bytes[344..348].copy_from_slice(b"n+1\0");
    bytes[352..].copy_from_slice(occupancy);
    fs::write(path, bytes).expect("NIfTI fixture should be written");
}

fn write_nifti_f32(path: &std::path::Path, dimensions: [u32; 3], values: &[f32]) {
    let expected_len = dimensions
        .into_iter()
        .map(|axis| axis as usize)
        .product::<usize>();
    assert_eq!(values.len(), expected_len);

    let mut bytes = vec![0_u8; 352 + values.len() * 4];
    bytes[0..4].copy_from_slice(&348_i32.to_le_bytes());
    let dimensions = dimensions.map(|axis| i16::try_from(axis).unwrap());
    for (index, value) in [3_i16, dimensions[0], dimensions[1], dimensions[2]]
        .into_iter()
        .enumerate()
    {
        let offset = 40 + index * 2;
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    for index in 4..8 {
        let offset = 40 + index * 2;
        bytes[offset..offset + 2].copy_from_slice(&1_i16.to_le_bytes());
    }
    bytes[70..72].copy_from_slice(&16_i16.to_le_bytes());
    bytes[72..74].copy_from_slice(&32_i16.to_le_bytes());
    for index in 1..=3 {
        let offset = 76 + index * 4;
        bytes[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
    }
    bytes[108..112].copy_from_slice(&352.0_f32.to_le_bytes());
    bytes[123] = 2;
    bytes[344..348].copy_from_slice(b"n+1\0");
    for (index, &value) in values.iter().enumerate() {
        let offset = 352 + index * 4;
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).expect("float32 NIfTI fixture should be written");
}

fn write_nifti_multilabel_u8(
    path: &std::path::Path,
    dimensions: [u32; 3],
    voxels: &[u8],
    caret_xml: &[u8],
) {
    let mut payload = caret_xml.to_vec();
    let rem = (payload.len() + 8) % 16;
    if rem != 0 {
        payload.resize(payload.len() + (16 - rem), 0);
    }
    let esize = i32::try_from(payload.len() + 8).unwrap();
    let voxel_offset = 352 + payload.len() + 8;
    let mut bytes = vec![0_u8; voxel_offset + voxels.len()];
    bytes[0..4].copy_from_slice(&348_i32.to_le_bytes());
    let dimensions = dimensions.map(|axis| i16::try_from(axis).unwrap());
    for (index, value) in [3_i16, dimensions[0], dimensions[1], dimensions[2]]
        .into_iter()
        .enumerate()
    {
        let offset = 40 + index * 2;
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    for index in 4..8 {
        let offset = 40 + index * 2;
        bytes[offset..offset + 2].copy_from_slice(&1_i16.to_le_bytes());
    }
    bytes[70..72].copy_from_slice(&2_i16.to_le_bytes());
    bytes[72..74].copy_from_slice(&8_i16.to_le_bytes());
    for index in 1..=3 {
        let offset = 76 + index * 4;
        bytes[offset..offset + 4].copy_from_slice(&1.0_f32.to_le_bytes());
    }
    bytes[108..112].copy_from_slice(&(voxel_offset as f32).to_le_bytes());
    bytes[112..116].copy_from_slice(&1.0_f32.to_le_bytes());
    bytes[123] = 2;
    bytes[344..348].copy_from_slice(b"n+1\0");
    bytes[348] = 1;
    bytes[352..356].copy_from_slice(&esize.to_le_bytes());
    bytes[356..360].copy_from_slice(&0_i32.to_le_bytes());
    bytes[360..voxel_offset].copy_from_slice(&payload);
    bytes[voxel_offset..].copy_from_slice(voxels);
    fs::write(path, bytes).expect("multilabel NIfTI fixture should be written");
}

#[test]
fn start_card_gives_way_to_the_panes_and_dialogs_dismiss_with_escape() {
    let mut harness = app_harness_with_size(None, [1_280.0, 800.0]);
    harness.step();
    picture(&mut harness, "empty");
    assert!(
        !harness
            .get_by_label("Open volume…")
            .accesskit_node()
            .is_disabled()
    );
    assert!(harness.query_by_label("Full screen 3D").is_none());

    let directory = tempdir().unwrap();
    let path = directory.path().join("screens.binvox");
    // A hollow cube, so painting at the central cursor changes something.
    let mut voxels = [0; 12 * 12 * 12];
    for (index, voxel) in voxels.iter_mut().enumerate() {
        let (x, y, z) = (index % 12, index / 12 % 12, index / 144);
        let inside = |range: std::ops::Range<usize>| [x, y, z].iter().all(|at| range.contains(at));
        *voxel = u8::from(inside(2..10) && !inside(4..8));
    }
    write_binvox(&path, [12, 12, 12], &voxels);
    let mut harness = app_harness_with_size(Some(path), [1_280.0, 800.0]);
    wait_for_label(&mut harness, "12 × 12 × 12");
    wait_for_enabled(&mut harness, "Save");
    assert!(harness.query_by_label("Open volume…").is_none());
    picture(&mut harness, "loaded");

    harness.key_press(egui::Key::B);
    harness.step();
    harness.key_press(egui::Key::Enter);
    harness.step();
    wait_for_label(&mut harness, "modified");
    wait_for_enabled(&mut harness, "Save");
    harness.set_size(egui::vec2(900.0, 620.0));
    for _ in 0..3 {
        harness.step();
    }
    picture(&mut harness, "minimum");

    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::W);
    harness.step();
    harness.step();
    picture(&mut harness, "dialog");
    harness.get_by_label("Close dialog");
    harness.key_press(egui::Key::Escape);
    harness.step();
    wait_for_label_absence(&mut harness, "Save changes?");
    harness.get_by_label("Full screen 3D");
}

#[test]
fn a_dropped_volume_opens_after_asking_about_unsaved_changes() {
    let directory = tempdir().unwrap();
    let first = directory.path().join("first.binvox");
    let second = directory.path().join("second.binvox");
    write_binvox(&first, [2, 2, 1], &[0; 4]);
    write_binvox(&second, [3, 2, 1], &[0; 6]);
    let mut harness = app_harness(None);
    harness.step();
    harness
        .input_mut()
        .hovered_files
        .push(egui::HoveredFile::default());
    harness.step();
    picture(&mut harness, "drop");
    harness.input_mut().hovered_files.clear();

    drop_file(&mut harness, &first);
    wait_for_label(&mut harness, "2 × 2 × 1");
    wait_for_enabled(&mut harness, "Save");
    harness.key_press(egui::Key::B);
    harness.step();
    harness.key_press(egui::Key::Enter);
    harness.step();
    wait_for_label(&mut harness, "modified");
    wait_for_enabled(&mut harness, "Save");

    drop_file(&mut harness, &second);
    wait_for_label(&mut harness, "Save changes?");
    assert!(harness.query_by_label_contains("2 × 2 × 1").is_some());
    harness.get_by_label("Discard").click();
    harness.step();
    wait_for_label(&mut harness, "3 × 2 × 1");
}

fn drop_file(harness: &mut Harness<'_, VoxelInkApp>, path: &std::path::Path) {
    harness
        .input_mut()
        .dropped_files
        .push(Arc::new(DroppedPath(path.to_owned())));
    harness.step();
}

#[derive(Debug)]
struct DroppedPath(PathBuf);

impl egui::DroppedFile for DroppedPath {
    fn path(&self) -> &std::path::Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        fs::read(&self.0).map_err(|error| error.to_string())
    }
}

/// Presses the window's close button while the desktop does not draw the window, so only
/// `App::logic` runs. Returns whether the window closes.
fn closes_while_not_drawn(harness: &mut Harness<'_, VoxelInkApp>) -> bool {
    let mut input = egui::RawInput::default();
    input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .events
        .push(egui::ViewportEvent::Close);
    let ctx = harness.ctx.clone();
    let output = ctx.run_logic(&input, |ctx| {
        harness
            .state_mut()
            .logic(ctx, &mut eframe::Frame::_new_kittest());
    });
    !output
        .viewport_commands
        .get(&egui::ViewportId::ROOT)
        .is_some_and(|commands| commands.contains(&egui::ViewportCommand::CancelClose))
}

#[test]
fn closing_a_window_that_is_not_drawn_asks_about_unsaved_changes() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("volume.binvox");
    write_binvox(&path, [2, 2, 1], &[0; 4]);
    let mut harness = app_harness(Some(path));
    wait_for_label(&mut harness, "2 × 2 × 1");
    wait_for_enabled(&mut harness, "Save");
    harness.key_press(egui::Key::B);
    harness.step();
    harness.key_press(egui::Key::Enter);
    harness.step();
    wait_for_label(&mut harness, "modified");
    wait_for_enabled(&mut harness, "Save");

    assert!(!closes_while_not_drawn(&mut harness));
    harness.step();
    wait_for_label(&mut harness, "Save changes?");
}

#[test]
fn a_window_without_changes_closes_while_it_is_not_drawn() {
    let mut harness = app_harness(None);
    assert!(closes_while_not_drawn(&mut harness));
}
