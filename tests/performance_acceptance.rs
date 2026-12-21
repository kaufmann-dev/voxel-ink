use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

use tempfile::tempdir;
use voxel_ink::{
    EngineCommand, EngineEvent, EngineHandle, SliceAxis, Tool, VolumeDocument,
    brush::{BrushDepth, BrushShape, BrushSize, BrushSpec},
    cancel::CancellationToken,
    engine::{PointerSample, StrokeDisposition, StrokeSpace},
    io::{SaveMode, load_path},
    mesh::MeshUpdatePriority,
};

const GENERATED_DIMENSIONS: [u32; 3] = [512, 512, 256];
const MAX_FEEDBACK: Duration = Duration::from_millis(100);
const P95_FEEDBACK: Duration = Duration::from_millis(33);
const P95_LIVE_MESH_FEEDBACK: Duration = Duration::from_millis(50);

fn enabled() -> bool {
    std::env::var_os("VOXEL_INK_RUN_ACCEPTANCE").is_some()
}

fn write_generated_mask(path: &Path) {
    let mut bytes = b"#binvox 1\ndim 512 512 256\ntranslate 0 0 0\nscale 1\ndata\n".to_vec();
    let mut remaining = GENERATED_DIMENSIONS
        .into_iter()
        .map(u64::from)
        .product::<u64>();
    while remaining != 0 {
        let empty = remaining.min(255) as u8;
        bytes.extend_from_slice(&[0, empty]);
        remaining -= u64::from(empty);
        if remaining != 0 {
            bytes.extend_from_slice(&[1, 1]);
            remaining -= 1;
        }
    }
    fs::write(path, bytes).unwrap();
}

fn wait_for_event(
    engine: &EngineHandle,
    timeout: Duration,
    mut predicate: impl FnMut(&EngineEvent) -> bool,
) -> EngineEvent {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(event) = engine.try_event() {
            if let EngineEvent::Error { message, .. } = &event {
                panic!("engine error during acceptance run: {message}");
            }
            if predicate(&event) {
                return event;
            }
        } else if Instant::now() >= deadline {
            panic!("timed out waiting for an engine event");
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[test]
fn generated_mask_meets_slice_feedback_and_event_loop_limits() {
    if !enabled() {
        eprintln!("set VOXEL_INK_RUN_ACCEPTANCE=1 to run the generated-mask acceptance test");
        return;
    }

    let directory = tempdir().unwrap();
    let source = directory.path().join("generated-512x512x256.binvox");
    write_generated_mask(&source);
    let engine = EngineHandle::spawn(egui::Context::default());
    let submission = Instant::now();
    let load_job = engine.start_load(source).unwrap();
    assert!(submission.elapsed() < MAX_FEEDBACK);
    let loaded = wait_for_event(&engine, Duration::from_secs(30), |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { summary, .. } = loaded else {
        unreachable!()
    };
    assert_eq!(summary.dimensions, GENERATED_DIMENSIONS);
    while engine.try_event().is_some() {}

    let mut slice_latencies = Vec::new();
    let mut mesh_latencies = Vec::new();
    let mut preview_generation = 0;
    for x in 64..128 {
        let voxel = [x, 256, 128];
        let started = Instant::now();
        if x == 64 {
            engine
                .send(EngineCommand::BeginStroke {
                    edit_id: 1,
                    tool: Tool::Paint,
                    spec: BrushSpec {
                        shape: BrushShape::Round,
                        depth: BrushDepth::Slice,
                        size: BrushSize::voxels(31).unwrap(),
                    },
                    space: StrokeSpace::Slice(SliceAxis::Axial),
                    initial_sample: PointerSample::Slice {
                        axis: SliceAxis::Axial,
                        voxel,
                    },
                    cancel: CancellationToken::default(),
                })
                .unwrap();
        } else {
            engine
                .send_latest_sample(
                    1,
                    PointerSample::Slice {
                        axis: SliceAxis::Axial,
                        voxel,
                    },
                )
                .unwrap();
        }
        let event = wait_for_event(&engine, Duration::from_secs(2), |event| {
            matches!(
                event,
                EngineEvent::SlicePatch {
                    preview_generation: generation,
                    ..
                } if *generation > preview_generation
            )
        });
        let EngineEvent::SlicePatch {
            preview_generation: generation,
            ..
        } = event
        else {
            unreachable!()
        };
        preview_generation = generation;
        slice_latencies.push(started.elapsed());
        let _ = wait_for_event(&engine, Duration::from_secs(2), |event| {
            assert!(
                !matches!(event, EngineEvent::MeshReset { .. }),
                "a live stroke must not reset the 3D mesh"
            );
            matches!(
                event,
                EngineEvent::MeshChunk {
                    priority: MeshUpdatePriority::Live,
                    tag,
                    ..
                } if tag.revision == 1 && tag.edit_generation == preview_generation
            )
        });
        mesh_latencies.push(started.elapsed());
    }
    engine
        .send(EngineCommand::EndStroke {
            edit_id: 1,
            disposition: StrokeDisposition::Complete {
                final_sample: Some(PointerSample::Slice {
                    axis: SliceAxis::Axial,
                    voxel: [127, 256, 128],
                }),
            },
        })
        .unwrap();
    let _ = wait_for_event(&engine, Duration::from_secs(5), |event| {
        matches!(
            event,
            EngineEvent::Summary { summary, .. } if summary.revision > 1
        )
    });

    slice_latencies.sort_unstable();
    let p95_index = (slice_latencies.len() * 95).div_ceil(100) - 1;
    let p95 = slice_latencies[p95_index];
    let maximum = *slice_latencies.last().unwrap();
    eprintln!("generated mask slice feedback p95={p95:?}, max={maximum:?}");
    assert!(p95 <= P95_FEEDBACK, "p95 feedback was {p95:?}");
    assert!(maximum <= MAX_FEEDBACK, "maximum feedback was {maximum:?}");

    mesh_latencies.sort_unstable();
    let mesh_p95 = mesh_latencies[p95_index];
    let mesh_maximum = *mesh_latencies.last().unwrap();
    eprintln!("generated mask live mesh feedback p95={mesh_p95:?}, max={mesh_maximum:?}");
    assert!(
        mesh_p95 < P95_LIVE_MESH_FEEDBACK,
        "live mesh p95 feedback was {mesh_p95:?}"
    );
    assert!(
        mesh_maximum < MAX_FEEDBACK,
        "live mesh maximum feedback was {mesh_maximum:?}"
    );

    let copy = directory.path().join("generated-copy.binvox");
    let submission = Instant::now();
    let save_job = engine.start_save(copy.clone(), SaveMode::Copy).unwrap();
    assert!(submission.elapsed() < MAX_FEEDBACK);
    let _ = wait_for_event(
        &engine,
        Duration::from_secs(30),
        |event| matches!(event, EngineEvent::Saved { job_id, .. } if *job_id == save_job),
    );
    assert!(copy.is_file());
    let _ = load_job;
}

#[test]
fn local_craniofacial_nifti_loads_when_available() {
    if !enabled() {
        return;
    }
    let Some(path) = std::env::var_os("VOXEL_INK_CRANIOFACIAL_NIFTI") else {
        eprintln!("VOXEL_INK_CRANIOFACIAL_NIFTI is unset; skipping local dataset");
        return;
    };
    let path = Path::new(&path);
    let started = Instant::now();
    let loaded = load_path(path, &CancellationToken::default()).unwrap();
    eprintln!(
        "local craniofacial NIfTI {:?}: {:?}, {} occupied",
        started.elapsed(),
        loaded.decoded.geometry.dimensions,
        loaded
            .decoded
            .occupancy
            .iter()
            .map(|&value| u64::from(value))
            .sum::<u64>()
    );

    let decoded = loaded.decoded;
    let mut document = VolumeDocument::new(
        decoded.geometry,
        decoded.occupancy,
        loaded.identity,
        decoded.source_variant,
        decoded.save_state,
        decoded.normalized_non_binary,
    )
    .unwrap();
    let started = Instant::now();
    let added = document
        .fill_enclosed_cavities(&CancellationToken::default())
        .unwrap();
    eprintln!(
        "local craniofacial enclosed-cavity fill {:?}: {added} voxels added",
        started.elapsed()
    );
    assert_eq!(added, 977);
    assert_eq!(document.occupied_count(), 5_816_486);
    assert!(document.summary().can_undo);
}

#[test]
fn local_multilabel_nifti_round_trips_when_available() {
    if !enabled() {
        return;
    }
    let Some(path) = std::env::var_os("VOXEL_INK_MULTILABEL_NIFTI") else {
        eprintln!("VOXEL_INK_MULTILABEL_NIFTI is unset; skipping local multilabel dataset");
        return;
    };
    let path = Path::new(&path);
    let cancel = CancellationToken::default();
    let started = Instant::now();
    let loaded = load_path(path, &cancel).unwrap();
    let decoded = loaded.decoded;
    assert!(
        !decoded.normalized_non_binary,
        "multilabel integer NIfTI must not be binary-normalized"
    );
    let original_voxels = decoded.occupancy.clone();
    let original_geometry = decoded.geometry.clone();
    let original_labels = decoded.labels.clone();
    let mut document = VolumeDocument::new_with_labels(
        decoded.geometry,
        decoded.occupancy,
        loaded.identity,
        decoded.source_variant,
        decoded.save_state,
        decoded.normalized_non_binary,
        &decoded.labels,
    )
    .unwrap();
    let summary = document.summary();
    eprintln!(
        "local multilabel NIfTI {:?}: {:?}, {} occupied across {} labels",
        started.elapsed(),
        summary.dimensions,
        summary.occupied_count,
        summary.labels.len()
    );
    for entry in &summary.labels {
        eprintln!(
            "  label {}: {} ({} voxels, rgb={:?})",
            entry.id, entry.name, entry.voxel_count, entry.color
        );
    }
    assert!(summary.is_multilabel);
    assert!(!summary.is_dirty());

    // Toggle visibility of the first label and verify fast SharedOccupancy rebuild & chunk invalidation.
    let first_id = summary.labels[0].id;
    let mut hidden = voxel_ink::LabelMask::ALL_NONZERO;
    hidden.remove(first_id);
    let vis_started = Instant::now();
    let changed = document.set_visible_labels(hidden);
    let invalidated = voxel_ink::mesh::invalidated_chunks_for_label_mask(
        document.geometry().dimensions,
        document.view().occupancy,
        changed,
    );
    eprintln!(
        "toggled visibility of label {first_id} in {:?}: {} chunks invalidated",
        vis_started.elapsed(),
        invalidated.len()
    );
    assert!(!invalidated.is_empty());
    document.set_visible_labels(voxel_ink::LabelMask::ALL_NONZERO);

    // Measure leak-distance computation on the real volume.
    let leak_started = Instant::now();
    let leak_field = document.leak_distance_field(&cancel).unwrap();
    eprintln!(
        "computed leak distance field in {:?} (degraded={}, scale={:.4})",
        leak_started.elapsed(),
        leak_field.degraded(),
        leak_field.distance_scale()
    );

    // Measure end-to-end EngineHandle open, initial mesh, Solo, and Show-all switching latency.
    let engine = EngineHandle::spawn(egui::Context::default());
    let open_started = Instant::now();
    engine.start_load(path.to_path_buf()).unwrap();
    let replaced = wait_for_event(&engine, Duration::from_secs(30), |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, summary, .. } = replaced else {
        unreachable!()
    };
    eprintln!(
        "engine load DocumentReplaced in {:?}",
        open_started.elapsed()
    );

    // Drain initial non-empty mesh chunks until idle for 150ms.
    let mesh_started = Instant::now();
    let mut initial_chunks = 0_usize;
    let mut initial_quads = 0_usize;
    let mut last_mesh_at = Instant::now();
    loop {
        if let Some(event) = engine.try_event() {
            if let EngineEvent::MeshChunk { tag, quads, .. } = event
                && tag.document_epoch == epoch
            {
                initial_chunks += 1;
                initial_quads += quads.len();
                last_mesh_at = Instant::now();
            }
        } else if last_mesh_at.elapsed() >= Duration::from_millis(200) && initial_chunks > 0 {
            break;
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    eprintln!(
        "initial 3D mesh complete in {:?}: {} chunks, {} quads ({:.1} MiB)",
        mesh_started
            .elapsed()
            .saturating_sub(Duration::from_millis(200)),
        initial_chunks,
        initial_quads,
        (initial_quads * std::mem::size_of::<voxel_ink::mesh::CompactQuad>()) as f64
            / (1024.0 * 1024.0)
    );

    // Measure Solo and Show-all switches across labels.
    let mut switch_cases: Vec<(String, voxel_ink::LabelMask)> = summary
        .labels
        .iter()
        .map(|entry| {
            (
                format!("Solo {} (id {})", entry.name, entry.id),
                voxel_ink::LabelMask::single(entry.id),
            )
        })
        .collect();
    switch_cases.push(("Show all".into(), voxel_ink::LabelMask::ALL_NONZERO));
    switch_cases.push((
        format!("Solo {} again", summary.labels[0].name),
        voxel_ink::LabelMask::single(summary.labels[0].id),
    ));
    switch_cases.push(("Show all again".into(), voxel_ink::LabelMask::ALL_NONZERO));

    for (name, mask) in switch_cases {
        while engine.try_event().is_some() {}
        let switch_started = Instant::now();
        engine.send(EngineCommand::SetVisibleLabels(mask)).unwrap();
        let invalidated = wait_for_event(&engine, Duration::from_secs(5), |event| {
            matches!(
                event,
                EngineEvent::MeshInvalidated {
                    epoch: event_epoch,
                    ..
                } if *event_epoch == epoch
            )
        });
        let EngineEvent::MeshInvalidated { chunks, .. } = invalidated else {
            unreachable!()
        };
        let summary_and_invalidate_elapsed = switch_started.elapsed();
        let mut remaining: std::collections::HashSet<_> = chunks.iter().copied().collect();
        while !remaining.is_empty() {
            if let Some(event) = engine.try_event() {
                if let EngineEvent::MeshChunk { tag, .. } = event
                    && tag.document_epoch == epoch
                {
                    remaining.remove(&tag.chunk);
                }
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        eprintln!(
            "  switch [{name}]: invalidate={summary_and_invalidate_elapsed:?}, remeshed={} chunks, total={:?}",
            chunks.len(),
            switch_started.elapsed()
        );
    }

    // Save a copy and reload to confirm lossless round-trip of voxels, affine, and CaretExtension labels.
    let directory = tempdir().unwrap();
    let copy_path = directory.path().join("multilabel-roundtrip.nii.gz");
    let save_started = Instant::now();
    voxel_ink::io::save_document(&document, &copy_path, SaveMode::Copy, &cancel).unwrap();
    eprintln!("saved multilabel copy in {:?}", save_started.elapsed());

    let reloaded = load_path(&copy_path, &cancel).unwrap();
    assert!(!reloaded.decoded.normalized_non_binary);
    assert_eq!(reloaded.decoded.geometry, original_geometry);
    assert_eq!(reloaded.decoded.labels, original_labels);
    assert_eq!(reloaded.decoded.occupancy, original_voxels);
}
