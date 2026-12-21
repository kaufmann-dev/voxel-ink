mod common;

use std::{
    num::NonZeroUsize,
    thread,
    time::{Duration, Instant},
};

use crossbeam_channel::TrySendError;
use tempfile::tempdir;
use voxel_ink::{
    EngineCommand, EngineEvent, EngineHandle,
    brush::{BrushDepth, BrushShape, BrushSize, BrushSpec},
    cancel::CancellationToken,
    engine::{
        BrushPreviewRequest, EditOutcome, LeakLightStatus, PointerSample, StrokeDisposition,
        StrokeSpace,
    },
    mesh::{
        ChunkCoord, CompactQuad, MeshJobTag, MeshUpdatePriority, bounded_mesh_queue,
        mesh_queue_capacity, mesh_result_is_stale,
    },
    volume::{SliceAxis, Tool},
};

use common::write_binvox;

#[test]
fn mesh_tags_reject_each_stale_identity_dimension() {
    let tag = MeshJobTag {
        document_epoch: 7,
        revision: 11,
        chunk_generation: 3,
        edit_generation: 0,
        chunk: ChunkCoord::new(1, 2, 3),
    };
    assert!(!mesh_result_is_stale(tag, 7, 11, 3));
    assert!(mesh_result_is_stale(tag, 8, 11, 3));
    assert!(mesh_result_is_stale(tag, 7, 12, 3));
    assert!(mesh_result_is_stale(tag, 7, 11, 4));
}

#[test]
fn mesh_work_queue_is_bounded_to_twice_the_worker_count() {
    let workers = NonZeroUsize::new(3).unwrap();
    assert_eq!(mesh_queue_capacity(workers), 6);
    let (sender, receiver) = bounded_mesh_queue(workers);
    for value in 0..6 {
        sender.try_send(value).unwrap();
    }
    assert!(matches!(sender.try_send(99), Err(TrySendError::Full(99))));
    assert_eq!(
        receiver.iter().take(6).collect::<Vec<_>>(),
        (0..6).collect::<Vec<_>>()
    );
}

#[test]
fn engine_interpolates_samples_as_one_revision_and_supports_history() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("line.binvox");
    write_binvox(&path, [4, 1, 1], &[0; 4]);

    let engine = EngineHandle::spawn(egui::Context::default());
    let job_id = engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let (epoch, summary) = match replaced {
        EngineEvent::DocumentReplaced { epoch, summary, .. } => (epoch, summary),
        _ => unreachable!(),
    };
    assert_eq!(summary.occupied_count, 0);
    assert_eq!(summary.revision, 1);
    wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Busy {
                job_id: event_job,
                active: false,
                ..
            } if *event_job == job_id
        )
    });

    engine
        .send(EngineCommand::BeginStroke {
            edit_id: 1,
            tool: Tool::Paint,
            spec: one_voxel_brush(),
            space: StrokeSpace::Slice(SliceAxis::Axial),
            initial_sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [0, 0, 0],
            },
            cancel: CancellationToken::default(),
        })
        .unwrap();
    engine
        .send_latest_sample(
            1,
            PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [3, 0, 0],
            },
        )
        .unwrap();
    engine
        .send(EngineCommand::EndStroke {
            edit_id: 1,
            disposition: StrokeDisposition::Complete {
                final_sample: Some(PointerSample::Slice {
                    axis: SliceAxis::Axial,
                    voxel: [3, 0, 0],
                }),
            },
        })
        .unwrap();

    let committed = wait_for_summary(&engine, epoch, 2);
    assert_eq!(committed.occupied_count, 4);
    assert!(committed.can_undo);
    assert!(!committed.can_redo);
    assert!(committed.is_dirty());
    let finished = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::EditFinished {
                epoch: event_epoch,
                edit_id: 1,
                outcome: EditOutcome::Completed,
            } if *event_epoch == epoch
        )
    });
    assert!(matches!(finished, EngineEvent::EditFinished { .. }));

    engine.send(EngineCommand::Undo).unwrap();
    let undone = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Summary {
                epoch: event_epoch,
                summary,
            } if *event_epoch == epoch && summary.revision == 1 && summary.can_redo
        )
    });
    let EngineEvent::Summary {
        summary: undone, ..
    } = undone
    else {
        unreachable!()
    };
    assert_eq!(undone.occupied_count, 0);

    engine.send(EngineCommand::Redo).unwrap();
    let redone = wait_for_summary(&engine, epoch, 2);
    assert_eq!(redone.occupied_count, 4);
    assert!(redone.can_undo);

    engine.send(EngineCommand::Close).unwrap();
    let closed = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentClosed { .. })
    });
    assert!(matches!(
        closed,
        EngineEvent::DocumentClosed { epoch: closed_epoch } if closed_epoch > epoch
    ));
}

#[test]
fn latest_sample_submission_remains_non_blocking_when_intermediate_samples_are_replaceable() {
    let engine = EngineHandle::spawn(egui::Context::default());
    for coordinate in 0..10_000 {
        engine
            .send_latest_sample(
                99,
                PointerSample::Slice {
                    axis: SliceAxis::Axial,
                    voxel: [coordinate, 0, 0],
                },
            )
            .unwrap();
    }
}

#[test]
fn invalid_initial_sample_rolls_back_and_acknowledges_the_owned_edit() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("invalid-brush.binvox");
    write_binvox(&path, [1, 1, 1], &[0]);
    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, .. } = replaced else {
        unreachable!()
    };

    engine
        .send(EngineCommand::BeginStroke {
            edit_id: 55,
            tool: Tool::Paint,
            spec: BrushSpec {
                shape: BrushShape::Round,
                depth: BrushDepth::Slice,
                size: BrushSize::Voxels(2),
            },
            space: StrokeSpace::Slice(SliceAxis::Axial),
            initial_sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [0, 0, 0],
            },
            cancel: CancellationToken::default(),
        })
        .unwrap();

    let mut rolled_back = None;
    let finished = wait_for_event(&engine, |event| {
        if let EngineEvent::Summary {
            epoch: event_epoch,
            summary,
        } = event
            && *event_epoch == epoch
        {
            rolled_back = Some(summary.clone());
        }
        matches!(
            event,
            EngineEvent::EditFinished {
                epoch: event_epoch,
                edit_id: 55,
                outcome: EditOutcome::Cancelled,
            } if *event_epoch == epoch
        )
    });
    assert!(matches!(finished, EngineEvent::EditFinished { .. }));
    let summary = rolled_back.expect("rollback publishes the restored summary before its ack");
    assert_eq!(summary.occupied_count, 0);
    assert_eq!(summary.revision, 1);
    let error = wait_for_event(&engine, |event| matches!(event, EngineEvent::Error { .. }));
    assert!(matches!(
        error,
        EngineEvent::Error { message, .. } if message.contains("diameter")
    ));
}

#[test]
fn brush_preview_is_exact_filtered_and_tagged_without_mutating_the_document() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("preview.binvox");
    write_binvox(&path, [3, 1, 1], &[1, 0, 0]);

    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, summary, .. } = replaced else {
        unreachable!()
    };
    assert_eq!(summary.revision, 1);

    let spec = BrushSpec {
        shape: BrushShape::Round,
        depth: BrushDepth::Slice,
        size: BrushSize::voxels(3).unwrap(),
    };
    engine
        .send_latest_preview(BrushPreviewRequest::Brush {
            generation: 42,
            tool: Tool::Paint,
            spec,
            space: StrokeSpace::Slice(SliceAxis::Axial),
            sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [1, 0, 0],
            },
        })
        .unwrap();
    let preview = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::BrushPreview {
                epoch: event_epoch,
                revision: 1,
                generation: 42,
                ..
            } if *event_epoch == epoch
        )
    });
    let EngineEvent::BrushPreview {
        tool,
        target,
        voxels,
        ..
    } = preview
    else {
        unreachable!()
    };
    assert_eq!(tool, Tool::Paint);
    assert_eq!(target, Some([1, 0, 0]));
    assert_eq!(voxels, vec![[1, 0, 0], [2, 0, 0]]);

    engine
        .send_latest_preview(BrushPreviewRequest::Brush {
            generation: 43,
            tool: Tool::Erase,
            spec,
            space: StrokeSpace::Slice(SliceAxis::Axial),
            sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [1, 0, 0],
            },
        })
        .unwrap();
    let erase_preview = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::BrushPreview { generation: 43, .. })
    });
    let EngineEvent::BrushPreview {
        revision, voxels, ..
    } = erase_preview
    else {
        unreachable!()
    };
    assert_eq!(revision, 1);
    assert_eq!(voxels, vec![[0, 0, 0]]);

    engine
        .send_latest_preview(BrushPreviewRequest::Brush {
            generation: 44,
            tool: Tool::Bridge,
            spec: BrushSpec {
                shape: BrushShape::Square,
                depth: BrushDepth::Volume,
                size: BrushSize::voxels(5).unwrap(),
            },
            space: StrokeSpace::Slice(SliceAxis::Axial),
            sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [0, 0, 0],
            },
        })
        .unwrap();
    let bridge_anchor = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::BrushPreview { generation: 44, .. })
    });
    let EngineEvent::BrushPreview { target, voxels, .. } = bridge_anchor else {
        unreachable!()
    };
    assert_eq!(target, Some([0, 0, 0]));
    assert_eq!(voxels, vec![[0, 0, 0]]);
}

#[test]
fn paint_and_erase_publish_live_chunk_replacements_before_completion() {
    for (tool, initial, expected_occupied, expect_empty_mesh) in [
        (Tool::Paint, vec![0], 1, false),
        (Tool::Erase, vec![1], 0, true),
    ] {
        let (engine, epoch, baseline_tag, _) = load_single_chunk(initial);
        engine
            .send(EngineCommand::BeginStroke {
                edit_id: 10,
                tool,
                spec: one_voxel_brush(),
                space: StrokeSpace::Slice(SliceAxis::Axial),
                initial_sample: PointerSample::Slice {
                    axis: SliceAxis::Axial,
                    voxel: [0, 0, 0],
                },
                cancel: CancellationToken::default(),
            })
            .unwrap();

        let active = wait_for_event(&engine, |event| {
            matches!(
                event,
                EngineEvent::Summary {
                    epoch: event_epoch,
                    summary,
                } if *event_epoch == epoch
                    && summary.revision == 1
                    && summary.occupied_count == expected_occupied
            )
        });
        assert!(matches!(active, EngineEvent::Summary { .. }));

        let replacement = wait_for_event(&engine, |event| {
            assert!(
                !matches!(event, EngineEvent::MeshReset { epoch: event_epoch, .. } if *event_epoch == epoch),
                "a live edit must not reset the resident mesh"
            );
            matches!(
                event,
                EngineEvent::MeshChunk {
                    tag,
                    priority: MeshUpdatePriority::Live,
                    ..
                } if tag.document_epoch == epoch
                    && tag.revision == 1
                    && tag.chunk == baseline_tag.chunk
                    && tag.chunk_generation > baseline_tag.chunk_generation
            )
        });
        let EngineEvent::MeshChunk { tag, quads, .. } = replacement else {
            unreachable!()
        };
        assert_eq!(tag.revision, 1, "the active stroke is not committed yet");
        assert_eq!(quads.is_empty(), expect_empty_mesh);
    }
}

#[test]
fn cancelling_a_live_stroke_restores_occupancy_and_resident_chunk_geometry() {
    let (engine, epoch, baseline_tag, baseline_quads) = load_single_chunk(vec![1, 0]);
    engine
        .send(EngineCommand::BeginStroke {
            edit_id: 20,
            tool: Tool::Paint,
            spec: one_voxel_brush(),
            space: StrokeSpace::Slice(SliceAxis::Axial),
            initial_sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [1, 0, 0],
            },
            cancel: CancellationToken::default(),
        })
        .unwrap();
    let live = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::MeshChunk {
                tag,
                priority: MeshUpdatePriority::Live,
                ..
            } if tag.document_epoch == epoch
                && tag.revision == 1
                && tag.chunk_generation > baseline_tag.chunk_generation
        )
    });
    let EngineEvent::MeshChunk {
        tag: live_tag,
        quads: live_quads,
        ..
    } = live
    else {
        unreachable!()
    };
    assert_ne!(live_quads, baseline_quads);

    engine
        .send(EngineCommand::EndStroke {
            edit_id: 20,
            disposition: StrokeDisposition::Cancel,
        })
        .unwrap();
    let restored_summary = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Summary {
                epoch: event_epoch,
                summary,
            } if *event_epoch == epoch
                && summary.revision == 1
                && summary.occupied_count == 1
        )
    });
    assert!(matches!(restored_summary, EngineEvent::Summary { .. }));
    let restored = wait_for_event(&engine, |event| {
        assert!(
            !matches!(event, EngineEvent::MeshReset { epoch: event_epoch, .. } if *event_epoch == epoch),
            "cancelling a live stroke must not reset the resident mesh"
        );
        matches!(
            event,
            EngineEvent::MeshChunk {
                tag,
                priority: MeshUpdatePriority::Live,
                ..
            } if tag.document_epoch == epoch
                && tag.revision == 1
                && tag.chunk == live_tag.chunk
                && tag.chunk_generation > live_tag.chunk_generation
        )
    });
    let EngineEvent::MeshChunk { quads, .. } = restored else {
        unreachable!()
    };
    assert_eq!(quads, baseline_quads);
    let cancelled = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::EditFinished {
                epoch: event_epoch,
                edit_id: 20,
                outcome: EditOutcome::Cancelled,
            } if *event_epoch == epoch
        )
    });
    assert!(matches!(cancelled, EngineEvent::EditFinished { .. }));
}

#[test]
fn bridge_preview_and_release_share_one_undoable_voxel_footprint() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("bridge.binvox");
    write_binvox(&path, [7, 3, 1], &{
        let mut occupancy = vec![0; 21];
        occupancy[(1 + 7) as usize] = 1;
        occupancy[(5 + 7) as usize] = 1;
        occupancy
    });

    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, .. } = replaced else {
        unreachable!()
    };
    let sample = PointerSample::Slice {
        axis: SliceAxis::Axial,
        voxel: [5, 1, 0],
    };
    let spec = one_voxel_brush();
    engine
        .send_latest_preview(BrushPreviewRequest::Bridge {
            generation: 8,
            spec,
            space: StrokeSpace::Slice(SliceAxis::Axial),
            anchor: [1, 1, 0],
            plane_normal: [0.0, 0.0, 1.0],
            sample,
        })
        .unwrap();
    let preview = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::BrushPreview {
                generation: 8,
                tool: Tool::Bridge,
                ..
            }
        )
    });
    let EngineEvent::BrushPreview { target, voxels, .. } = preview else {
        unreachable!()
    };
    assert_eq!(target, Some([5, 1, 0]));
    assert_eq!(voxels, vec![[2, 1, 0], [3, 1, 0], [4, 1, 0]]);

    engine
        .send(EngineCommand::CommitBridge {
            edit_id: 30,
            anchor: [1, 1, 0],
            plane_normal: [0.0, 0.0, 1.0],
            sample,
            spec,
            space: StrokeSpace::Slice(SliceAxis::Axial),
            cancel: CancellationToken::default(),
        })
        .unwrap();
    let committed = wait_for_summary(&engine, epoch, 2);
    assert_eq!(committed.occupied_count, 5);
    assert!(committed.can_undo);
    let bridge_finished = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::EditFinished {
                epoch: event_epoch,
                edit_id: 30,
                outcome: EditOutcome::Completed,
            } if *event_epoch == epoch
        )
    });
    assert!(matches!(bridge_finished, EngineEvent::EditFinished { .. }));

    engine.send(EngineCommand::Undo).unwrap();
    let undone = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Summary { epoch: event_epoch, summary }
                if *event_epoch == epoch && summary.revision == 1 && summary.can_redo
        )
    });
    let EngineEvent::Summary { summary, .. } = undone else {
        unreachable!()
    };
    assert_eq!(summary.occupied_count, 2);
}

#[test]
fn edits_larger_than_worker_capacity_remain_incremental() {
    let worker_count = NonZeroUsize::new(rayon::current_num_threads()).unwrap();
    let worker_limit = mesh_queue_capacity(worker_count);
    let dirty_chunk_count = u32::try_from(worker_limit + 1).unwrap();
    let total_chunk_count = dirty_chunk_count + 3;
    let dimensions = [total_chunk_count * 32, 1, 1];
    let directory = tempdir().unwrap();
    let path = directory.path().join("wide-edit.binvox");
    write_binvox(&path, dimensions, &vec![0; dimensions[0] as usize]);

    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, .. } = replaced else {
        unreachable!()
    };

    engine
        .send(EngineCommand::BeginStroke {
            edit_id: 40,
            tool: Tool::Paint,
            spec: one_voxel_brush(),
            space: StrokeSpace::Slice(SliceAxis::Axial),
            initial_sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [1, 0, 0],
            },
            cancel: CancellationToken::default(),
        })
        .unwrap();
    engine
        .send_latest_sample(
            40,
            PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [dirty_chunk_count * 32 - 2, 0, 0],
            },
        )
        .unwrap();
    engine
        .send(EngineCommand::EndStroke {
            edit_id: 40,
            disposition: StrokeDisposition::Complete {
                final_sample: Some(PointerSample::Slice {
                    axis: SliceAxis::Axial,
                    voxel: [dirty_chunk_count * 32 - 2, 0, 0],
                }),
            },
        })
        .unwrap();

    wait_for_summary(&engine, epoch, 2);
    let mesh_change = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::MeshInvalidated {
                epoch: event_epoch,
                revision: 2,
                ..
            } | EngineEvent::MeshReset {
                epoch: event_epoch,
                revision: 2,
                ..
            } if *event_epoch == epoch
        )
    });
    let EngineEvent::MeshInvalidated { chunks, .. } = mesh_change else {
        panic!("an edit larger than mesh worker capacity triggered a full mesh reset");
    };
    assert_eq!(chunks.len(), dirty_chunk_count as usize);
    assert!(chunks.len() > worker_limit);
    assert!(!chunks.contains(&ChunkCoord::new(total_chunk_count - 1, 0, 0)));
}

#[test]
fn engine_cavity_fill_remeshes_incrementally_and_supports_undo() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("open-interior.binvox");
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
        let index = voxel[0] + dimensions[0] * (voxel[1] + dimensions[1] * voxel[2]);
        occupancy[index as usize] = 1;
    }
    write_binvox(&path, dimensions, &occupancy);

    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, .. } = replaced else {
        unreachable!()
    };

    let job_id = engine.start_fill_enclosed_cavities().unwrap();
    let cavities_filled = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::CavitiesFilled {
                epoch: event_epoch,
                revision: 2,
                added_voxels: 1,
            } if *event_epoch == epoch
        )
    });
    assert!(matches!(
        cavities_filled,
        EngineEvent::CavitiesFilled {
            added_voxels: 1,
            ..
        }
    ));
    wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Busy {
                job_id: event_job,
                active: false,
                ..
            } if *event_job == job_id
        )
    });

    engine.send(EngineCommand::Undo).unwrap();
    let undone = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Summary { epoch: event_epoch, summary }
                if *event_epoch == epoch && summary.revision == 1
        )
    });
    let EngineEvent::Summary { summary, .. } = undone else {
        unreachable!()
    };
    assert_eq!(summary.occupied_count, 6);
    assert!(summary.can_redo);
    wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::MeshInvalidated {
                epoch: event_epoch,
                revision: 1,
                ..
            } if *event_epoch == epoch
        )
    });
}

fn wait_for_summary(
    engine: &EngineHandle,
    expected_epoch: u64,
    expected_revision: u64,
) -> voxel_ink::DocumentSummary {
    let event = wait_for_event(engine, |event| {
        matches!(
            event,
            EngineEvent::Summary { epoch, summary }
                if *epoch == expected_epoch && summary.revision == expected_revision
        )
    });
    let EngineEvent::Summary { summary, .. } = event else {
        unreachable!()
    };
    summary
}

fn load_single_chunk(occupancy: Vec<u8>) -> (EngineHandle, u64, MeshJobTag, Vec<CompactQuad>) {
    let directory = tempdir().unwrap();
    let dimensions = [occupancy.len() as u32, 1, 1];
    let path = directory.path().join("single-chunk.binvox");
    write_binvox(&path, dimensions, &occupancy);
    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, .. } = replaced else {
        unreachable!()
    };
    let baseline = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::MeshChunk { tag, .. }
                if tag.document_epoch == epoch
                    && tag.revision == 1
                    && tag.chunk == ChunkCoord::new(0, 0, 0)
        )
    });
    let EngineEvent::MeshChunk { tag, quads, .. } = baseline else {
        unreachable!()
    };
    (engine, epoch, tag, quads)
}

#[test]
fn leak_light_precomputes_without_mutating_or_remeshing_the_document() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("leak-light.binvox");
    let dimensions = [7, 7, 7];
    let mut occupancy = vec![1; 343];
    let index = |voxel: [u32; 3]| {
        (voxel[0] + dimensions[0] * (voxel[1] + dimensions[1] * voxel[2])) as usize
    };
    for voxel in [[0, 3, 3], [1, 3, 3], [2, 3, 3], [2, 2, 3], [2, 2, 2]] {
        occupancy[index(voxel)] = 0;
    }
    write_binvox(&path, dimensions, &occupancy);
    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(path).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, summary, .. } = replaced else {
        unreachable!()
    };
    let original_count = summary.occupied_count;
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut saw_computing = false;
    let mut saw_preparing = false;
    let mut saw_field = false;
    loop {
        if let Some(event) = engine.try_event() {
            match event {
                EngineEvent::LeakLightStatus {
                    epoch: event_epoch,
                    status: LeakLightStatus::Computing,
                    ..
                } if event_epoch == epoch => saw_computing = true,
                EngineEvent::LeakLightStatus {
                    epoch: event_epoch,
                    status: LeakLightStatus::Preparing,
                    ..
                } if event_epoch == epoch => saw_preparing = true,
                EngineEvent::LeakDistanceField {
                    epoch: event_epoch,
                    revision,
                    field,
                    ..
                } if event_epoch == epoch => {
                    assert_eq!(revision, summary.revision);
                    assert_eq!(field.steps().len(), occupancy.len());
                    saw_field = true;
                }
                EngineEvent::LeakLightStatus {
                    epoch: event_epoch,
                    status: LeakLightStatus::Ready { .. },
                    ..
                } if event_epoch == epoch => break,
                EngineEvent::Summary { summary, .. } => {
                    assert_eq!(summary.occupied_count, original_count);
                    assert_eq!(summary.revision, 1);
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for leak light"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(saw_computing);
    assert!(saw_preparing);
    assert!(saw_field);

    engine
        .send(EngineCommand::ConfigureLeakLight { enabled: true })
        .unwrap();
    let _ready = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::LeakLightStatus {
                epoch: event_epoch,
                status: LeakLightStatus::Ready { .. },
                ..
            } if *event_epoch == epoch
        )
    });

    engine
        .send(EngineCommand::ConfigureLeakLight { enabled: false })
        .unwrap();
    let _off = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::LeakLightStatus {
                epoch: event_epoch,
                status: LeakLightStatus::Off,
                ..
            } if *event_epoch == epoch
        )
    });
    engine
        .send(EngineCommand::ConfigureLeakLight { enabled: true })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(event) = engine.try_event() {
            match event {
                EngineEvent::LeakLightStatus {
                    epoch: event_epoch,
                    status: LeakLightStatus::Ready { .. },
                    ..
                } if event_epoch == epoch => break,
                EngineEvent::LeakLightStatus {
                    epoch: event_epoch,
                    status: LeakLightStatus::Computing,
                    ..
                } if event_epoch == epoch => {
                    panic!("enabling a precomputed revision recomputed topology")
                }
                EngineEvent::LeakDistanceField {
                    epoch: event_epoch, ..
                } if event_epoch == epoch => {
                    panic!("enabling a precomputed revision re-streamed distances")
                }
                EngineEvent::MeshReset {
                    epoch: event_epoch, ..
                }
                | EngineEvent::MeshChunk {
                    tag:
                        voxel_ink::mesh::MeshJobTag {
                            document_epoch: event_epoch,
                            ..
                        },
                    ..
                } if event_epoch == epoch => {
                    panic!("enabling a precomputed revision rebuilt geometry")
                }
                _ => {}
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for cached leak light"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn one_voxel_brush() -> BrushSpec {
    BrushSpec {
        shape: BrushShape::Round,
        depth: BrushDepth::Slice,
        size: BrushSize::voxels(1).unwrap(),
    }
}

fn wait_for_event(
    engine: &EngineHandle,
    mut predicate: impl FnMut(&EngineEvent) -> bool,
) -> EngineEvent {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(event) = engine.try_event()
            && predicate(&event)
        {
            return event;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for engine event"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn write_multilabel_nifti(
    path: &std::path::Path,
    dimensions: [u32; 3],
    voxels: &[u8],
    caret_xml: Option<&[u8]>,
) {
    let mut extension_bytes = Vec::new();
    let has_ext = if let Some(xml) = caret_xml {
        let mut payload = xml.to_vec();
        let rem = (payload.len() + 8) % 16;
        if rem != 0 {
            payload.resize(payload.len() + (16 - rem), 0);
        }
        let esize = i32::try_from(payload.len() + 8).unwrap();
        extension_bytes.extend_from_slice(&esize.to_le_bytes());
        extension_bytes.extend_from_slice(&0_i32.to_le_bytes());
        extension_bytes.extend_from_slice(&payload);
        true
    } else {
        false
    };
    let voxel_offset = 352 + extension_bytes.len();
    let mut bytes = vec![0_u8; voxel_offset + voxels.len()];
    bytes[0..4].copy_from_slice(&348_i32.to_le_bytes());
    let dims = dimensions.map(|axis| i16::try_from(axis).unwrap());
    for (index, value) in [3_i16, dims[0], dims[1], dims[2]].into_iter().enumerate() {
        bytes[40 + index * 2..42 + index * 2].copy_from_slice(&value.to_le_bytes());
    }
    for index in 4..8 {
        bytes[40 + index * 2..42 + index * 2].copy_from_slice(&1_i16.to_le_bytes());
    }
    bytes[70..72].copy_from_slice(&2_i16.to_le_bytes());
    bytes[72..74].copy_from_slice(&8_i16.to_le_bytes());
    for index in 1..=3 {
        bytes[76 + index * 4..80 + index * 4].copy_from_slice(&0.4_f32.to_le_bytes());
    }
    bytes[108..112].copy_from_slice(&(voxel_offset as f32).to_le_bytes());
    bytes[112..116].copy_from_slice(&1.0_f32.to_le_bytes());
    bytes[123] = 2;
    bytes[344..348].copy_from_slice(b"n+1\0");
    if has_ext {
        bytes[348] = 1;
        bytes[352..voxel_offset].copy_from_slice(&extension_bytes);
    }
    bytes[voxel_offset..].copy_from_slice(voxels);
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn multilabel_nifti_supports_visibility_protection_add_label_and_save_roundtrip() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("cranio.nii");
    let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<CaretExtension><VolumeInformation Index="0"><LabelTable><Label Key="1" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[mandible]]></Label><Label Key="3" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[skull]]></Label></LabelTable></VolumeInformation></CaretExtension>"#;
    write_multilabel_nifti(&source, [4, 1, 1], &[0, 1, 3, 0], Some(xml));

    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(source).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, summary, .. } = replaced else {
        unreachable!()
    };
    assert!(!summary.normalized_non_binary);
    assert!(!summary.is_dirty());
    assert!(summary.is_multilabel);
    assert_eq!(summary.active_label, 1);
    assert!(summary.protect_other_labels);
    assert_eq!(summary.labels.len(), 2);
    assert_eq!(summary.labels[0].name, "mandible");
    assert_eq!(summary.labels[1].name, "skull");
    assert_ne!(summary.labels[0].color, summary.labels[1].color);

    // Hide label 3: does not bump revision or mark dirty, emits MeshInvalidated.
    let mut visible = voxel_ink::LabelMask::ALL_NONZERO;
    visible.remove(3);
    engine
        .send(EngineCommand::SetVisibleLabels(visible))
        .unwrap();
    let vis_summary = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Summary { epoch: event_epoch, summary }
                if *event_epoch == epoch
                    && summary.labels.iter().any(|entry| entry.id == 3 && !entry.visible)
        )
    });
    let EngineEvent::Summary { summary, .. } = vis_summary else {
        unreachable!()
    };
    assert_eq!(summary.revision, 1);
    assert!(!summary.is_dirty());
    wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::MeshInvalidated {
                epoch: event_epoch,
                revision: 1,
                ..
            } if *event_epoch == epoch
        )
    });

    // Add label 4 ("implant"), select it automatically, paint voxel 3, and save as a new NIfTI.
    engine
        .send(EngineCommand::AddLabel {
            id: Some(4),
            name: "implant".into(),
        })
        .unwrap();
    let added_summary = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::Summary { epoch: event_epoch, summary }
                if *event_epoch == epoch && summary.active_label == 4
        )
    });
    let EngineEvent::Summary { summary, .. } = added_summary else {
        unreachable!()
    };
    assert!(summary.is_dirty());
    assert!(
        summary
            .labels
            .iter()
            .any(|entry| entry.id == 4 && entry.name == "implant")
    );

    engine
        .send(EngineCommand::BeginStroke {
            edit_id: 1,
            tool: Tool::Paint,
            spec: one_voxel_brush(),
            space: StrokeSpace::Slice(SliceAxis::Axial),
            initial_sample: PointerSample::Slice {
                axis: SliceAxis::Axial,
                voxel: [3, 0, 0],
            },
            cancel: CancellationToken::default(),
        })
        .unwrap();
    engine
        .send(EngineCommand::EndStroke {
            edit_id: 1,
            disposition: StrokeDisposition::Complete { final_sample: None },
        })
        .unwrap();
    wait_for_summary(&engine, epoch, 2);

    let destination = directory.path().join("cranio-saved.nii");
    let save_job = engine
        .start_save(destination.clone(), voxel_ink::io::SaveMode::SaveAs)
        .unwrap();
    wait_for_event(
        &engine,
        |event| matches!(event, EngineEvent::Saved { job_id, .. } if *job_id == save_job),
    );

    let loaded = voxel_ink::io::load_path(&destination, &CancellationToken::default()).unwrap();
    assert_eq!(loaded.decoded.occupancy, [0, 1, 3, 4]);
    assert!(!loaded.decoded.normalized_non_binary);
    assert!(
        loaded
            .decoded
            .labels
            .iter()
            .any(|label| label.id == 4 && label.name.as_deref() == Some("implant"))
    );
}

#[test]
fn visibility_toggle_skips_remeshing_isolated_single_label_chunks() {
    let directory = tempdir().unwrap();
    let source = directory.path().join("separated-labels.nii");
    // Two labels in completely separate chunks: label 1 in chunk (0,0,0), label 3 in chunk (2,0,0).
    let dimensions = [96, 2, 2];
    let mut voxels = vec![0_u8; 96 * 2 * 2];
    voxels[1] = 1;
    voxels[80] = 3;
    write_multilabel_nifti(&source, dimensions, &voxels, None);

    let engine = EngineHandle::spawn(egui::Context::default());
    engine.start_load(source).unwrap();
    let replaced = wait_for_event(&engine, |event| {
        matches!(event, EngineEvent::DocumentReplaced { .. })
    });
    let EngineEvent::DocumentReplaced { epoch, .. } = replaced else {
        unreachable!()
    };

    // Wait for both non-empty chunks to be meshed initially.
    let mut meshed = std::collections::HashSet::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while meshed.len() < 2 {
        if let Some(EngineEvent::MeshChunk { tag, quads, .. }) = engine.try_event()
            && tag.document_epoch == epoch
            && !quads.is_empty()
        {
            meshed.insert(tag.chunk);
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for initial chunks"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(meshed.contains(&ChunkCoord::new(0, 0, 0)));
    assert!(meshed.contains(&ChunkCoord::new(2, 0, 0)));

    // Solo label 1: chunk (2,0,0) is hidden on the GPU without remeshing, and chunk (0,0,0)
    // already has its exact geometry built.
    engine
        .send(EngineCommand::SetVisibleLabels(
            voxel_ink::LabelMask::single(1),
        ))
        .unwrap();
    let invalidated = wait_for_event(&engine, |event| {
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
    assert!(
        chunks.is_empty(),
        "isolated single-label chunks must not require remeshing on Solo, got {chunks:?}"
    );

    // Show all again: chunk (2,0,0) is still resident on the GPU with its exact geometry!
    engine
        .send(EngineCommand::SetVisibleLabels(
            voxel_ink::LabelMask::ALL_NONZERO,
        ))
        .unwrap();
    let restored = wait_for_event(&engine, |event| {
        matches!(
            event,
            EngineEvent::MeshInvalidated {
                epoch: event_epoch,
                ..
            } if *event_epoch == epoch
        )
    });
    let EngineEvent::MeshInvalidated { chunks, .. } = restored else {
        unreachable!()
    };
    assert!(
        chunks.is_empty(),
        "restoring single-label chunks must require zero remeshing, got {chunks:?}"
    );
}
