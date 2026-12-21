use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc, RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::SystemTime,
};

use rayon::prelude::*;

use crate::{
    AppError, Result,
    cancel::CancellationToken,
    codecs::{CodecSaveState, NiftiExtension, SourceVariant},
    error::checked_voxel_count,
    labels::{
        LabelDescriptor, LabelEntry, LabelMask, LabelTable, encode_caret_label_table,
        parse_caret_label_table,
    },
    mesh::ChunkLabelIndex,
};

pub const HISTORY_TRANSACTIONS: usize = 256;
pub const HISTORY_BYTES: usize = 128 * 1024 * 1024;
const EXTERIOR_STACK_BYTES: usize = 64 * 1024 * 1024;
const LEAK_DISTANCE_QUEUE_BYTES: usize = 64 * 1024 * 1024;
const CANCELLATION_CHECK_INTERVAL: usize = 64 * 1024;
const MAX_LEAK_DISTANCE_STEPS: u16 = i16::MAX as u16;
const SEALED_LEAK_DISTANCE: u16 = u16::MAX;
const LEAK_DISTANCE_DIAGONALS: f64 = 8.0;

pub type Matrix4 = [[f64; 4]; 4];

/// A compact, read-only view of the document's live visible occupancy.
///
/// The document keeps this one-bit-per-voxel mask synchronized with its byte
/// storage and label visibility under a write lock. Consumers use [`Self::try_read`]
/// so latency sensitive work can conservatively defer rather than block during an edit.
#[derive(Clone)]
pub struct SharedOccupancy {
    dimensions: [u32; 3],
    mask: Arc<RwLock<VoxelBitSet>>,
}

impl std::fmt::Debug for SharedOccupancy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SharedOccupancy")
            .field("dimensions", &self.dimensions)
            .finish_non_exhaustive()
    }
}

impl SharedOccupancy {
    pub(crate) fn from_voxels(
        dimensions: [u32; 3],
        occupancy: &[u8],
        visible_labels: LabelMask,
    ) -> Result<(Self, [u64; 256], u64)> {
        let mut mask = VoxelBitSet::zeroed(occupancy.len())?;
        let lut = visible_labels.to_bool_lut();
        const WORDS_PER_BLOCK: usize = 1024;
        let label_counts = mask
            .words
            .par_chunks_mut(WORDS_PER_BLOCK)
            .enumerate()
            .map(|(block_index, words_block)| {
                let mut counts = [0_u64; 256];
                let base_word = block_index * WORDS_PER_BLOCK;
                for (offset, word) in words_block.iter_mut().enumerate() {
                    let start = (base_word + offset) * 64;
                    let end = (start + 64).min(occupancy.len());
                    let chunk = &occupancy[start..end];
                    let mut bits = 0_u64;
                    let mut group_offset = 0_usize;
                    let mut groups = chunk.chunks_exact(8);
                    for group in &mut groups {
                        if u64::from_ne_bytes(group.try_into().expect("8-byte slice")) == 0 {
                            counts[0] += 8;
                        } else {
                            let mut byte_bits = 0_u64;
                            for (bit, &value) in group.iter().enumerate() {
                                counts[usize::from(value)] += 1;
                                byte_bits |= u64::from(lut[usize::from(value)]) << bit;
                            }
                            bits |= byte_bits << group_offset;
                        }
                        group_offset += 8;
                    }
                    for (bit, &value) in groups.remainder().iter().enumerate() {
                        counts[usize::from(value)] += 1;
                        bits |= u64::from(lut[usize::from(value)]) << (group_offset + bit);
                    }
                    *word = bits;
                }
                counts
            })
            .reduce(
                || [0_u64; 256],
                |mut acc, part| {
                    for (total, count) in acc.iter_mut().zip(part) {
                        *total += count;
                    }
                    acc
                },
            );
        let occupied_count = occupancy.len() as u64 - label_counts[0];
        Ok((
            Self {
                dimensions,
                mask: Arc::new(RwLock::new(mask)),
            },
            label_counts,
            occupied_count,
        ))
    }

    fn rebuild_visible(&self, occupancy: &[u8], visible_labels: LabelMask) {
        let mut mask = self.write();
        let lut = visible_labels.to_bool_lut();
        const WORDS_PER_BLOCK: usize = 1024;
        mask.words
            .par_chunks_mut(WORDS_PER_BLOCK)
            .enumerate()
            .for_each(|(block_index, words_block)| {
                let base_word = block_index * WORDS_PER_BLOCK;
                for (offset, word) in words_block.iter_mut().enumerate() {
                    let start = (base_word + offset) * 64;
                    let end = (start + 64).min(occupancy.len());
                    *word = pack_visible_word(&occupancy[start..end], &lut);
                }
            });
    }

    fn rebuild_visible_indexed(
        &self,
        dimensions: [u32; 3],
        occupancy: &[u8],
        visible_labels: LabelMask,
        changed_labels: LabelMask,
        chunk_index: &ChunkLabelIndex,
    ) {
        if chunk_index.is_empty() {
            self.rebuild_visible(occupancy, visible_labels);
            return;
        }
        let mut mask = self.write();
        let lut = visible_labels.to_bool_lut();
        const WORDS_PER_BLOCK: usize = 1024;
        mask.words
            .par_chunks_mut(WORDS_PER_BLOCK)
            .enumerate()
            .for_each(|(block_index, words_block)| {
                let base_word = block_index * WORDS_PER_BLOCK;
                let block_start = base_word * 64;
                let block_end = (block_start + words_block.len() * 64).min(occupancy.len());
                if !chunk_index.voxel_range_intersects_core(
                    dimensions,
                    block_start,
                    block_end,
                    changed_labels,
                ) {
                    return;
                }
                for (offset, word) in words_block.iter_mut().enumerate() {
                    let start = (base_word + offset) * 64;
                    let end = (start + 64).min(occupancy.len());
                    *word = pack_visible_word(&occupancy[start..end], &lut);
                }
            });
    }

    pub(crate) fn snapshot_bitset(&self) -> Result<VoxelBitSet> {
        let mask = self.mask.read().expect("shared occupancy mask poisoned");
        mask.try_clone()
    }

    #[must_use]
    pub const fn dimensions(&self) -> [u32; 3] {
        self.dimensions
    }

    /// Acquires a coherent occupancy snapshot without waiting for an edit.
    #[must_use]
    pub fn try_read(&self) -> Option<SharedOccupancyRead<'_>> {
        self.mask.try_read().ok().map(|mask| SharedOccupancyRead {
            dimensions: self.dimensions,
            mask,
        })
    }

    fn write(&self) -> RwLockWriteGuard<'_, VoxelBitSet> {
        self.mask.write().expect("shared occupancy mask poisoned")
    }
}

pub struct SharedOccupancyRead<'a> {
    dimensions: [u32; 3],
    mask: RwLockReadGuard<'a, VoxelBitSet>,
}

impl SharedOccupancyRead<'_> {
    #[must_use]
    pub const fn dimensions(&self) -> [u32; 3] {
        self.dimensions
    }

    #[must_use]
    pub fn occupied(&self, index: u32) -> Option<bool> {
        let index = usize::try_from(index).ok()?;
        (index < self.mask.len).then(|| self.mask.contains(index))
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SpatialUnits {
    #[default]
    Unknown,
    Meter,
    Millimeter,
    Micron,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VolumeGeometry {
    pub dimensions: [u32; 3],
    pub index_to_world: Matrix4,
    pub world_to_index: Matrix4,
    pub spacing: [f64; 3],
    pub units: SpatialUnits,
}

impl VolumeGeometry {
    pub fn new(dimensions: [u32; 3], index_to_world: Matrix4, units: SpatialUnits) -> Result<Self> {
        checked_voxel_count(dimensions)?;
        if !index_to_world
            .iter()
            .flatten()
            .all(|value| value.is_finite())
        {
            return Err(AppError::InvalidAffine);
        }
        let world_to_index = invert_matrix(index_to_world).ok_or(AppError::InvalidAffine)?;
        let spacing = [
            vector_length([
                index_to_world[0][0],
                index_to_world[1][0],
                index_to_world[2][0],
            ]),
            vector_length([
                index_to_world[0][1],
                index_to_world[1][1],
                index_to_world[2][1],
            ]),
            vector_length([
                index_to_world[0][2],
                index_to_world[1][2],
                index_to_world[2][2],
            ]),
        ];
        if spacing
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(AppError::InvalidAffine);
        }
        Ok(Self {
            dimensions,
            index_to_world,
            world_to_index,
            spacing,
            units,
        })
    }

    #[must_use]
    pub fn index_point_to_world(&self, point: [f64; 3]) -> [f64; 3] {
        transform_point(self.index_to_world, point)
    }

    #[must_use]
    pub fn world_point_to_index(&self, point: [f64; 3]) -> [f64; 3] {
        transform_point(self.world_to_index, point)
    }

    #[must_use]
    pub fn world_vector_to_index(&self, vector: [f64; 3]) -> [f64; 3] {
        transform_vector(self.world_to_index, vector)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceIdentity {
    pub canonical_path: PathBuf,
    pub size: u64,
    pub modified: SystemTime,
    pub sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Tool {
    #[default]
    Inspect,
    Paint,
    Erase,
    Bridge,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SliceAxis {
    Axial,
    Coronal,
    Sagittal,
}

impl SliceAxis {
    #[must_use]
    pub const fn normal_axis(self) -> usize {
        match self {
            Self::Sagittal => 0,
            Self::Coronal => 1,
            Self::Axial => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DocumentSummary {
    pub dimensions: [u32; 3],
    pub spacing: [f64; 3],
    pub units: SpatialUnits,
    pub source_path: PathBuf,
    pub source_variant: SourceVariant,
    pub cursor: [u32; 3],
    pub occupied_count: u64,
    pub normalized_non_binary: bool,
    pub revision: u64,
    pub saved_revision: u64,
    pub label_table_dirty: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub labels: Vec<LabelEntry>,
    pub active_label: u8,
    pub protect_other_labels: bool,
    pub is_multilabel: bool,
}

impl DocumentSummary {
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.revision != self.saved_revision || self.label_table_dirty
    }

    #[must_use]
    pub fn visible_mask(&self) -> LabelMask {
        let mut mask = LabelMask::EMPTY;
        for entry in &self.labels {
            if entry.visible {
                mask.insert(entry.id);
            }
        }
        mask
    }

    #[must_use]
    pub fn active_label_visible(&self) -> bool {
        self.labels
            .iter()
            .find(|entry| entry.id == self.active_label)
            .is_some_and(|entry| entry.visible)
    }
}

/// Returns whether a voxel with value `current` should change to `new_value`
/// under the active label, overwrite protection, and visibility rules.
#[must_use]
pub const fn can_modify_voxel(
    current: u8,
    new_value: u8,
    active_label: u8,
    protect_other_labels: bool,
    visible_labels: LabelMask,
) -> bool {
    if current == new_value {
        return false;
    }
    if current != 0 && !visible_labels.contains(current) {
        return false;
    }
    if new_value == 0 {
        !protect_other_labels || current == active_label
    } else {
        if !visible_labels.contains(new_value) {
            return false;
        }
        current == 0 || !protect_other_labels
    }
}

#[derive(Clone, Copy)]
pub struct VolumeView<'a> {
    pub dimensions: [u32; 3],
    pub occupancy: &'a [u8],
    pub geometry: &'a VolumeGeometry,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LeakDistanceField {
    steps: Vec<u16>,
    distance_scale: f64,
    degraded: bool,
}

impl LeakDistanceField {
    #[must_use]
    pub fn steps(&self) -> &[u16] {
        &self.steps
    }

    #[must_use]
    pub const fn distance_scale(&self) -> f64 {
        self.distance_scale
    }

    #[must_use]
    pub const fn degraded(&self) -> bool {
        self.degraded
    }
}

#[derive(Clone, Debug)]
struct Transaction {
    changes: TransactionChanges,
    value: u8,
    before_revision: u64,
    after_revision: u64,
}

impl Transaction {
    const fn bytes(&self) -> usize {
        self.changes.bytes()
    }

    fn changed_voxels(&self) -> ChangedVoxels<'_> {
        match &self.changes {
            TransactionChanges::Voxels { indices, .. } => ChangedVoxels::Indices(indices),
            TransactionChanges::Spans(spans) => ChangedVoxels::Spans(spans),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ChangedVoxels<'a> {
    Indices(&'a [u32]),
    Spans(&'a [IndexSpan]),
}

#[derive(Clone, Debug)]
enum TransactionChanges {
    Voxels {
        indices: Vec<u32>,
        previous: Vec<u8>,
    },
    Spans(Vec<IndexSpan>),
}

impl TransactionChanges {
    const fn bytes(&self) -> usize {
        match self {
            Self::Voxels { indices, previous } => {
                indices.len() * size_of::<u32>() + previous.len() * size_of::<u8>()
            }
            Self::Spans(spans) => spans.len() * size_of::<IndexSpan>(),
        }
    }

    #[cfg(test)]
    fn voxel_count(&self) -> u64 {
        match self {
            Self::Voxels { indices, .. } => indices.len() as u64,
            Self::Spans(spans) => spans.iter().map(|span| u64::from(span.len)).sum(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexSpan {
    pub(crate) start: u32,
    pub(crate) len: u32,
}

#[derive(Debug)]
struct ActiveStroke {
    indices: Vec<u32>,
    previous: Vec<u8>,
    seen: HashMap<u32, u8>,
    value: u8,
    active_label: u8,
    protect_other_labels: bool,
    visible_labels: LabelMask,
    before_revision: u64,
}

#[derive(Debug)]
pub struct VolumeDocument {
    geometry: VolumeGeometry,
    occupancy: Vec<u8>,
    shared_occupancy: SharedOccupancy,
    source_identity: SourceIdentity,
    source_variant: SourceVariant,
    save_state: CodecSaveState,
    cursor: [u32; 3],
    label_counts: [u64; 256],
    occupied_count: u64,
    labels: LabelTable,
    active_label: u8,
    visible_labels: LabelMask,
    protect_other_labels: bool,
    label_table_dirty: bool,
    normalized_non_binary: bool,
    revision: u64,
    saved_revision: u64,
    next_revision: u64,
    undo: Vec<Transaction>,
    redo: Vec<Transaction>,
    history_bytes: usize,
    active_stroke: Option<ActiveStroke>,
}

impl VolumeDocument {
    pub fn new(
        geometry: VolumeGeometry,
        occupancy: Vec<u8>,
        source_identity: SourceIdentity,
        source_variant: SourceVariant,
        save_state: CodecSaveState,
        normalized_non_binary: bool,
    ) -> Result<Self> {
        Self::new_with_labels(
            geometry,
            occupancy,
            source_identity,
            source_variant,
            save_state,
            normalized_non_binary,
            &[],
        )
    }

    pub fn new_with_labels(
        geometry: VolumeGeometry,
        occupancy: Vec<u8>,
        source_identity: SourceIdentity,
        source_variant: SourceVariant,
        save_state: CodecSaveState,
        normalized_non_binary: bool,
        decoded_labels: &[LabelDescriptor],
    ) -> Result<Self> {
        let count = checked_voxel_count(geometry.dimensions)?;
        if occupancy.len() != count {
            return Err(AppError::InvalidDimensions(format!(
                "expected {count} occupancy bytes, got {}",
                occupancy.len()
            )));
        }
        let visible_labels = LabelMask::ALL_NONZERO;
        let (shared_occupancy, label_counts, occupied_count) =
            SharedOccupancy::from_voxels(geometry.dimensions, &occupancy, visible_labels)?;
        let labels = LabelTable::from_decoded(decoded_labels, &label_counts);
        let active_label = labels.first_id();
        let revision = 1;
        Ok(Self {
            cursor: geometry.dimensions.map(|axis| axis / 2),
            geometry,
            occupancy,
            shared_occupancy,
            source_identity,
            source_variant,
            save_state,
            label_counts,
            occupied_count,
            labels,
            active_label,
            visible_labels,
            protect_other_labels: true,
            label_table_dirty: false,
            normalized_non_binary,
            revision,
            saved_revision: if normalized_non_binary { 0 } else { revision },
            next_revision: revision + 1,
            undo: Vec::new(),
            redo: Vec::new(),
            history_bytes: 0,
            active_stroke: None,
        })
    }

    #[must_use]
    pub fn summary(&self) -> DocumentSummary {
        DocumentSummary {
            dimensions: self.geometry.dimensions,
            spacing: self.geometry.spacing,
            units: self.geometry.units,
            source_path: self.source_identity.canonical_path.clone(),
            source_variant: self.source_variant,
            cursor: self.cursor,
            occupied_count: self.occupied_count,
            normalized_non_binary: self.normalized_non_binary,
            revision: self.revision,
            saved_revision: self.saved_revision,
            label_table_dirty: self.label_table_dirty,
            can_undo: !self.undo.is_empty(),
            can_redo: !self.redo.is_empty(),
            labels: self.labels.entries(self.visible_labels, &self.label_counts),
            active_label: self.active_label,
            protect_other_labels: self.protect_other_labels,
            is_multilabel: self.labels.is_multilabel(),
        }
    }

    #[must_use]
    pub const fn active_label(&self) -> u8 {
        self.active_label
    }

    #[must_use]
    pub const fn visible_labels(&self) -> LabelMask {
        self.visible_labels
    }

    #[must_use]
    pub const fn protect_other_labels(&self) -> bool {
        self.protect_other_labels
    }

    #[must_use]
    pub const fn label_table(&self) -> &LabelTable {
        &self.labels
    }

    pub fn set_active_label(&mut self, id: u8) -> Result<()> {
        if !self.labels.contains(id) {
            return Err(AppError::InvalidDimensions(format!(
                "label {id} does not exist in this volume"
            )));
        }
        self.active_label = id;
        Ok(())
    }

    pub fn set_visible_labels(&mut self, visible: LabelMask) -> LabelMask {
        let changed = self.visible_labels.symmetric_difference(visible);
        if changed.is_empty() {
            return changed;
        }
        self.visible_labels = visible;
        self.shared_occupancy
            .rebuild_visible(&self.occupancy, self.visible_labels);
        changed
    }

    pub(crate) fn set_visible_labels_indexed(
        &mut self,
        visible: LabelMask,
        chunk_index: &ChunkLabelIndex,
    ) -> LabelMask {
        let changed = self.visible_labels.symmetric_difference(visible);
        if changed.is_empty() {
            return changed;
        }
        self.visible_labels = visible;
        self.shared_occupancy.rebuild_visible_indexed(
            self.geometry.dimensions,
            &self.occupancy,
            self.visible_labels,
            changed,
            chunk_index,
        );
        changed
    }

    pub const fn set_protect_other_labels(&mut self, protect: bool) {
        self.protect_other_labels = protect;
    }

    pub fn add_label(&mut self, requested_id: Option<u8>, name: &str) -> Result<u8> {
        if matches!(self.source_variant, SourceVariant::Binvox { version: 1 }) {
            return Err(AppError::InvalidDimensions(
                "BINVOX version 1 supports only one label; use NIfTI, VOX, or BINVOX version 2 for multiple labels".into(),
            ));
        }
        let id = self.labels.add_label(requested_id, name)?;
        self.visible_labels.insert(id);
        self.active_label = id;
        if let CodecSaveState::Nifti(metadata) = &mut self.save_state {
            let descriptors = self.labels.descriptors();
            if let Some(extension) = metadata
                .extensions
                .iter_mut()
                .find(|extension| parse_caret_label_table(&extension.payload).is_some())
            {
                extension.payload =
                    encode_caret_label_table(&descriptors, Some(&extension.payload));
            } else {
                metadata.extensions.push(NiftiExtension {
                    code: 0,
                    payload: encode_caret_label_table(&descriptors, None),
                });
            }
            self.label_table_dirty = true;
        }
        Ok(id)
    }

    #[must_use]
    pub const fn geometry(&self) -> &VolumeGeometry {
        &self.geometry
    }

    #[must_use]
    pub const fn source_identity(&self) -> &SourceIdentity {
        &self.source_identity
    }

    #[must_use]
    pub const fn source_variant(&self) -> SourceVariant {
        self.source_variant
    }

    #[must_use]
    pub const fn save_state(&self) -> &CodecSaveState {
        &self.save_state
    }

    #[must_use]
    pub fn view(&self) -> VolumeView<'_> {
        VolumeView {
            dimensions: self.geometry.dimensions,
            occupancy: &self.occupancy,
            geometry: &self.geometry,
        }
    }

    #[must_use]
    pub fn shared_occupancy(&self) -> SharedOccupancy {
        self.shared_occupancy.clone()
    }

    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    #[must_use]
    pub const fn saved_revision(&self) -> u64 {
        self.saved_revision
    }

    #[must_use]
    pub const fn next_revision(&self) -> u64 {
        self.next_revision
    }

    #[must_use]
    pub const fn occupied_count(&self) -> u64 {
        self.occupied_count
    }

    #[must_use]
    pub const fn cursor(&self) -> [u32; 3] {
        self.cursor
    }

    pub fn set_cursor(&mut self, cursor: [u32; 3]) {
        self.cursor = [
            cursor[0].min(self.geometry.dimensions[0] - 1),
            cursor[1].min(self.geometry.dimensions[1] - 1),
            cursor[2].min(self.geometry.dimensions[2] - 1),
        ];
    }

    pub fn begin_stroke(&mut self, value: u8) -> Result<()> {
        if value != 0 && !self.labels.contains(value) {
            return Err(AppError::InvalidDimensions(format!(
                "stroke value {value} is not an existing label"
            )));
        }
        if self.active_stroke.is_some() {
            self.cancel_stroke();
        }
        let active_label = if value == 0 { self.active_label } else { value };
        self.active_stroke = Some(ActiveStroke {
            indices: Vec::new(),
            previous: Vec::new(),
            seen: HashMap::new(),
            value,
            active_label,
            protect_other_labels: self.protect_other_labels,
            visible_labels: self.visible_labels,
            before_revision: self.revision,
        });
        Ok(())
    }

    pub fn apply_stroke_indices(
        &mut self,
        indices: impl IntoIterator<Item = u32>,
    ) -> Result<usize> {
        const ENTRY_BYTES: usize = size_of::<u32>() + size_of::<u8>();
        let stroke = self.active_stroke.as_mut().ok_or_else(|| {
            AppError::InvalidDimensions("a stroke must begin before samples are applied".into())
        })?;
        let mut shared_occupancy = self.shared_occupancy.write();
        let mut changed = 0;
        for index in indices {
            let offset = usize::try_from(index).map_err(|_| {
                AppError::InvalidDimensions("stroke index does not fit in memory".into())
            })?;
            let Some(cell) = self.occupancy.get_mut(offset) else {
                return Err(AppError::InvalidDimensions(format!(
                    "stroke index {index} is outside the volume"
                )));
            };
            let current = *cell;
            // Every index already changed by this stroke now equals `stroke.value`,
            // so this guard also skips repeated indices without a hash lookup.
            if !can_modify_voxel(
                current,
                stroke.value,
                stroke.active_label,
                stroke.protect_other_labels,
                stroke.visible_labels,
            ) {
                continue;
            }
            if stroke.indices.len() >= HISTORY_BYTES / ENTRY_BYTES {
                return Err(AppError::Allocation {
                    bytes: HISTORY_BYTES + ENTRY_BYTES,
                });
            }
            if stroke.indices.len() == stroke.indices.capacity() {
                stroke
                    .indices
                    .try_reserve(1024)
                    .map_err(|_| AppError::Allocation {
                        bytes: (stroke.indices.len() + 1024) * size_of::<u32>(),
                    })?;
            }
            if stroke.previous.len() == stroke.previous.capacity() {
                stroke
                    .previous
                    .try_reserve(1024)
                    .map_err(|_| AppError::Allocation {
                        bytes: (stroke.previous.len() + 1024) * size_of::<u8>(),
                    })?;
            }
            if stroke.seen.len() == stroke.seen.capacity() {
                stroke
                    .seen
                    .try_reserve(1024)
                    .map_err(|_| AppError::Allocation {
                        bytes: (stroke.seen.len() + 1024)
                            * (size_of::<u32>() + size_of::<u8>() + size_of::<usize>()),
                    })?;
            }
            stroke.seen.insert(index, current);
            self.label_counts[usize::from(current)] -= 1;
            self.label_counts[usize::from(stroke.value)] += 1;
            if current == 0 && stroke.value != 0 {
                self.occupied_count += 1;
            } else if current != 0 && stroke.value == 0 {
                self.occupied_count -= 1;
            }
            *cell = stroke.value;
            shared_occupancy.set(offset, stroke.visible_labels.contains(stroke.value));
            stroke.indices.push(index);
            stroke.previous.push(current);
            changed += 1;
        }
        Ok(changed)
    }

    #[must_use]
    pub(crate) fn active_stroke_indices(&self) -> Option<&[u32]> {
        self.active_stroke
            .as_ref()
            .map(|stroke| stroke.indices.as_slice())
    }

    pub(crate) fn stroke_start_occupied(&self, index: u32) -> Option<bool> {
        let offset = usize::try_from(index).ok()?;
        let current = *self.occupancy.get(offset)?;
        let value = self
            .active_stroke
            .as_ref()
            .and_then(|stroke| stroke.seen.get(&index).copied())
            .unwrap_or(current);
        Some(self.visible_labels.contains(value))
    }

    pub fn finish_stroke(&mut self) -> Option<u64> {
        let stroke = self.active_stroke.take()?;
        if stroke.indices.is_empty() {
            return None;
        }
        let after_revision = self.allocate_revision();
        let transaction = Transaction {
            changes: TransactionChanges::Voxels {
                indices: stroke.indices,
                previous: stroke.previous,
            },
            value: stroke.value,
            before_revision: stroke.before_revision,
            after_revision,
        };
        self.history_bytes += transaction.bytes();
        self.undo.push(transaction);
        self.history_bytes -= self.redo.iter().map(Transaction::bytes).sum::<usize>();
        self.redo.clear();
        self.revision = after_revision;
        self.trim_history();
        Some(after_revision)
    }

    pub fn cancel_stroke(&mut self) {
        let Some(stroke) = self.active_stroke.take() else {
            return;
        };
        let mut shared_occupancy = self.shared_occupancy.write();
        for (index, old_value) in stroke.indices.into_iter().zip(stroke.previous) {
            let offset = index as usize;
            self.occupancy[offset] = old_value;
            shared_occupancy.set(offset, self.visible_labels.contains(old_value));
            self.label_counts[usize::from(stroke.value)] -= 1;
            self.label_counts[usize::from(old_value)] += 1;
            if stroke.value != 0 && old_value == 0 {
                self.occupied_count -= 1;
            } else if stroke.value == 0 && old_value != 0 {
                self.occupied_count += 1;
            }
        }
    }

    /// Fill every empty voxel that cannot reach a volume boundary through a
    /// six-connected path avoiding currently visible labels. Hidden labels do not
    /// block exterior reachability and are never overwritten. Enclosed empty voxels
    /// are filled with the active label.
    pub fn fill_enclosed_cavities(&mut self, cancel: &CancellationToken) -> Result<u64> {
        self.cancel_stroke();
        cancel.check()?;
        let fill_label = self.active_label;
        if !self.visible_labels.contains(fill_label) {
            return Err(AppError::InvalidDimensions(
                "show the active label before filling enclosed cavities".into(),
            ));
        }

        let dimensions = self.geometry.dimensions.map(|axis| axis as usize);
        let voxel_count = self.occupancy.len() as u64;
        let visible_occupied_count: u64 = (1..=u8::MAX)
            .filter(|&id| self.visible_labels.contains(id))
            .map(|id| self.label_counts[usize::from(id)])
            .sum();
        // Empty and full masks are common import states, and a volume thinner
        // than three voxels has no voxel that is interior on every axis.
        if visible_occupied_count == 0
            || self.occupied_count == voxel_count
            || dimensions.contains(&1)
            || dimensions.contains(&2)
        {
            return Ok(0);
        }
        let exterior =
            classify_exterior_empty(&self.occupancy, dimensions, self.visible_labels, cancel)?;

        let max_spans = HISTORY_BYTES / size_of::<IndexSpan>();
        let mut spans: Vec<IndexSpan> = Vec::new();
        let initial_capacity = 64 * 1024;
        spans
            .try_reserve(initial_capacity)
            .map_err(|_| AppError::Allocation {
                bytes: initial_capacity * size_of::<IndexSpan>(),
            })?;
        for (index, &value) in self.occupancy.iter().enumerate() {
            if index.is_multiple_of(64 * 1024) {
                cancel.check()?;
            }
            if value != 0 || exterior.contains(index) {
                continue;
            }
            let index = index as u32;
            if let Some(last) = spans.last_mut()
                && last.start.checked_add(last.len) == Some(index)
            {
                last.len += 1;
                continue;
            }
            if spans.len() == max_spans {
                return Err(AppError::UndoHistoryLimit {
                    bytes: HISTORY_BYTES + size_of::<IndexSpan>(),
                    limit: HISTORY_BYTES,
                });
            }
            if spans.len() == spans.capacity() {
                let additional = (64 * 1024).min(max_spans - spans.len());
                spans
                    .try_reserve(additional)
                    .map_err(|_| AppError::Allocation {
                        bytes: (spans.len() + additional) * size_of::<IndexSpan>(),
                    })?;
            }
            spans.push(IndexSpan {
                start: index,
                len: 1,
            });
        }

        cancel.check()?;
        if spans.is_empty() {
            return Ok(0);
        }
        let added: u64 = spans.iter().map(|span| u64::from(span.len)).sum();
        let mut shared_occupancy = self.shared_occupancy.write();
        for span in &spans {
            let start = span.start as usize;
            let end = start + span.len as usize;
            self.occupancy[start..end].fill(fill_label);
            shared_occupancy.fill(start, end, true);
        }
        drop(shared_occupancy);
        self.occupied_count += added;
        self.label_counts[0] -= added;
        self.label_counts[usize::from(fill_label)] += added;
        let before_revision = self.revision;
        let after_revision = self.allocate_revision();
        let transaction = Transaction {
            changes: TransactionChanges::Spans(spans),
            value: fill_label,
            before_revision,
            after_revision,
        };
        self.history_bytes += transaction.bytes();
        self.undo.push(transaction);
        self.history_bytes -= self.redo.iter().map(Transaction::bytes).sum::<usize>();
        self.redo.clear();
        self.revision = after_revision;
        self.trim_history();
        Ok(added)
    }

    /// Computes reach-independent physical path distances from the volume boundary
    /// through six-connected non-visible/empty voxels. `u16::MAX` denotes visible
    /// solid or enclosed space; finite values are multiplied by the returned
    /// field's distance scale.
    pub fn leak_distance_field(&self, cancel: &CancellationToken) -> Result<LeakDistanceField> {
        cancel.check()?;
        compute_leak_distance(
            &self.occupancy,
            self.geometry.dimensions,
            &self.geometry.spacing,
            self.visible_labels,
            cancel,
        )
    }

    pub fn undo(&mut self) -> Option<u64> {
        self.cancel_stroke();
        let transaction = self.undo.pop()?;
        self.apply_transaction_undo(&transaction);
        self.revision = transaction.before_revision;
        let revision = self.revision;
        self.redo.push(transaction);
        Some(revision)
    }

    pub fn redo(&mut self) -> Option<u64> {
        self.cancel_stroke();
        let transaction = self.redo.pop()?;
        self.apply_transaction_redo(&transaction);
        self.revision = transaction.after_revision;
        let revision = self.revision;
        self.undo.push(transaction);
        Some(revision)
    }

    #[must_use]
    pub(crate) fn latest_undo_changes(&self) -> Option<ChangedVoxels<'_>> {
        self.undo.last().map(Transaction::changed_voxels)
    }

    #[must_use]
    pub(crate) fn latest_redo_changes(&self) -> Option<ChangedVoxels<'_>> {
        self.redo.last().map(Transaction::changed_voxels)
    }

    pub fn mark_saved(&mut self, identity: SourceIdentity, variant: SourceVariant, adopt: bool) {
        if adopt {
            self.source_identity = identity;
            self.source_variant = variant;
        }
        self.saved_revision = self.revision;
        self.normalized_non_binary = false;
        self.label_table_dirty = false;
        self.labels.clear_modified();
    }

    #[must_use]
    pub fn linear_index(&self, voxel: [u32; 3]) -> Option<u32> {
        linear_index(self.geometry.dimensions, voxel)
    }

    #[must_use]
    pub fn value(&self, voxel: [u32; 3]) -> Option<u8> {
        self.linear_index(voxel)
            .map(|index| self.occupancy[index as usize])
    }

    #[must_use]
    pub fn extract_slice(&self, axis: SliceAxis, coordinate: u32) -> Option<SliceImage> {
        self.try_extract_slice(axis, coordinate).ok()
    }

    pub fn try_extract_slice(&self, axis: SliceAxis, coordinate: u32) -> Result<SliceImage> {
        let dimensions = self.geometry.dimensions;
        if coordinate >= dimensions[axis.normal_axis()] {
            return Err(AppError::InvalidDimensions(format!(
                "slice coordinate {coordinate} is outside the {axis:?} axis"
            )));
        }
        let (width, height) = match axis {
            SliceAxis::Axial => (dimensions[0], dimensions[1]),
            SliceAxis::Coronal => (dimensions[0], dimensions[2]),
            SliceAxis::Sagittal => (dimensions[1], dimensions[2]),
        };
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(AppError::Allocation { bytes: usize::MAX })?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(pixel_count)
            .map_err(|_| AppError::Allocation { bytes: pixel_count })?;
        let [nx, ny, nz] = dimensions.map(|value| value as usize);
        let coordinate = coordinate as usize;
        let plane = nx * ny;
        match axis {
            SliceAxis::Axial => {
                let start = coordinate * plane;
                pixels.extend_from_slice(&self.occupancy[start..start + plane]);
            }
            SliceAxis::Coronal => {
                for z in 0..nz {
                    let start = z * plane + coordinate * nx;
                    pixels.extend_from_slice(&self.occupancy[start..start + nx]);
                }
            }
            SliceAxis::Sagittal => {
                for z in 0..nz {
                    let plane_start = z * plane;
                    for y in 0..ny {
                        pixels.push(self.occupancy[plane_start + y * nx + coordinate]);
                    }
                }
            }
        }
        Ok(SliceImage {
            axis,
            coordinate: coordinate as u32,
            width,
            height,
            pixels,
        })
    }

    fn allocate_revision(&mut self) -> u64 {
        let revision = self.next_revision;
        self.next_revision = self.next_revision.saturating_add(1);
        revision
    }

    fn apply_transaction_undo(&mut self, transaction: &Transaction) {
        let mut shared_occupancy = self.shared_occupancy.write();
        match &transaction.changes {
            TransactionChanges::Voxels { indices, previous } => {
                for (&index, &old_value) in indices.iter().zip(previous.iter()) {
                    let offset = index as usize;
                    self.occupancy[offset] = old_value;
                    shared_occupancy.set(offset, self.visible_labels.contains(old_value));
                    self.label_counts[usize::from(transaction.value)] -= 1;
                    self.label_counts[usize::from(old_value)] += 1;
                    if transaction.value != 0 && old_value == 0 {
                        self.occupied_count -= 1;
                    } else if transaction.value == 0 && old_value != 0 {
                        self.occupied_count += 1;
                    }
                }
            }
            TransactionChanges::Spans(spans) => {
                let mut count = 0_u64;
                for span in spans {
                    let start = span.start as usize;
                    let end = start + span.len as usize;
                    self.occupancy[start..end].fill(0);
                    shared_occupancy.fill(start, end, false);
                    count += u64::from(span.len);
                }
                self.label_counts[usize::from(transaction.value)] -= count;
                self.label_counts[0] += count;
                self.occupied_count -= count;
            }
        }
    }

    fn apply_transaction_redo(&mut self, transaction: &Transaction) {
        let mut shared_occupancy = self.shared_occupancy.write();
        let new_visible = self.visible_labels.contains(transaction.value);
        match &transaction.changes {
            TransactionChanges::Voxels { indices, previous } => {
                for (&index, &old_value) in indices.iter().zip(previous.iter()) {
                    let offset = index as usize;
                    self.occupancy[offset] = transaction.value;
                    shared_occupancy.set(offset, new_visible);
                    self.label_counts[usize::from(old_value)] -= 1;
                    self.label_counts[usize::from(transaction.value)] += 1;
                    if old_value == 0 && transaction.value != 0 {
                        self.occupied_count += 1;
                    } else if old_value != 0 && transaction.value == 0 {
                        self.occupied_count -= 1;
                    }
                }
            }
            TransactionChanges::Spans(spans) => {
                let mut count = 0_u64;
                for span in spans {
                    let start = span.start as usize;
                    let end = start + span.len as usize;
                    self.occupancy[start..end].fill(transaction.value);
                    shared_occupancy.fill(start, end, new_visible);
                    count += u64::from(span.len);
                }
                self.label_counts[0] -= count;
                self.label_counts[usize::from(transaction.value)] += count;
                self.occupied_count += count;
            }
        }
    }

    fn trim_history(&mut self) {
        while self.undo.len() > HISTORY_TRANSACTIONS || self.history_bytes > HISTORY_BYTES {
            let removed = self.undo.remove(0);
            self.history_bytes -= removed.bytes();
        }
    }
}

fn pack_visible_word(chunk: &[u8], lut: &[u8; 256]) -> u64 {
    let mut bits = 0_u64;
    let mut group_offset = 0_usize;
    let mut groups = chunk.chunks_exact(8);
    for group in &mut groups {
        if u64::from_ne_bytes(group.try_into().expect("8-byte slice")) != 0 {
            let mut byte_bits = 0_u64;
            for (bit, &value) in group.iter().enumerate() {
                byte_bits |= u64::from(lut[usize::from(value)]) << bit;
            }
            bits |= byte_bits << group_offset;
        }
        group_offset += 8;
    }
    for (bit, &value) in groups.remainder().iter().enumerate() {
        bits |= u64::from(lut[usize::from(value)]) << (group_offset + bit);
    }
    bits
}

pub(crate) fn compute_leak_distance(
    occupancy: &[u8],
    dimensions: [u32; 3],
    spacing: &[f64; 3],
    visible_labels: LabelMask,
    cancel: &CancellationToken,
) -> Result<LeakDistanceField> {
    let solid = VoxelBitSet::from_occupancy_visible(occupancy, visible_labels)?;
    compute_leak_distance_from_bitset(&solid, dimensions, spacing, cancel)
}

pub(crate) fn compute_leak_distance_from_bitset(
    solid: &VoxelBitSet,
    dimensions: [u32; 3],
    spacing: &[f64; 3],
    cancel: &CancellationToken,
) -> Result<LeakDistanceField> {
    let dimensions = dimensions.map(|axis| axis as usize);
    propagate_leak_distance_bitset(
        solid,
        dimensions,
        spacing,
        LEAK_DISTANCE_QUEUE_BYTES / size_of::<u32>(),
        cancel,
    )
}

#[derive(Debug)]
pub(crate) struct VoxelBitSet {
    len: usize,
    words: Vec<u64>,
}

impl VoxelBitSet {
    fn zeroed(len: usize) -> Result<Self> {
        let word_count = len.div_ceil(u64::BITS as usize);
        let bytes = word_count
            .checked_mul(size_of::<u64>())
            .ok_or(AppError::Allocation { bytes: usize::MAX })?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(word_count)
            .map_err(|_| AppError::Allocation { bytes })?;
        words.resize(word_count, 0);
        Ok(Self { len, words })
    }

    fn from_occupancy_visible(occupancy: &[u8], visible_labels: LabelMask) -> Result<Self> {
        let mut bitset = Self::zeroed(occupancy.len())?;
        let lut = visible_labels.to_bool_lut();
        for (word_index, word) in bitset.words.iter_mut().enumerate() {
            let start = word_index * 64;
            let end = (start + 64).min(occupancy.len());
            *word = pack_visible_word(&occupancy[start..end], &lut);
        }
        Ok(bitset)
    }

    fn try_clone(&self) -> Result<Self> {
        let bytes = self
            .words
            .len()
            .checked_mul(size_of::<u64>())
            .ok_or(AppError::Allocation { bytes: usize::MAX })?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(self.words.len())
            .map_err(|_| AppError::Allocation { bytes })?;
        words.extend_from_slice(&self.words);
        Ok(Self {
            len: self.len,
            words,
        })
    }

    #[inline]
    fn contains(&self, index: usize) -> bool {
        debug_assert!(index < self.len);
        let word = index / u64::BITS as usize;
        let bit = index % u64::BITS as usize;
        self.words[word] & (1_u64 << bit) != 0
    }

    fn insert(&mut self, index: usize) {
        self.set(index, true);
    }

    fn set(&mut self, index: usize, occupied: bool) {
        debug_assert!(index < self.len);
        let word = index / u64::BITS as usize;
        let bit = index % u64::BITS as usize;
        let bit = 1_u64 << bit;
        if occupied {
            self.words[word] |= bit;
        } else {
            self.words[word] &= !bit;
        }
    }

    fn fill(&mut self, start: usize, end: usize, occupied: bool) {
        debug_assert!(start <= end && end <= self.len);
        if start == end {
            return;
        }
        let first_word = start / u64::BITS as usize;
        let last_word = (end - 1) / u64::BITS as usize;
        let first_bit = start % u64::BITS as usize;
        let last_bit = end % u64::BITS as usize;
        if first_word == last_word {
            let end_mask = if last_bit == 0 {
                u64::MAX
            } else {
                (1_u64 << last_bit) - 1
            };
            let mask = end_mask & (u64::MAX << first_bit);
            if occupied {
                self.words[first_word] |= mask;
            } else {
                self.words[first_word] &= !mask;
            }
            return;
        }

        let first_mask = u64::MAX << first_bit;
        if occupied {
            self.words[first_word] |= first_mask;
        } else {
            self.words[first_word] &= !first_mask;
        }
        if first_word + 1 < last_word {
            self.words[first_word + 1..last_word].fill(if occupied { u64::MAX } else { 0 });
        }
        let last_mask = if last_bit == 0 {
            u64::MAX
        } else {
            (1_u64 << last_bit) - 1
        };
        if occupied {
            self.words[last_word] |= last_mask;
        } else {
            self.words[last_word] &= !last_mask;
        }
    }
}

fn classify_exterior_empty(
    occupancy: &[u8],
    dimensions: [usize; 3],
    visible_labels: LabelMask,
    cancel: &CancellationToken,
) -> Result<VoxelBitSet> {
    let [nx, ny, nz] = dimensions;
    let plane = nx
        .checked_mul(ny)
        .ok_or(AppError::Allocation { bytes: usize::MAX })?;
    let mut exterior = VoxelBitSet::zeroed(occupancy.len())?;
    let mut stack = Vec::new();

    for z in 0..nz {
        cancel.check()?;
        for y in 0..ny {
            if y.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            let row = z * plane + y * nx;
            flood_exterior_seed(
                row,
                occupancy,
                dimensions,
                visible_labels,
                &mut exterior,
                &mut stack,
                cancel,
            )?;
            if nx > 1 {
                flood_exterior_seed(
                    row + nx - 1,
                    occupancy,
                    dimensions,
                    visible_labels,
                    &mut exterior,
                    &mut stack,
                    cancel,
                )?;
            }
        }
    }
    for z in 0..nz {
        cancel.check()?;
        let plane_start = z * plane;
        for x in 0..nx {
            if x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            flood_exterior_seed(
                plane_start + x,
                occupancy,
                dimensions,
                visible_labels,
                &mut exterior,
                &mut stack,
                cancel,
            )?;
            if ny > 1 {
                flood_exterior_seed(
                    plane_start + (ny - 1) * nx + x,
                    occupancy,
                    dimensions,
                    visible_labels,
                    &mut exterior,
                    &mut stack,
                    cancel,
                )?;
            }
        }
    }
    for y in 0..ny {
        cancel.check()?;
        let row = y * nx;
        for x in 0..nx {
            if x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            flood_exterior_seed(
                row + x,
                occupancy,
                dimensions,
                visible_labels,
                &mut exterior,
                &mut stack,
                cancel,
            )?;
            if nz > 1 {
                flood_exterior_seed(
                    (nz - 1) * plane + row + x,
                    occupancy,
                    dimensions,
                    visible_labels,
                    &mut exterior,
                    &mut stack,
                    cancel,
                )?;
            }
        }
    }

    Ok(exterior)
}

#[cfg(test)]
fn propagate_leak_distance(
    occupancy: &[u8],
    dimensions: [usize; 3],
    spacing: &[f64; 3],
    visible_labels: LabelMask,
    cancel: &CancellationToken,
) -> Result<LeakDistanceField> {
    let solid = VoxelBitSet::from_occupancy_visible(occupancy, visible_labels)?;
    propagate_leak_distance_bitset(
        &solid,
        dimensions,
        spacing,
        LEAK_DISTANCE_QUEUE_BYTES / size_of::<u32>(),
        cancel,
    )
}

#[cfg(test)]
fn propagate_leak_distance_with_queue_limit(
    occupancy: &[u8],
    dimensions: [usize; 3],
    spacing: &[f64; 3],
    visible_labels: LabelMask,
    maximum_queued: usize,
    cancel: &CancellationToken,
) -> Result<LeakDistanceField> {
    let solid = VoxelBitSet::from_occupancy_visible(occupancy, visible_labels)?;
    propagate_leak_distance_bitset(&solid, dimensions, spacing, maximum_queued, cancel)
}

fn propagate_leak_distance_bitset(
    solid: &VoxelBitSet,
    dimensions: [usize; 3],
    spacing: &[f64; 3],
    maximum_queued: usize,
    cancel: &CancellationToken,
) -> Result<LeakDistanceField> {
    let distance_scale = leak_distance_scale(dimensions, spacing);
    let axis_steps = spacing.map(|step| {
        (step / distance_scale)
            .round()
            .clamp(1.0, f64::from(MAX_LEAK_DISTANCE_STEPS)) as u16
    });
    let voxel_count = solid.len;
    let distance_bytes = voxel_count
        .checked_mul(size_of::<u16>())
        .ok_or(AppError::Allocation { bytes: usize::MAX })?;
    let mut steps = Vec::new();
    steps
        .try_reserve_exact(voxel_count)
        .map_err(|_| AppError::Allocation {
            bytes: distance_bytes,
        })?;
    steps.resize(voxel_count, SEALED_LEAK_DISTANCE);

    let [nx, ny, _] = dimensions;
    let plane = nx
        .checked_mul(ny)
        .ok_or(AppError::Allocation { bytes: usize::MAX })?;

    let isotropic = axis_steps[0] == axis_steps[1] && axis_steps[1] == axis_steps[2];
    let degraded = if isotropic {
        if dimensions[2] >= 4
            && dimensions[0] <= u16::MAX as usize
            && dimensions[1] <= u16::MAX as usize
            && voxel_count >= 32_768
            && maximum_queued >= 65_536
        {
            propagate_isotropic_bfs_parallel_z(
                solid,
                dimensions,
                plane,
                axis_steps[0],
                maximum_queued,
                &mut steps,
                cancel,
            )?
        } else {
            propagate_isotropic_bfs(
                solid,
                dimensions,
                plane,
                axis_steps[0],
                maximum_queued,
                &mut steps,
                cancel,
            )?
        }
    } else {
        propagate_anisotropic_dijkstra(
            solid,
            dimensions,
            plane,
            axis_steps,
            maximum_queued,
            &mut steps,
            cancel,
        )?
    };

    if degraded {
        let exterior = classify_exterior_empty_bitset(solid, dimensions, cancel)?;
        for (index, step) in steps.iter_mut().enumerate() {
            if index.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            if *step == SEALED_LEAK_DISTANCE && exterior.contains(index) {
                *step = MAX_LEAK_DISTANCE_STEPS;
            }
        }
    }

    Ok(LeakDistanceField {
        steps,
        distance_scale,
        degraded,
    })
}

fn push_packed_frontier(
    frontier: &mut Vec<u32>,
    value: u32,
    queued: &mut usize,
    maximum_queued: usize,
) -> Result<bool> {
    if *queued == maximum_queued {
        return Ok(false);
    }
    if frontier.len() == frontier.capacity() {
        let additional = (64 * 1024).min((maximum_queued - *queued).max(1));
        frontier
            .try_reserve(additional)
            .map_err(|_| AppError::Allocation {
                bytes: (*queued + additional) * size_of::<u32>(),
            })?;
    }
    frontier.push(value);
    *queued += 1;
    Ok(true)
}

fn propagate_isotropic_bfs_parallel_z(
    solid: &VoxelBitSet,
    dimensions: [usize; 3],
    plane: usize,
    step: u16,
    maximum_queued: usize,
    steps: &mut [u16],
    cancel: &CancellationToken,
) -> Result<bool> {
    let [nx, ny, nz] = dimensions;
    let mut current_by_z: Vec<Vec<u32>> = vec![Vec::new(); nz];
    let mut next_by_z: Vec<Vec<u32>> = vec![Vec::new(); nz];

    let degraded = AtomicBool::new(false);
    let initial_queued = AtomicUsize::new(0);

    // Seed all six boundary faces in parallel across z-planes.
    let seed_result: Result<()> = steps
        .par_chunks_mut(plane)
        .zip(current_by_z.par_iter_mut())
        .enumerate()
        .try_for_each(|(z, (steps_z, frontier))| {
            cancel.check()?;
            if degraded.load(Ordering::Relaxed) {
                return Ok(());
            }
            let z_base = z * plane;
            let is_z_boundary = z == 0 || z + 1 == nz;
            let mut local_added = 0_usize;

            let mut seed_cell = |x: usize, y: usize| -> Result<bool> {
                let idx = y * nx + x;
                if steps_z[idx] != SEALED_LEAK_DISTANCE || solid.contains(z_base + idx) {
                    return Ok(true);
                }
                steps_z[idx] = 0;
                if frontier.len() == frontier.capacity() {
                    let add = frontier.capacity().clamp(256, 16_384);
                    frontier
                        .try_reserve(add)
                        .map_err(|_| AppError::Allocation {
                            bytes: (frontier.len() + add) * size_of::<u32>(),
                        })?;
                }
                frontier.push((x as u32) | ((y as u32) << 16));
                local_added += 1;
                if local_added.is_multiple_of(4_096) {
                    let total = initial_queued.fetch_add(4_096, Ordering::Relaxed) + 4_096;
                    if total > maximum_queued {
                        degraded.store(true, Ordering::Relaxed);
                        return Ok(false);
                    }
                }
                Ok(true)
            };

            if is_z_boundary {
                for y in 0..ny {
                    if y.is_multiple_of(64) {
                        cancel.check()?;
                    }
                    for x in 0..nx {
                        if !seed_cell(x, y)? {
                            return Ok(());
                        }
                    }
                }
            } else {
                for x in 0..nx {
                    if !seed_cell(x, 0)? {
                        return Ok(());
                    }
                    if ny > 1 && !seed_cell(x, ny - 1)? {
                        return Ok(());
                    }
                }
                for y in 1..ny.saturating_sub(1) {
                    if !seed_cell(0, y)? {
                        return Ok(());
                    }
                    if nx > 1 && !seed_cell(nx - 1, y)? {
                        return Ok(());
                    }
                }
            }
            let rem = local_added % 4_096;
            if rem != 0 {
                let total = initial_queued.fetch_add(rem, Ordering::Relaxed) + rem;
                if total > maximum_queued {
                    degraded.store(true, Ordering::Relaxed);
                }
            }
            Ok(())
        });
    seed_result?;
    if degraded.load(Ordering::Relaxed) {
        return Ok(true);
    }

    let mut level = 0_u16;
    while current_by_z.iter().any(|plane_vec| !plane_vec.is_empty()) {
        cancel.check()?;
        let next_level = level.saturating_add(step).min(MAX_LEAK_DISTANCE_STEPS);
        let wave_queued = AtomicUsize::new(0);
        let current_ref = &current_by_z;

        let wave_result: Result<()> = steps
            .par_chunks_mut(plane)
            .zip(next_by_z.par_iter_mut())
            .enumerate()
            .try_for_each(|(z, (steps_z, next_z))| {
                next_z.clear();
                let cur_0 = &current_ref[z];
                let cur_m: &[u32] = if z > 0 { &current_ref[z - 1] } else { &[] };
                let cur_p: &[u32] = if z + 1 < nz { &current_ref[z + 1] } else { &[] };
                if cur_0.is_empty() && cur_m.is_empty() && cur_p.is_empty() {
                    if next_z.capacity() > 0 {
                        *next_z = Vec::new();
                    }
                    return Ok(());
                }
                if degraded.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let z_base = z * plane;
                let mut local_added = 0_usize;

                macro_rules! try_visit {
                    ($idx:expr, $packed:expr) => {
                        let idx = $idx;
                        if steps_z[idx] == SEALED_LEAK_DISTANCE && !solid.contains(z_base + idx) {
                            steps_z[idx] = next_level;
                            if next_z.len() == next_z.capacity() {
                                let add = next_z.capacity().clamp(256, 16_384);
                                next_z.try_reserve(add).map_err(|_| AppError::Allocation {
                                    bytes: (next_z.len() + add) * size_of::<u32>(),
                                })?;
                            }
                            next_z.push($packed);
                            local_added += 1;
                            if local_added.is_multiple_of(4_096) {
                                let total = wave_queued.fetch_add(4_096, Ordering::Relaxed) + 4_096;
                                if total > maximum_queued {
                                    degraded.store(true, Ordering::Relaxed);
                                    return Ok(());
                                }
                            }
                        }
                    };
                }

                // Cross-plane arrivals from z - 1 and z + 1 land at the same (x, y).
                for &packed in cur_m {
                    let x = (packed & 0xffff) as usize;
                    let y = (packed >> 16) as usize;
                    try_visit!(y * nx + x, packed);
                }
                for &packed in cur_p {
                    let x = (packed & 0xffff) as usize;
                    let y = (packed >> 16) as usize;
                    try_visit!(y * nx + x, packed);
                }
                // In-plane arrivals from z expand to the 4 orthogonal neighbors.
                for (i, &packed) in cur_0.iter().enumerate() {
                    if i.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                        cancel.check()?;
                        if degraded.load(Ordering::Relaxed) {
                            return Ok(());
                        }
                    }
                    let x = (packed & 0xffff) as usize;
                    let y = (packed >> 16) as usize;
                    let idx = y * nx + x;
                    if x > 0 {
                        try_visit!(idx - 1, packed - 1);
                    }
                    if x + 1 < nx {
                        try_visit!(idx + 1, packed + 1);
                    }
                    if y > 0 {
                        try_visit!(idx - nx, packed - (1 << 16));
                    }
                    if y + 1 < ny {
                        try_visit!(idx + nx, packed + (1 << 16));
                    }
                }
                let rem = local_added % 4_096;
                if rem != 0 {
                    let total = wave_queued.fetch_add(rem, Ordering::Relaxed) + rem;
                    if total > maximum_queued {
                        degraded.store(true, Ordering::Relaxed);
                    }
                }
                Ok(())
            });
        wave_result?;
        if degraded.load(Ordering::Relaxed) {
            return Ok(true);
        }
        std::mem::swap(&mut current_by_z, &mut next_by_z);
        level = next_level;
    }

    Ok(false)
}

fn propagate_isotropic_bfs(
    solid: &VoxelBitSet,
    dimensions: [usize; 3],
    plane: usize,
    step: u16,
    maximum_queued: usize,
    steps: &mut [u16],
    cancel: &CancellationToken,
) -> Result<bool> {
    let [nx, ny, nz] = dimensions;
    let pack_coords = nx <= 1024 && ny <= 1024 && nz <= 1024;
    let mut current: Vec<u32> = Vec::new();
    let mut next: Vec<u32> = Vec::new();
    let mut queued = 0_usize;
    let mut degraded = false;

    let encode = |x: usize, y: usize, z: usize, index: usize| -> u32 {
        if pack_coords {
            (x as u32) | ((y as u32) << 10) | ((z as u32) << 20)
        } else {
            index as u32
        }
    };

    {
        let mut seed = |x: usize, y: usize, z: usize| -> Result<()> {
            let index = z * plane + y * nx + x;
            if solid.contains(index) || steps[index] != SEALED_LEAK_DISTANCE {
                return Ok(());
            }
            steps[index] = 0;
            if !push_packed_frontier(
                &mut current,
                encode(x, y, z, index),
                &mut queued,
                maximum_queued,
            )? {
                degraded = true;
            }
            Ok(())
        };

        for z in 0..nz {
            cancel.check()?;
            for y in 0..ny {
                seed(0, y, z)?;
                if nx > 1 {
                    seed(nx - 1, y, z)?;
                }
            }
        }
        for z in 0..nz {
            cancel.check()?;
            for x in 0..nx {
                seed(x, 0, z)?;
                if ny > 1 {
                    seed(x, ny - 1, z)?;
                }
            }
        }
        for y in 0..ny {
            cancel.check()?;
            for x in 0..nx {
                seed(x, y, 0)?;
                if nz > 1 {
                    seed(x, y, nz - 1)?;
                }
            }
        }
    }

    if degraded {
        return Ok(true);
    }

    let mut level = 0_u16;
    let mut processed = 0_usize;
    while !current.is_empty() {
        let next_level = level.saturating_add(step).min(MAX_LEAK_DISTANCE_STEPS);
        if pack_coords {
            for &packed in &current {
                queued -= 1;
                processed += 1;
                if processed.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                    cancel.check()?;
                }
                let x = (packed & 0x3ff) as usize;
                let y = ((packed >> 10) & 0x3ff) as usize;
                let z = (packed >> 20) as usize;
                let index = z * plane + y * nx + x;

                macro_rules! visit_packed {
                    ($nx_idx:expr, $px:expr) => {
                        let neighbor = $nx_idx;
                        if steps[neighbor] == SEALED_LEAK_DISTANCE && !solid.contains(neighbor) {
                            steps[neighbor] = next_level;
                            if !push_packed_frontier(&mut next, $px, &mut queued, maximum_queued)? {
                                degraded = true;
                                break;
                            }
                        }
                    };
                }

                if x > 0 {
                    visit_packed!(index - 1, packed - 1);
                }
                if x + 1 < nx {
                    visit_packed!(index + 1, packed + 1);
                }
                if y > 0 {
                    visit_packed!(index - nx, packed - (1 << 10));
                }
                if y + 1 < ny {
                    visit_packed!(index + nx, packed + (1 << 10));
                }
                if z > 0 {
                    visit_packed!(index - plane, packed - (1 << 20));
                }
                if z + 1 < nz {
                    visit_packed!(index + plane, packed + (1 << 20));
                }
            }
        } else {
            for &entry in &current {
                queued -= 1;
                processed += 1;
                if processed.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                    cancel.check()?;
                }
                let index = entry as usize;
                let z = index / plane;
                let within_plane = index % plane;
                let y = within_plane / nx;
                let x = within_plane % nx;

                macro_rules! visit_linear {
                    ($nx_idx:expr) => {
                        let neighbor = $nx_idx;
                        if steps[neighbor] == SEALED_LEAK_DISTANCE && !solid.contains(neighbor) {
                            steps[neighbor] = next_level;
                            if !push_packed_frontier(
                                &mut next,
                                neighbor as u32,
                                &mut queued,
                                maximum_queued,
                            )? {
                                degraded = true;
                                break;
                            }
                        }
                    };
                }

                if x > 0 {
                    visit_linear!(index - 1);
                }
                if x + 1 < nx {
                    visit_linear!(index + 1);
                }
                if y > 0 {
                    visit_linear!(index - nx);
                }
                if y + 1 < ny {
                    visit_linear!(index + nx);
                }
                if z > 0 {
                    visit_linear!(index - plane);
                }
                if z + 1 < nz {
                    visit_linear!(index + plane);
                }
            }
        }
        if degraded {
            return Ok(true);
        }
        current.clear();
        std::mem::swap(&mut current, &mut next);
        level = next_level;
    }

    Ok(false)
}

fn propagate_anisotropic_dijkstra(
    solid: &VoxelBitSet,
    dimensions: [usize; 3],
    plane: usize,
    axis_steps: [u16; 3],
    maximum_queued: usize,
    steps: &mut [u16],
    cancel: &CancellationToken,
) -> Result<bool> {
    let [nx, ny, nz] = dimensions;
    let bucket_count = usize::from(MAX_LEAK_DISTANCE_STEPS) + 1;
    let bucket_bytes = bucket_count
        .checked_mul(size_of::<Vec<u32>>())
        .ok_or(AppError::Allocation { bytes: usize::MAX })?;
    let mut buckets = Vec::new();
    buckets
        .try_reserve_exact(bucket_count)
        .map_err(|_| AppError::Allocation {
            bytes: bucket_bytes,
        })?;
    buckets.resize_with(bucket_count, Vec::new);

    let mut queued = 0_usize;
    let mut degraded = false;

    {
        let mut seed = |index: usize| -> Result<()> {
            if solid.contains(index) || steps[index] != SEALED_LEAK_DISTANCE {
                return Ok(());
            }
            steps[index] = 0;
            if queued == maximum_queued {
                degraded = true;
                return Ok(());
            }
            buckets[0]
                .try_reserve(1)
                .map_err(|_| AppError::Allocation {
                    bytes: (queued + 1) * size_of::<u32>(),
                })?;
            buckets[0].push(index as u32);
            queued += 1;
            Ok(())
        };

        for z in 0..nz {
            cancel.check()?;
            for y in 0..ny {
                let row = z * plane + y * nx;
                seed(row)?;
                if nx > 1 {
                    seed(row + nx - 1)?;
                }
            }
        }
        for z in 0..nz {
            let plane_start = z * plane;
            for x in 0..nx {
                seed(plane_start + x)?;
                if ny > 1 {
                    seed(plane_start + (ny - 1) * nx + x)?;
                }
            }
        }
        for y in 0..ny {
            let row = y * nx;
            for x in 0..nx {
                seed(row + x)?;
                if nz > 1 {
                    seed((nz - 1) * plane + row + x)?;
                }
            }
        }
    }

    if !degraded {
        for level in 0..=MAX_LEAK_DISTANCE_STEPS {
            while let Some(index) = buckets[usize::from(level)].pop() {
                queued -= 1;
                let index = index as usize;
                if steps[index] != level {
                    continue;
                }
                if index.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                    cancel.check()?;
                }
                let z = index / plane;
                let within_plane = index % plane;
                let y = within_plane / nx;
                let x = within_plane % nx;
                for (axis, neighbor) in [
                    (0, (x > 0).then_some(index.wrapping_sub(1))),
                    (0, (x + 1 < nx).then_some(index + 1)),
                    (1, (y > 0).then_some(index.wrapping_sub(nx))),
                    (1, (y + 1 < ny).then_some(index + nx)),
                    (2, (z > 0).then_some(index.wrapping_sub(plane))),
                    (2, (z + 1 < nz).then_some(index + plane)),
                ] {
                    let Some(neighbor) = neighbor else {
                        continue;
                    };
                    if solid.contains(neighbor) {
                        continue;
                    }
                    let candidate = level
                        .saturating_add(axis_steps[axis])
                        .min(MAX_LEAK_DISTANCE_STEPS);
                    if candidate >= steps[neighbor] {
                        continue;
                    }
                    steps[neighbor] = candidate;
                    if queued == maximum_queued {
                        degraded = true;
                        break;
                    }
                    let bucket = &mut buckets[usize::from(candidate)];
                    if bucket.len() == bucket.capacity() {
                        bucket.try_reserve(1).map_err(|_| AppError::Allocation {
                            bytes: (queued + 1) * size_of::<u32>(),
                        })?;
                    }
                    bucket.push(neighbor as u32);
                    queued += 1;
                }
                if degraded {
                    break;
                }
            }
            buckets[usize::from(level)] = Vec::new();
            if degraded {
                break;
            }
        }
    }

    Ok(degraded)
}

fn classify_exterior_empty_bitset(
    solid: &VoxelBitSet,
    dimensions: [usize; 3],
    cancel: &CancellationToken,
) -> Result<VoxelBitSet> {
    let [nx, ny, nz] = dimensions;
    let plane = nx
        .checked_mul(ny)
        .ok_or(AppError::Allocation { bytes: usize::MAX })?;
    let mut exterior = VoxelBitSet::zeroed(solid.len)?;
    let mut stack = Vec::new();

    for z in 0..nz {
        cancel.check()?;
        for y in 0..ny {
            if y.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            let row = z * plane + y * nx;
            flood_exterior_seed_bitset(row, solid, dimensions, &mut exterior, &mut stack, cancel)?;
            if nx > 1 {
                flood_exterior_seed_bitset(
                    row + nx - 1,
                    solid,
                    dimensions,
                    &mut exterior,
                    &mut stack,
                    cancel,
                )?;
            }
        }
    }
    for z in 0..nz {
        cancel.check()?;
        let plane_start = z * plane;
        for x in 0..nx {
            if x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            flood_exterior_seed_bitset(
                plane_start + x,
                solid,
                dimensions,
                &mut exterior,
                &mut stack,
                cancel,
            )?;
            if ny > 1 {
                flood_exterior_seed_bitset(
                    plane_start + (ny - 1) * nx + x,
                    solid,
                    dimensions,
                    &mut exterior,
                    &mut stack,
                    cancel,
                )?;
            }
        }
    }
    for y in 0..ny {
        cancel.check()?;
        let row = y * nx;
        for x in 0..nx {
            if x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            flood_exterior_seed_bitset(
                row + x,
                solid,
                dimensions,
                &mut exterior,
                &mut stack,
                cancel,
            )?;
            if nz > 1 {
                flood_exterior_seed_bitset(
                    (nz - 1) * plane + row + x,
                    solid,
                    dimensions,
                    &mut exterior,
                    &mut stack,
                    cancel,
                )?;
            }
        }
    }

    Ok(exterior)
}

fn flood_exterior_seed_bitset(
    seed: usize,
    solid: &VoxelBitSet,
    dimensions: [usize; 3],
    exterior: &mut VoxelBitSet,
    stack: &mut Vec<u32>,
    cancel: &CancellationToken,
) -> Result<()> {
    if solid.contains(seed) || exterior.contains(seed) {
        return Ok(());
    }
    push_flood_seed(stack, seed)?;
    let [nx, ny, _] = dimensions;
    let plane = nx * ny;

    let mut processed_spans = 0_usize;
    while let Some(seed) = stack.pop() {
        if processed_spans.is_multiple_of(1024) {
            cancel.check()?;
        }
        processed_spans += 1;
        let seed = seed as usize;
        if solid.contains(seed) || exterior.contains(seed) {
            continue;
        }
        let z = seed / plane;
        let within_plane = seed % plane;
        let y = within_plane / nx;
        let x = within_plane % nx;
        let row = seed - x;

        let mut first_x = x;
        while first_x > 0 {
            if first_x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            let candidate = row + first_x - 1;
            if solid.contains(candidate) || exterior.contains(candidate) {
                break;
            }
            first_x -= 1;
        }
        let mut last_x = x;
        while last_x + 1 < nx {
            if last_x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            let candidate = row + last_x + 1;
            if solid.contains(candidate) || exterior.contains(candidate) {
                break;
            }
            last_x += 1;
        }
        exterior.fill(row + first_x, row + last_x + 1, true);

        if y > 0 {
            enqueue_projected_segments_bitset(
                row - nx,
                first_x,
                last_x,
                solid,
                exterior,
                stack,
                cancel,
            )?;
        }
        if y + 1 < ny {
            enqueue_projected_segments_bitset(
                row + nx,
                first_x,
                last_x,
                solid,
                exterior,
                stack,
                cancel,
            )?;
        }
        if z > 0 {
            enqueue_projected_segments_bitset(
                row - plane,
                first_x,
                last_x,
                solid,
                exterior,
                stack,
                cancel,
            )?;
        }
        if z + 1 < dimensions[2] {
            enqueue_projected_segments_bitset(
                row + plane,
                first_x,
                last_x,
                solid,
                exterior,
                stack,
                cancel,
            )?;
        }
    }
    Ok(())
}

fn enqueue_projected_segments_bitset(
    row: usize,
    first_x: usize,
    last_x: usize,
    solid: &VoxelBitSet,
    exterior: &VoxelBitSet,
    stack: &mut Vec<u32>,
    cancel: &CancellationToken,
) -> Result<()> {
    let mut x = first_x;
    while x <= last_x {
        if x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
            cancel.check()?;
        }
        let index = row + x;
        if solid.contains(index) || exterior.contains(index) {
            x += 1;
            continue;
        }
        push_flood_seed(stack, index)?;
        x += 1;
        while x <= last_x {
            let index = row + x;
            if solid.contains(index) || exterior.contains(index) {
                break;
            }
            x += 1;
        }
    }
    Ok(())
}

fn leak_distance_scale(dimensions: [usize; 3], spacing: &[f64; 3]) -> f64 {
    let diagonal = dimensions
        .into_iter()
        .zip(*spacing)
        .fold(0.0_f64, |length, (dimension, step)| {
            length.hypot(dimension as f64 * step)
        });
    (LEAK_DISTANCE_DIAGONALS * diagonal / f64::from(MAX_LEAK_DISTANCE_STEPS)).max(f64::MIN_POSITIVE)
}

fn flood_exterior_seed(
    seed: usize,
    occupancy: &[u8],
    dimensions: [usize; 3],
    visible_labels: LabelMask,
    exterior: &mut VoxelBitSet,
    stack: &mut Vec<u32>,
    cancel: &CancellationToken,
) -> Result<()> {
    if visible_labels.contains(occupancy[seed]) || exterior.contains(seed) {
        return Ok(());
    }
    push_flood_seed(stack, seed)?;
    let [nx, ny, _] = dimensions;
    let plane = nx * ny;

    let mut processed_spans = 0_usize;
    while let Some(seed) = stack.pop() {
        if processed_spans.is_multiple_of(1024) {
            cancel.check()?;
        }
        processed_spans += 1;
        let seed = seed as usize;
        if visible_labels.contains(occupancy[seed]) || exterior.contains(seed) {
            continue;
        }
        let z = seed / plane;
        let within_plane = seed % plane;
        let y = within_plane / nx;
        let x = within_plane % nx;
        let row = seed - x;

        let mut first_x = x;
        while first_x > 0 {
            if first_x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            let candidate = row + first_x - 1;
            if visible_labels.contains(occupancy[candidate]) || exterior.contains(candidate) {
                break;
            }
            first_x -= 1;
        }
        let mut last_x = x;
        while last_x + 1 < nx {
            if last_x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            let candidate = row + last_x + 1;
            if visible_labels.contains(occupancy[candidate]) || exterior.contains(candidate) {
                break;
            }
            last_x += 1;
        }
        for index in row + first_x..=row + last_x {
            if index.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
                cancel.check()?;
            }
            exterior.insert(index);
        }

        if y > 0 {
            enqueue_projected_segments(
                row - nx,
                first_x,
                last_x,
                occupancy,
                visible_labels,
                exterior,
                stack,
                cancel,
            )?;
        }
        if y + 1 < ny {
            enqueue_projected_segments(
                row + nx,
                first_x,
                last_x,
                occupancy,
                visible_labels,
                exterior,
                stack,
                cancel,
            )?;
        }
        if z > 0 {
            enqueue_projected_segments(
                row - plane,
                first_x,
                last_x,
                occupancy,
                visible_labels,
                exterior,
                stack,
                cancel,
            )?;
        }
        if z + 1 < dimensions[2] {
            enqueue_projected_segments(
                row + plane,
                first_x,
                last_x,
                occupancy,
                visible_labels,
                exterior,
                stack,
                cancel,
            )?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enqueue_projected_segments(
    row: usize,
    first_x: usize,
    last_x: usize,
    occupancy: &[u8],
    visible_labels: LabelMask,
    exterior: &VoxelBitSet,
    stack: &mut Vec<u32>,
    cancel: &CancellationToken,
) -> Result<()> {
    let mut x = first_x;
    while x <= last_x {
        if x.is_multiple_of(CANCELLATION_CHECK_INTERVAL) {
            cancel.check()?;
        }
        let index = row + x;
        if visible_labels.contains(occupancy[index]) || exterior.contains(index) {
            x += 1;
            continue;
        }
        push_flood_seed(stack, index)?;
        x += 1;
        while x <= last_x {
            let index = row + x;
            if visible_labels.contains(occupancy[index]) || exterior.contains(index) {
                break;
            }
            x += 1;
        }
    }
    Ok(())
}

fn push_flood_seed(stack: &mut Vec<u32>, index: usize) -> Result<()> {
    let maximum_seeds = EXTERIOR_STACK_BYTES / size_of::<u32>();
    if stack.len() == maximum_seeds {
        return Err(AppError::Allocation {
            bytes: EXTERIOR_STACK_BYTES + size_of::<u32>(),
        });
    }
    if stack.len() == stack.capacity() {
        const RESERVE_BLOCK: usize = 64 * 1024;
        let additional = RESERVE_BLOCK.min(maximum_seeds - stack.len());
        stack
            .try_reserve(additional)
            .map_err(|_| AppError::Allocation {
                bytes: (stack.len() + additional) * size_of::<u32>(),
            })?;
    }
    stack.push(index as u32);
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SliceImage {
    pub axis: SliceAxis,
    pub coordinate: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

#[must_use]
pub fn linear_index(dimensions: [u32; 3], voxel: [u32; 3]) -> Option<u32> {
    if voxel
        .iter()
        .zip(dimensions)
        .any(|(&coordinate, dimension)| coordinate >= dimension)
    {
        return None;
    }
    let index = u64::from(voxel[0])
        + u64::from(dimensions[0])
            * (u64::from(voxel[1]) + u64::from(dimensions[1]) * u64::from(voxel[2]));
    u32::try_from(index).ok()
}

#[must_use]
pub fn transform_point(matrix: Matrix4, point: [f64; 3]) -> [f64; 3] {
    let input = [point[0], point[1], point[2], 1.0];
    let mut output = [0.0; 4];
    for row in 0..4 {
        output[row] = (0..4)
            .map(|column| matrix[row][column] * input[column])
            .sum();
    }
    let divisor = if output[3].abs() > f64::EPSILON {
        output[3]
    } else {
        1.0
    };
    [
        output[0] / divisor,
        output[1] / divisor,
        output[2] / divisor,
    ]
}

#[must_use]
pub fn transform_vector(matrix: Matrix4, vector: [f64; 3]) -> [f64; 3] {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    ]
}

fn vector_length(vector: [f64; 3]) -> f64 {
    vector
        .into_iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
}

fn invert_matrix(matrix: Matrix4) -> Option<Matrix4> {
    let mut augmented = [[0.0; 8]; 4];
    for row in 0..4 {
        for column in 0..4 {
            augmented[row][column] = matrix[row][column];
        }
        augmented[row][row + 4] = 1.0;
    }
    for pivot in 0..4 {
        let best = (pivot..4).max_by(|&a, &b| {
            augmented[a][pivot]
                .abs()
                .total_cmp(&augmented[b][pivot].abs())
        })?;
        if augmented[best][pivot].abs() <= f64::EPSILON {
            return None;
        }
        augmented.swap(pivot, best);
        let divisor = augmented[pivot][pivot];
        for value in &mut augmented[pivot] {
            *value /= divisor;
        }
        let pivot_row = augmented[pivot];
        for (row_index, row_values) in augmented.iter_mut().enumerate() {
            if row_index == pivot {
                continue;
            }
            let factor = row_values[pivot];
            for (value, pivot_value) in row_values.iter_mut().zip(pivot_row) {
                *value -= factor * pivot_value;
            }
        }
    }
    let mut inverse = [[0.0; 4]; 4];
    for row in 0..4 {
        inverse[row].copy_from_slice(&augmented[row][4..]);
    }
    inverse
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_layout_is_x_then_y_then_z() {
        assert_eq!(linear_index([4, 3, 2], [0, 0, 0]), Some(0));
        assert_eq!(linear_index([4, 3, 2], [3, 0, 0]), Some(3));
        assert_eq!(linear_index([4, 3, 2], [0, 1, 0]), Some(4));
        assert_eq!(linear_index([4, 3, 2], [0, 0, 1]), Some(12));
        assert_eq!(linear_index([4, 3, 2], [4, 0, 0]), None);
    }

    #[test]
    fn packed_voxel_fill_handles_partial_and_complete_words() {
        let mut mask = VoxelBitSet::zeroed(130).unwrap();
        mask.fill(3, 129, true);
        for index in 0..130 {
            assert_eq!(
                mask.contains(index),
                (3..129).contains(&index),
                "unexpected bit at {index}"
            );
        }

        mask.fill(63, 66, false);
        for index in 0..130 {
            assert_eq!(
                mask.contains(index),
                (3..129).contains(&index) && !(63..66).contains(&index),
                "unexpected bit after clearing {index}"
            );
        }
    }

    #[test]
    fn affine_round_trip_preserves_oblique_points() {
        let geometry = VolumeGeometry::new(
            [2, 2, 2],
            [
                [0.0, -2.0, 0.2, 11.0],
                [1.5, 0.0, 0.1, -7.0],
                [0.0, 0.0, 3.0, 4.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            SpatialUnits::Millimeter,
        )
        .unwrap();
        let point = [0.25, 1.5, -0.5];
        let recovered = geometry.world_point_to_index(geometry.index_point_to_world(point));
        for axis in 0..3 {
            assert!((recovered[axis] - point[axis]).abs() < 1.0e-10);
        }
    }

    #[test]
    fn cavity_fill_history_cost_tracks_runs_instead_of_voxels() {
        let changes = TransactionChanges::Spans(vec![IndexSpan {
            start: 7,
            len: 50_000_000,
        }]);

        assert_eq!(changes.voxel_count(), 50_000_000);
        assert_eq!(changes.bytes(), size_of::<IndexSpan>());
        assert!(changes.bytes() < HISTORY_BYTES);
    }

    #[test]
    fn scanline_exterior_matches_naive_six_connected_floods() {
        let dimensions = [5, 4, 3];
        let voxel_count = dimensions.into_iter().product();
        let mut random = 0x5eed_u64;

        for _ in 0..64 {
            let mut occupancy = Vec::with_capacity(voxel_count);
            for _ in 0..voxel_count {
                random = random
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                occupancy.push(u8::from(random >> 61 < 3));
            }

            let actual = classify_exterior_empty(
                &occupancy,
                dimensions,
                LabelMask::ALL_NONZERO,
                &CancellationToken::default(),
            )
            .unwrap();
            let expected = naive_exterior(&occupancy, dimensions);
            for (index, &is_exterior) in expected.iter().enumerate() {
                assert_eq!(
                    actual.contains(index),
                    is_exterior,
                    "classification differed at index {index}"
                );
            }
        }
    }

    #[test]
    fn leak_distance_reaches_around_bends_but_not_into_sealed_space() {
        let dimensions = [7, 7, 7];
        let mut occupancy = vec![1; dimensions.into_iter().product()];
        let index =
            |voxel: [usize; 3]| voxel[0] + dimensions[0] * (voxel[1] + dimensions[1] * voxel[2]);
        for voxel in [[0, 3, 3], [1, 3, 3], [2, 3, 3], [2, 2, 3], [2, 2, 2]] {
            occupancy[index(voxel)] = 0;
        }
        occupancy[index([5, 5, 5])] = 0;
        let field = propagate_leak_distance(
            &occupancy,
            dimensions,
            &[1.0; 3],
            LabelMask::ALL_NONZERO,
            &CancellationToken::default(),
        )
        .unwrap();

        assert_eq!(field.steps()[index([0, 3, 3])], 0);
        assert!(field.steps()[index([2, 2, 2])] > 0);
        assert!(field.steps()[index([2, 2, 2])] < MAX_LEAK_DISTANCE_STEPS);
        assert_eq!(field.steps()[index([5, 5, 5])], SEALED_LEAK_DISTANCE);
        assert!(field.distance_scale().is_finite());
        assert!(field.distance_scale() > 0.0);
        assert!(!field.degraded());
    }

    #[test]
    fn leak_distance_respects_affine_axis_spacing() {
        let dimensions = [5, 5, 5];
        let mut occupancy = vec![1; dimensions.into_iter().product()];
        let index =
            |voxel: [usize; 3]| voxel[0] + dimensions[0] * (voxel[1] + dimensions[1] * voxel[2]);
        for voxel in [
            [0, 1, 2],
            [1, 1, 2],
            [2, 1, 2],
            [3, 0, 2],
            [3, 1, 2],
            [3, 2, 2],
        ] {
            occupancy[index(voxel)] = 0;
        }
        let field = propagate_leak_distance(
            &occupancy,
            dimensions,
            &[4.0, 1.0, 1.0],
            LabelMask::ALL_NONZERO,
            &CancellationToken::default(),
        )
        .unwrap();

        assert!(field.steps()[index([3, 2, 2])] < field.steps()[index([2, 1, 2])]);
    }

    #[test]
    fn leak_distance_connectivity_matches_naive_six_connected_floods() {
        let dimensions = [5, 4, 3];
        let voxel_count = dimensions.into_iter().product();
        let mut random = 0x1ea5_d157_u64;

        for _ in 0..64 {
            let mut occupancy = Vec::with_capacity(voxel_count);
            for _ in 0..voxel_count {
                random = random
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                occupancy.push(u8::from(random >> 61 < 3));
            }
            let field = propagate_leak_distance(
                &occupancy,
                dimensions,
                &[1.0, 2.0, 3.0],
                LabelMask::ALL_NONZERO,
                &CancellationToken::default(),
            )
            .unwrap();
            let expected = naive_exterior(&occupancy, dimensions);

            for (index, &is_exterior) in expected.iter().enumerate() {
                assert_eq!(
                    field.steps()[index] != SEALED_LEAK_DISTANCE,
                    is_exterior,
                    "connectivity differed at index {index}"
                );
            }
        }
    }

    #[test]
    fn degraded_leak_distance_keeps_exterior_connectivity_exact() {
        let dimensions = [7, 7, 7];
        let mut occupancy = vec![1; dimensions.into_iter().product()];
        let index =
            |voxel: [usize; 3]| voxel[0] + dimensions[0] * (voxel[1] + dimensions[1] * voxel[2]);
        for voxel in [[0, 3, 3], [1, 3, 3], [2, 3, 3], [2, 2, 3], [2, 2, 2]] {
            occupancy[index(voxel)] = 0;
        }
        occupancy[index([5, 5, 5])] = 0;

        let field = propagate_leak_distance_with_queue_limit(
            &occupancy,
            dimensions,
            &[1.0; 3],
            LabelMask::ALL_NONZERO,
            0,
            &CancellationToken::default(),
        )
        .unwrap();

        assert!(field.degraded());
        assert_eq!(field.steps()[index([0, 3, 3])], 0);
        assert_eq!(field.steps()[index([2, 2, 2])], MAX_LEAK_DISTANCE_STEPS);
        assert_eq!(field.steps()[index([5, 5, 5])], SEALED_LEAK_DISTANCE);
    }

    #[test]
    fn parallel_z_isotropic_bfs_matches_serial_bfs_bit_for_bit() {
        let dimensions = [32, 32, 32];
        let voxel_count: usize = dimensions.into_iter().product();
        let mut random = 0x9e37_79b9_u64;
        let mut occupancy = Vec::with_capacity(voxel_count);
        for _ in 0..voxel_count {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            occupancy.push(u8::from(random >> 61 < 3));
        }
        let solid =
            VoxelBitSet::from_occupancy_visible(&occupancy, LabelMask::ALL_NONZERO).unwrap();
        let cancel = CancellationToken::default();
        let mut serial_steps = vec![SEALED_LEAK_DISTANCE; voxel_count];
        let mut parallel_steps = vec![SEALED_LEAK_DISTANCE; voxel_count];
        let plane = dimensions[0] * dimensions[1];
        let max_q = LEAK_DISTANCE_QUEUE_BYTES / size_of::<u32>();
        let serial_degraded = propagate_isotropic_bfs(
            &solid,
            dimensions,
            plane,
            10,
            max_q,
            &mut serial_steps,
            &cancel,
        )
        .unwrap();
        let parallel_degraded = propagate_isotropic_bfs_parallel_z(
            &solid,
            dimensions,
            plane,
            10,
            max_q,
            &mut parallel_steps,
            &cancel,
        )
        .unwrap();
        assert!(!serial_degraded);
        assert!(!parallel_degraded);
        assert_eq!(parallel_steps, serial_steps);
    }

    fn naive_exterior(occupancy: &[u8], dimensions: [usize; 3]) -> Vec<bool> {
        let [nx, ny, nz] = dimensions;
        let plane = nx * ny;
        let mut exterior = vec![false; occupancy.len()];
        let mut queue = std::collections::VecDeque::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x != 0 && x + 1 != nx && y != 0 && y + 1 != ny && z != 0 && z + 1 != nz {
                        continue;
                    }
                    let index = z * plane + y * nx + x;
                    if occupancy[index] == 0 && !exterior[index] {
                        exterior[index] = true;
                        queue.push_back(index);
                    }
                }
            }
        }
        while let Some(index) = queue.pop_front() {
            let z = index / plane;
            let within_plane = index % plane;
            let y = within_plane / nx;
            let x = within_plane % nx;
            for neighbor in [
                x.checked_sub(1).map(|_| index - 1),
                (x + 1 < nx).then_some(index + 1),
                y.checked_sub(1).map(|_| index - nx),
                (y + 1 < ny).then_some(index + nx),
                z.checked_sub(1).map(|_| index - plane),
                (z + 1 < nz).then_some(index + plane),
            ]
            .into_iter()
            .flatten()
            {
                if occupancy[neighbor] == 0 && !exterior[neighbor] {
                    exterior[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
        exterior
    }
}
