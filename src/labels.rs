use std::collections::BTreeMap;

use crate::{AppError, Result};

/// A 256-bit mask over label IDs `1..=255`. Bit `0` (empty space) is always clear.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LabelMask([u64; 4]);

impl LabelMask {
    pub const EMPTY: Self = Self([0; 4]);
    pub const ALL_NONZERO: Self = Self([!1_u64, u64::MAX, u64::MAX, u64::MAX]);

    #[must_use]
    pub const fn single(id: u8) -> Self {
        let mut mask = Self::EMPTY;
        if id != 0 {
            mask.0[(id >> 6) as usize] |= 1_u64 << (id & 63);
        }
        mask
    }

    #[must_use]
    pub const fn contains(self, id: u8) -> bool {
        if id == 0 {
            return false;
        }
        (self.0[(id >> 6) as usize] & (1_u64 << (id & 63))) != 0
    }

    pub const fn insert(&mut self, id: u8) {
        if id != 0 {
            self.0[(id >> 6) as usize] |= 1_u64 << (id & 63);
        }
    }

    pub const fn remove(&mut self, id: u8) {
        if id != 0 {
            self.0[(id >> 6) as usize] &= !(1_u64 << (id & 63));
        }
    }

    pub const fn set(&mut self, id: u8, present: bool) {
        if present {
            self.insert(id);
        } else {
            self.remove(id);
        }
    }

    #[must_use]
    pub const fn symmetric_difference(self, other: Self) -> Self {
        Self([
            (self.0[0] ^ other.0[0]) & !1_u64,
            self.0[1] ^ other.0[1],
            self.0[2] ^ other.0[2],
            self.0[3] ^ other.0[3],
        ])
    }

    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self([
            (self.0[0] & other.0[0]) & !1_u64,
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
        ])
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self([
            (self.0[0] | other.0[0]) & !1_u64,
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        !self.intersection(other).is_empty()
    }

    #[must_use]
    pub const fn is_subset_of(self, other: Self) -> bool {
        ((self.0[0] & !other.0[0]) & !1_u64) == 0
            && (self.0[1] & !other.0[1]) == 0
            && (self.0[2] & !other.0[2]) == 0
            && (self.0[3] & !other.0[3]) == 0
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0
    }

    /// Maps each voxel value `0..=255` to itself when visible, or `0` when hidden.
    #[must_use]
    pub fn to_visible_lut(self) -> [u8; 256] {
        let mut lut = [0_u8; 256];
        for id in 1..=u8::MAX {
            if self.contains(id) {
                lut[usize::from(id)] = id;
            }
        }
        lut
    }

    /// Maps each voxel value `0..=255` to `1` when visible, or `0` when empty/hidden.
    #[must_use]
    pub fn to_bool_lut(self) -> [u8; 256] {
        let mut lut = [0_u8; 256];
        for id in 1..=u8::MAX {
            if self.contains(id) {
                lut[usize::from(id)] = 1;
            }
        }
        lut
    }
}

/// Label metadata parsed from a file format (such as NIfTI CaretExtension or VOX RGBA).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LabelDescriptor {
    pub id: u8,
    pub name: Option<String>,
    pub color: Option<[u8; 3]>,
}

/// Summary of one label in an open document.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LabelEntry {
    pub id: u8,
    pub name: String,
    pub color: [u8; 3],
    pub visible: bool,
    pub voxel_count: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct LabelRecord {
    name: String,
    color: [u8; 3],
}

/// The set of labels known to a document, ordered by label ID (`1..=255`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LabelTable {
    records: BTreeMap<u8, LabelRecord>,
    is_multilabel: bool,
    modified: bool,
}

/// High-contrast sRGB colors designed for dark backgrounds and 3D shading legibility.
const DEFAULT_PALETTE: [[u8; 3]; 16] = [
    [135, 175, 225], // 1: soft sky blue (e.g. mandible)
    [85, 220, 235],  // 2: bright cyan (e.g. lower teeth)
    [232, 224, 210], // 3: warm ivory/bone (e.g. skull)
    [242, 130, 120], // 4: coral
    [130, 215, 130], // 5: sage green (e.g. maxillary sinus)
    [195, 130, 235], // 6: orchid (e.g. frontal sinus)
    [250, 215, 85],  // 7: warm gold (e.g. upper teeth)
    [245, 162, 92],  // 8: peach
    [240, 128, 188], // 9: rose
    [86, 218, 182],  // 10: seafoam
    [144, 152, 245], // 11: periwinkle
    [186, 224, 96],  // 12: lime
    [228, 132, 92],  // 13: terracotta
    [76, 198, 212],  // 14: turquoise
    [218, 160, 232], // 15: lilac
    [224, 198, 138], // 16: sand
];

/// Binary volume 3D material color (linear RGB), matching VoxelInk's default neutral surface.
pub const BINARY_MATERIAL_LINEAR: [f32; 4] = [0.80, 0.81, 0.82, 1.0];

/// Returns a deterministic, high-contrast display color for label ID `1..=255`.
#[must_use]
pub fn default_label_color(id: u8) -> [u8; 3] {
    if id == 0 {
        return [0, 0, 0];
    }
    let index = usize::from(id - 1);
    if let Some(&color) = DEFAULT_PALETTE.get(index) {
        return color;
    }
    // Golden-ratio hue stepping keeps arbitrarily many labels visually distinct
    // while maintaining high luminance on dark backgrounds.
    let hue = (f64::from(id) * 0.618_033_988_749_895).fract();
    hsl_to_srgb(hue, 0.62, 0.68)
}

#[must_use]
pub fn default_label_name(id: u8) -> String {
    format!("Label {id}")
}

/// Converts an sRGB 8-bit triple to linear RGBA for GPU shaders.
#[must_use]
pub fn srgb_to_linear_rgba(color: [u8; 3]) -> [f32; 4] {
    [
        srgb_channel_to_linear(color[0]),
        srgb_channel_to_linear(color[1]),
        srgb_channel_to_linear(color[2]),
        1.0,
    ]
}

fn srgb_channel_to_linear(channel: u8) -> f32 {
    let value = f32::from(channel) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn hsl_to_srgb(hue: f64, saturation: f64, lightness: f64) -> [u8; 3] {
    let chroma = (1.0 - (2.0 * lightness - 1.0).abs()) * saturation;
    let sector = hue * 6.0;
    let secondary = chroma * (1.0 - (sector % 2.0 - 1.0).abs());
    let (r1, g1, b1) = match sector as u32 {
        0 => (chroma, secondary, 0.0),
        1 => (secondary, chroma, 0.0),
        2 => (0.0, chroma, secondary),
        3 => (0.0, secondary, chroma),
        4 => (secondary, 0.0, chroma),
        _ => (chroma, 0.0, secondary),
    };
    let offset = lightness - chroma * 0.5;
    [r1, g1, b1].map(|component| ((component + offset).clamp(0.0, 1.0) * 255.0).round() as u8)
}

impl LabelTable {
    /// Builds a document label table from decoded file descriptors and actual voxel counts.
    ///
    /// Automatically assigns distinct palette colors when file colors are absent,
    /// black, or all identical (such as CaretExtension tables with all-white RGBA).
    #[must_use]
    pub fn from_decoded(descriptors: &[LabelDescriptor], label_counts: &[u64; 256]) -> Self {
        let mut by_id: BTreeMap<u8, &LabelDescriptor> = BTreeMap::new();
        for descriptor in descriptors {
            if descriptor.id != 0 {
                by_id.entry(descriptor.id).or_insert(descriptor);
            }
        }

        let use_file_colors = file_colors_are_distinct(&by_id);
        let mut records = BTreeMap::new();
        let mut has_named_descriptor = false;

        for (&id, descriptor) in &by_id {
            let trimmed_name = descriptor
                .name
                .as_deref()
                .map(str::trim)
                .filter(|name| !name.is_empty());
            if trimmed_name.is_some() {
                has_named_descriptor = true;
            }
            let name = trimmed_name.map_or_else(|| default_label_name(id), str::to_owned);
            let color = if use_file_colors {
                descriptor.color.unwrap_or_else(|| default_label_color(id))
            } else {
                default_label_color(id)
            };
            records.insert(id, LabelRecord { name, color });
        }

        for id in 1..=u8::MAX {
            if label_counts[usize::from(id)] > 0 && !records.contains_key(&id) {
                records.insert(
                    id,
                    LabelRecord {
                        name: default_label_name(id),
                        color: default_label_color(id),
                    },
                );
            }
        }

        if records.is_empty() {
            records.insert(
                1,
                LabelRecord {
                    name: default_label_name(1),
                    color: default_label_color(1),
                },
            );
        }

        let is_multilabel =
            records.len() > 1 || has_named_descriptor || records.keys().any(|&id| id != 1);

        Self {
            records,
            is_multilabel,
            modified: false,
        }
    }

    #[must_use]
    pub const fn is_multilabel(&self) -> bool {
        self.is_multilabel
    }

    #[must_use]
    pub const fn is_modified(&self) -> bool {
        self.modified
    }

    pub const fn clear_modified(&mut self) {
        self.modified = false;
    }

    #[must_use]
    pub fn contains(&self, id: u8) -> bool {
        id != 0 && self.records.contains_key(&id)
    }

    #[must_use]
    pub fn first_id(&self) -> u8 {
        self.records.keys().next().copied().unwrap_or(1)
    }

    #[must_use]
    pub fn next_available_id(&self) -> Option<u8> {
        (1..=u8::MAX).find(|id| !self.records.contains_key(id))
    }

    pub fn add_label(&mut self, requested_id: Option<u8>, name: &str) -> Result<u8> {
        let id = match requested_id {
            Some(0) => {
                return Err(AppError::InvalidDimensions(
                    "label ID 0 is reserved for empty space".into(),
                ));
            }
            Some(id) => {
                if self.records.contains_key(&id) {
                    return Err(AppError::InvalidDimensions(format!(
                        "label {id} already exists"
                    )));
                }
                id
            }
            None => self.next_available_id().ok_or_else(|| {
                AppError::InvalidDimensions(
                    "all 255 label IDs are already in use in this volume".into(),
                )
            })?,
        };
        let trimmed = name.trim();
        let name = if trimmed.is_empty() {
            default_label_name(id)
        } else {
            trimmed.to_owned()
        };
        self.records.insert(
            id,
            LabelRecord {
                name,
                color: default_label_color(id),
            },
        );
        self.is_multilabel =
            self.is_multilabel || self.records.len() > 1 || id != 1 || !trimmed.is_empty();
        self.modified = true;
        Ok(id)
    }

    #[must_use]
    pub fn entries(&self, visible: LabelMask, label_counts: &[u64; 256]) -> Vec<LabelEntry> {
        self.records
            .iter()
            .map(|(&id, record)| LabelEntry {
                id,
                name: record.name.clone(),
                color: record.color,
                visible: visible.contains(id),
                voxel_count: label_counts[usize::from(id)],
            })
            .collect()
    }

    #[must_use]
    pub fn descriptors(&self) -> Vec<LabelDescriptor> {
        self.records
            .iter()
            .map(|(&id, record)| LabelDescriptor {
                id,
                name: Some(record.name.clone()),
                color: Some(record.color),
            })
            .collect()
    }
}

/// Builds a 256-entry linear RGBA palette for the 3D GPU shader.
///
/// The alpha channel encodes per-label visibility (`1.0` visible, `0.0` hidden)
/// so the 3D vertex shader can immediately cull hidden labels on the next frame.
#[must_use]
pub fn gpu_palette_from_summary(labels: &[LabelEntry], is_multilabel: bool) -> [[f32; 4]; 256] {
    let mut palette = [BINARY_MATERIAL_LINEAR; 256];
    palette[0][3] = 0.0;
    if !is_multilabel {
        for entry in labels {
            palette[usize::from(entry.id)][3] = if entry.visible { 1.0 } else { 0.0 };
        }
        return palette;
    }
    for id in 1..=u8::MAX {
        palette[usize::from(id)] = srgb_to_linear_rgba(default_label_color(id));
    }
    for entry in labels {
        let mut rgba = srgb_to_linear_rgba(entry.color);
        if !entry.visible {
            rgba[3] = 0.0;
        }
        palette[usize::from(entry.id)] = rgba;
    }
    palette
}

fn file_colors_are_distinct(descriptors: &BTreeMap<u8, &LabelDescriptor>) -> bool {
    if descriptors.is_empty() {
        return false;
    }
    let mut colors = Vec::with_capacity(descriptors.len());
    for descriptor in descriptors.values() {
        let Some(color) = descriptor.color else {
            return false;
        };
        colors.push(color);
    }
    if colors.len() == 1 {
        let color = colors[0];
        return color != [255, 255, 255] && color != [0, 0, 0];
    }
    let first = colors[0];
    colors.iter().any(|&color| color != first)
}

/// Parses NIfTI CaretExtension `<LabelTable>` XML into label descriptors.
#[must_use]
pub fn parse_caret_label_table(payload: &[u8]) -> Option<Vec<LabelDescriptor>> {
    let trimmed = trim_trailing_nuls(payload);
    let text = std::str::from_utf8(trimmed).ok()?;
    let table_open = text.find("<LabelTable")?;
    let table_start = text[table_open..].find('>')? + table_open + 1;
    let table_end = text[table_start..].find("</LabelTable>")? + table_start;
    let inner = &text[table_start..table_end];

    let mut descriptors = Vec::new();
    let mut cursor = 0;
    while let Some(relative_start) = inner[cursor..].find("<Label") {
        let tag_start = cursor + relative_start;
        let after_name = tag_start + "<Label".len();
        let next_byte = inner.as_bytes().get(after_name).copied();
        if !matches!(next_byte, Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')) {
            cursor = after_name;
            continue;
        }
        let Some(relative_tag_end) = inner[after_name..].find('>') else {
            break;
        };
        let tag_end = after_name + relative_tag_end;
        let self_closing = inner[..tag_end].ends_with('/');
        let attrs = if self_closing {
            &inner[after_name..tag_end - 1]
        } else {
            &inner[after_name..tag_end]
        };

        let (body, next_cursor) = if self_closing {
            ("", tag_end + 1)
        } else {
            let content_start = tag_end + 1;
            let Some(relative_close) = inner[content_start..].find("</Label>") else {
                break;
            };
            let content_end = content_start + relative_close;
            (
                &inner[content_start..content_end],
                content_end + "</Label>".len(),
            )
        };
        cursor = next_cursor;

        let Some(key_raw) = xml_attribute(attrs, "Key") else {
            continue;
        };
        let Ok(id) = key_raw.trim().parse::<u8>() else {
            continue;
        };
        if id == 0 {
            continue;
        }
        let color = parse_rgb_attributes(attrs);
        let decoded_name = decode_label_body(body);
        let name = (!decoded_name.is_empty()).then_some(decoded_name);
        descriptors.push(LabelDescriptor { id, name, color });
    }

    (!descriptors.is_empty()).then_some(descriptors)
}

/// Builds a CaretExtension `<LabelTable>` XML payload padded to a NIfTI 16-byte record boundary.
///
/// The returned payload length satisfies `(payload.len() + 8) % 16 == 0`.
#[must_use]
pub fn encode_caret_label_table(
    descriptors: &[LabelDescriptor],
    existing_payload: Option<&[u8]>,
) -> Vec<u8> {
    let table_xml = format_label_table_xml(descriptors);
    let xml = existing_payload
        .and_then(|bytes| std::str::from_utf8(trim_trailing_nuls(bytes)).ok())
        .and_then(|text| replace_label_table_xml(text, &table_xml))
        .unwrap_or_else(|| {
            format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<CaretExtension><VolumeInformation Index=\"0\">{table_xml}</VolumeInformation></CaretExtension>"
            )
        });
    let mut payload = xml.into_bytes();
    // NIfTI extension record size = 8 + payload.len() must be >= 16 and a multiple of 16.
    let remainder = (payload.len() + 8) % 16;
    if remainder != 0 {
        payload.resize(payload.len() + (16 - remainder), 0);
    }
    if payload.len() < 8 {
        payload.resize(8, 0);
    }
    payload
}

fn format_label_table_xml(descriptors: &[LabelDescriptor]) -> String {
    let mut xml = String::from("<LabelTable>");
    for descriptor in descriptors {
        if descriptor.id == 0 {
            continue;
        }
        let [r, g, b] = descriptor
            .color
            .unwrap_or_else(|| default_label_color(descriptor.id));
        let red = format_xml_unit_channel(r);
        let green = format_xml_unit_channel(g);
        let blue = format_xml_unit_channel(b);
        let name = descriptor
            .name
            .as_deref()
            .filter(|name| !name.trim().is_empty())
            .map_or_else(|| default_label_name(descriptor.id), str::to_owned);
        let escaped_cdata = name.replace("]]>", "]]]]><![CDATA[>");
        xml.push_str(&format!(
            "<Label Key=\"{}\" Red=\"{red}\" Green=\"{green}\" Blue=\"{blue}\" Alpha=\"1\"><![CDATA[{escaped_cdata}]]></Label>",
            descriptor.id
        ));
    }
    xml.push_str("</LabelTable>");
    xml
}

fn format_xml_unit_channel(value: u8) -> String {
    if value == 0 {
        return "0".into();
    }
    if value == 255 {
        return "1".into();
    }
    format!("{:.6}", f64::from(value) / 255.0)
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

fn replace_label_table_xml(existing: &str, replacement: &str) -> Option<String> {
    let start = existing.find("<LabelTable")?;
    let close_tag = "</LabelTable>";
    let end = existing[start..].find(close_tag)? + start + close_tag.len();
    let mut updated = String::with_capacity(existing.len() + replacement.len());
    updated.push_str(&existing[..start]);
    updated.push_str(replacement);
    updated.push_str(&existing[end..]);
    Some(updated)
}

fn trim_trailing_nuls(bytes: &[u8]) -> &[u8] {
    let end = bytes
        .iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |index| index + 1);
    &bytes[..end]
}

fn xml_attribute<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let bytes = attrs.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        let key_start = index;
        while index < bytes.len() && !bytes[index].is_ascii_whitespace() && bytes[index] != b'=' {
            index += 1;
        }
        let key = &attrs[key_start..index];
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() || bytes[index] != b'=' {
            continue;
        }
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index >= bytes.len() {
            break;
        }
        let quote = bytes[index];
        if quote != b'"' && quote != b'\'' {
            continue;
        }
        index += 1;
        let value_start = index;
        while index < bytes.len() && bytes[index] != quote {
            index += 1;
        }
        if index >= bytes.len() {
            break;
        }
        let value = &attrs[value_start..index];
        index += 1;
        if key == name {
            return Some(value);
        }
    }
    None
}

fn parse_rgb_attributes(attrs: &str) -> Option<[u8; 3]> {
    let r = parse_xml_color_channel(xml_attribute(attrs, "Red")?)?;
    let g = parse_xml_color_channel(xml_attribute(attrs, "Green")?)?;
    let b = parse_xml_color_channel(xml_attribute(attrs, "Blue")?)?;
    Some([r, g, b])
}

fn parse_xml_color_channel(raw: &str) -> Option<u8> {
    let value: f64 = raw.trim().parse().ok()?;
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    let normalized = if value <= 1.0 {
        value * 255.0
    } else if value <= 255.0 {
        value
    } else {
        return None;
    };
    Some(normalized.round().clamp(0.0, 255.0) as u8)
}

fn decode_label_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.contains("<![CDATA[") {
        let mut out = String::new();
        let mut cursor = 0;
        while let Some(rel) = trimmed[cursor..].find("<![CDATA[") {
            let before = &trimmed[cursor..cursor + rel];
            out.push_str(&unescape_xml_entities(before));
            let cdata_start = cursor + rel + "<![CDATA[".len();
            let Some(end_rel) = trimmed[cdata_start..].find("]]>") else {
                out.push_str(&trimmed[cdata_start..]);
                cursor = trimmed.len();
                break;
            };
            out.push_str(&trimmed[cdata_start..cdata_start + end_rel]);
            cursor = cdata_start + end_rel + "]]>".len();
        }
        if cursor < trimmed.len() {
            out.push_str(&unescape_xml_entities(&trimmed[cursor..]));
        }
        return out.trim().to_owned();
    }
    unescape_xml_entities(trimmed).trim().to_owned()
}

fn unescape_xml_entities(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_mask_excludes_zero_and_tracks_bits_across_all_words() {
        let mut mask = LabelMask::EMPTY;
        mask.insert(0);
        assert!(!mask.contains(0));
        assert!(mask.is_empty());

        for id in [1_u8, 63, 64, 127, 128, 191, 192, 255] {
            mask.insert(id);
            assert!(mask.contains(id));
        }
        assert!(!mask.contains(2));
        mask.remove(64);
        assert!(!mask.contains(64));

        let diff = mask.symmetric_difference(LabelMask::ALL_NONZERO);
        assert!(!diff.contains(0));
        assert!(diff.contains(64));
        assert!(!diff.contains(255));
    }

    #[test]
    fn parses_skull_editing_caret_extension_and_auto_colors_all_white_table() {
        let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<CaretExtension><VolumeInformation Index="0"><LabelTable><Label Key="1" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[mandible]]></Label><Label Key="2" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[teeth_lower]]></Label><Label Key="3" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[skull]]></Label><Label Key="5" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[sinus_maxillary]]></Label><Label Key="6" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[sinus_frontal]]></Label><Label Key="7" Red="1" Green="1" Blue="1" Alpha="1"><![CDATA[teeth_upper]]></Label></LabelTable></VolumeInformation></CaretExtension>"#;
        let descriptors = parse_caret_label_table(xml).expect("label table should parse");
        assert_eq!(descriptors.len(), 6);
        assert_eq!(descriptors[0].id, 1);
        assert_eq!(descriptors[0].name.as_deref(), Some("mandible"));
        assert_eq!(descriptors[5].id, 7);
        assert_eq!(descriptors[5].name.as_deref(), Some("teeth_upper"));

        let mut counts = [0_u64; 256];
        counts[1] = 10;
        counts[3] = 20;
        let table = LabelTable::from_decoded(&descriptors, &counts);
        assert!(table.is_multilabel());
        let entries = table.entries(LabelMask::ALL_NONZERO, &counts);
        assert_eq!(entries.len(), 6);
        assert_ne!(
            entries[0].color, entries[1].color,
            "all-white XML colors must fall back to distinct display colors"
        );
        assert_eq!(entries[0].color, default_label_color(1));
        assert_eq!(entries[2].color, default_label_color(3));
    }

    #[test]
    fn preserves_distinct_file_colors_when_provided() {
        let xml = br#"<CaretExtension><VolumeInformation Index="0"><LabelTable><Label Key="1" Red="1" Green="0" Blue="0" Alpha="1">bone</Label><Label Key="2" Red="0" Green="0.5" Blue="1" Alpha="1">tooth</Label></LabelTable></VolumeInformation></CaretExtension>"#;
        let descriptors = parse_caret_label_table(xml).unwrap();
        let counts = [0_u64; 256];
        let table = LabelTable::from_decoded(&descriptors, &counts);
        let entries = table.entries(LabelMask::ALL_NONZERO, &counts);
        assert_eq!(entries[0].color, [255, 0, 0]);
        assert_eq!(entries[1].color, [0, 128, 255]);
    }

    #[test]
    fn encodes_and_replaces_caret_label_table_with_16_byte_alignment_and_cdata_safety() {
        let existing = b"<?xml version=\"1.0\"?><CaretExtension><Meta>keep</Meta><LabelTable><Label Key=\"1\">old</Label></LabelTable></CaretExtension>\0\0";
        let descriptors = vec![
            LabelDescriptor {
                id: 1,
                name: Some("skull".into()),
                color: Some([232, 224, 210]),
            },
            LabelDescriptor {
                id: 4,
                name: Some("weird ]]> name".into()),
                color: Some([100, 200, 50]),
            },
        ];
        let encoded = encode_caret_label_table(&descriptors, Some(existing));
        assert_eq!((encoded.len() + 8) % 16, 0);
        let text = std::str::from_utf8(trim_trailing_nuls(&encoded)).unwrap();
        assert!(text.contains("<Meta>keep</Meta>"));

        let parsed = parse_caret_label_table(&encoded).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name.as_deref(), Some("skull"));
        assert_eq!(parsed[1].id, 4);
        assert_eq!(parsed[1].name.as_deref(), Some("weird ]]> name"));
        assert_eq!(parsed[1].color, Some([100, 200, 50]));
    }

    #[test]
    fn plain_binary_volume_stays_non_multilabel_until_second_label_is_added() {
        let mut counts = [0_u64; 256];
        counts[1] = 42;
        let mut table = LabelTable::from_decoded(&[], &counts);
        assert!(!table.is_multilabel());
        assert_eq!(table.first_id(), 1);
        assert_eq!(table.next_available_id(), Some(2));

        let added = table.add_label(None, "jaw").unwrap();
        assert_eq!(added, 2);
        assert!(table.is_multilabel());
        assert!(table.is_modified());
    }
}
