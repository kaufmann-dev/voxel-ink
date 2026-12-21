//! Design tokens, fonts, and colors matching `trislice`'s flat monochrome dark chrome.

use std::sync::Arc;

use crate::volume::SliceAxis;

use egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Shadow, Stroke, TextStyle,
};

// Layered dark surfaces (flat, zero drop shadows).
pub const CANVAS: Color32 = Color32::BLACK;
pub const WELL: Color32 = Color32::from_rgb(13, 15, 19);
pub const BACKGROUND: Color32 = Color32::from_rgb(19, 22, 27);
pub const RAISED: Color32 = Color32::from_rgb(26, 30, 37);
pub const CONTROL: Color32 = Color32::from_rgb(35, 40, 50);
pub const HOVERED: Color32 = Color32::from_rgb(45, 51, 64);
pub const SELECTED: Color32 = Color32::from_rgb(52, 60, 75);

// Hairline borders and focus cue.
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(34, 39, 49);
pub const BORDER: Color32 = Color32::from_rgb(50, 57, 70);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(82, 92, 112);
pub const FOCUS: Color32 = Color32::from_rgb(220, 226, 238);

// Typography luminance ramp (WCAG AA+ on BACKGROUND and RAISED).
pub const TEXT: Color32 = Color32::from_rgb(236, 238, 242);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(183, 190, 203);
pub const MUTED: Color32 = Color32::from_rgb(143, 151, 166);

// Semantic status accents (always paired with text or icons).
pub const WARNING: Color32 = Color32::from_rgb(234, 179, 80);
pub const ERROR: Color32 = Color32::from_rgb(239, 108, 108);
pub const ERROR_BG: Color32 = Color32::from_rgb(48, 27, 30);
pub const ERROR_BORDER: Color32 = Color32::from_rgb(104, 48, 52);

// Translucent viewport overlays.
pub const OVERLAY_BG: Color32 = Color32::from_rgba_premultiplied(12, 14, 18, 214);
pub const OVERLAY_BORDER: Color32 = Color32::from_rgba_premultiplied(54, 60, 72, 190);

// Colours that carry meaning in the volume and its previews.
pub const TEAL: Color32 = Color32::from_rgb(36, 200, 219);
pub const YELLOW: Color32 = Color32::from_rgb(255, 193, 49);
pub const PAINT_GREEN: Color32 = Color32::from_rgb(0x42, 0xd6, 0x7c);
pub const ERASE_RED: Color32 = Color32::from_rgb(0xff, 0x5b, 0x45);
pub const BRIDGE_AMBER: Color32 = Color32::from_rgb(0xf4, 0xa6, 0x2a);

/// Fill of a selected button under the pointer.
const SELECTED_HOVERED: Color32 = Color32::from_rgb(62, 71, 89);
/// Idle scrollbar thumb: at least 3:1 against its `WELL` rail.
const SCROLL_HANDLE: Color32 = Color32::from_rgb(96, 107, 129);

// Spacing and corner radii.
pub const SPACING: f32 = 8.0;
pub const SPACING_LG: f32 = 12.0;
pub const RADIUS: f32 = 6.0;
pub const RADIUS_SM: f32 = 4.0;

/// Header colour of a slice plane.
pub const fn plane_color(axis: SliceAxis) -> Color32 {
    match axis {
        SliceAxis::Axial => Color32::from_rgb(242, 190, 72),
        SliceAxis::Coronal => Color32::from_rgb(86, 196, 222),
        SliceAxis::Sagittal => Color32::from_rgb(232, 124, 176),
    }
}

/// Installs the fonts and style. `forced_colors` replaces the colours with black and white and
/// squares every corner.
pub fn apply(ctx: &egui::Context, forced_colors: bool) {
    // The default fonts stay behind these two as fallback for characters they lack.
    let mut fonts = FontDefinitions::default();
    for (name, family, data) in [
        (
            "Inter",
            FontFamily::Proportional,
            &include_bytes!("../assets/fonts/Inter.ttf")[..],
        ),
        (
            "JetBrains Mono",
            FontFamily::Monospace,
            &include_bytes!("../assets/fonts/JetBrainsMono.ttf")[..],
        ),
    ] {
        fonts
            .font_data
            .insert(name.into(), Arc::new(FontData::from_static(data)));
        fonts
            .families
            .entry(family)
            .or_default()
            .insert(0, name.into());
    }
    ctx.set_fonts(fonts);
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        style.animation_time = 0.0;
        for (text_style, size) in [
            (TextStyle::Heading, 15.5),
            (TextStyle::Body, 12.5),
            (TextStyle::Button, 12.5),
            (TextStyle::Small, 11.0),
            (TextStyle::Monospace, 11.5),
        ] {
            if let Some(font) = style.text_styles.get_mut(&text_style) {
                font.size = size;
            }
        }
        style.spacing.item_spacing = egui::vec2(SPACING, SPACING);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 28.0;
        style.spacing.slider_width = 160.0;
        style.spacing.slider_rail_height = 5.0;
        style.interaction.selectable_labels = false;

        let radius = CornerRadius::same(RADIUS as u8);
        let visuals = &mut style.visuals;
        visuals.panel_fill = BACKGROUND;
        visuals.window_fill = RAISED;
        visuals.window_stroke = Stroke::new(1.0, BORDER);
        visuals.window_shadow = Shadow::NONE;
        visuals.popup_shadow = Shadow::NONE;
        visuals.window_corner_radius = radius;
        visuals.menu_corner_radius = radius;
        visuals.extreme_bg_color = WELL;
        visuals.faint_bg_color = RAISED;
        visuals.override_text_color = Some(TEXT);
        visuals.weak_text_color = Some(MUTED);
        visuals.selection.bg_fill = SELECTED;
        visuals.selection.stroke = Stroke::new(1.0, BORDER_STRONG);
        visuals.slider_trailing_fill = true;

        let widgets = &mut visuals.widgets;
        for (state, fill, border, fg) in [
            (&mut widgets.noninteractive, BACKGROUND, BORDER_SUBTLE, TEXT),
            (&mut widgets.inactive, CONTROL, BORDER_SUBTLE, TEXT),
            (&mut widgets.hovered, HOVERED, BORDER, TEXT),
            (&mut widgets.active, SELECTED, BORDER_STRONG, TEXT),
            (&mut widgets.open, HOVERED, BORDER_STRONG, TEXT),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::new(1.0, border);
            state.fg_stroke = Stroke::new(1.0, fg);
            state.corner_radius = radius;
            state.expansion = 0.0;
        }

        if forced_colors {
            force_colors(visuals);
        }
    });
}

fn force_colors(visuals: &mut egui::Visuals) {
    let (black, white) = (Color32::BLACK, Color32::WHITE);
    visuals.panel_fill = black;
    visuals.window_fill = black;
    visuals.window_stroke = Stroke::new(1.0, white);
    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.extreme_bg_color = black;
    visuals.faint_bg_color = black;
    visuals.override_text_color = Some(white);
    visuals.selection.bg_fill = white;
    visuals.selection.stroke = Stroke::new(2.0, black);
    let widgets = &mut visuals.widgets;
    for (state, fill, fg) in [
        (&mut widgets.noninteractive, black, white),
        (&mut widgets.inactive, black, white),
        (&mut widgets.hovered, white, black),
        (&mut widgets.active, white, black),
        (&mut widgets.open, black, white),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0, white);
        state.fg_stroke = Stroke::new(1.0, fg);
        state.corner_radius = CornerRadius::ZERO;
    }
}

/// `base` with a solid scrollbar whose thumb stands out from the rail in every state.
pub fn scroll_bar_style(base: &egui::Style, forced_colors: bool) -> egui::Style {
    let mut style = base.clone();
    style.spacing.scroll = egui::style::ScrollStyle::solid();
    let widgets = &mut style.visuals.widgets;
    for (state, fill) in [
        (&mut widgets.inactive, SCROLL_HANDLE),
        (&mut widgets.hovered, MUTED),
        (&mut widgets.active, TEXT),
    ] {
        state.bg_fill = if forced_colors { Color32::WHITE } else { fill };
    }
    style
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ButtonAppearance {
    pub fill: Color32,
    pub stroke: Stroke,
    pub text: Color32,
}

/// The states of a button. Hover changes the fill; the border keeps its width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ButtonPalette {
    pub inactive: ButtonAppearance,
    pub hovered: ButtonAppearance,
    pub active: ButtonAppearance,
    forced_colors: bool,
}

impl ButtonPalette {
    fn new(states: [(Color32, Color32, Color32); 3]) -> Self {
        let [inactive, hovered, active] = states.map(|(fill, border, text)| ButtonAppearance {
            fill,
            stroke: Stroke::new(1.0, border),
            text,
        });
        Self {
            inactive,
            hovered,
            active,
            forced_colors: false,
        }
    }

    fn forced(states: [(Color32, Color32, Color32); 3]) -> Self {
        Self {
            forced_colors: true,
            ..Self::new(states)
        }
    }

    /// The colour of the focus ring on a button that looks like `look`. With forced colors only
    /// the text is sure to stand out from the fill.
    pub const fn focus(&self, look: ButtonAppearance) -> Color32 {
        if self.forced_colors { look.text } else { FOCUS }
    }

    /// A plain button.
    pub fn secondary(forced_colors: bool) -> Self {
        Self::selection(false, None, forced_colors)
    }

    /// The main action of a dialog or card.
    pub fn primary(forced_colors: bool) -> Self {
        Self::selection(true, None, forced_colors)
    }

    /// An action that discards something.
    pub fn danger(forced_colors: bool) -> Self {
        if forced_colors {
            return Self::secondary(true);
        }
        Self::new([
            (ERROR_BG, ERROR_BORDER, ERROR),
            (ERROR_BORDER, ERROR, TEXT),
            (ERROR_BORDER, ERROR, TEXT),
        ])
    }

    /// An icon button without a frame of its own.
    pub fn ghost(forced_colors: bool) -> Self {
        if forced_colors {
            return Self::secondary(true);
        }
        Self::new([
            (Color32::TRANSPARENT, Color32::TRANSPARENT, MUTED),
            (HOVERED, BORDER, TEXT),
            (SELECTED, BORDER_STRONG, TEXT),
        ])
    }

    /// One of several choices. Selection is neutral unless `accent` gives the choice a meaning.
    pub fn selection(selected: bool, accent: Option<Color32>, forced_colors: bool) -> Self {
        let (black, white) = (Color32::BLACK, Color32::WHITE);
        match (forced_colors, selected, accent) {
            (true, true, _) => Self::forced([
                (white, white, black),
                (black, white, white),
                (black, white, white),
            ]),
            (true, false, _) => Self::forced([
                (black, white, white),
                (white, white, black),
                (white, white, black),
            ]),
            (false, true, Some(accent)) => Self::new([
                (translucent(accent, 52), accent, TEXT),
                (translucent(accent, 82), accent, TEXT),
                (translucent(accent, 112), accent, TEXT),
            ]),
            (false, true, None) => Self::new([
                (SELECTED, BORDER_STRONG, TEXT),
                (SELECTED_HOVERED, TEXT_SECONDARY, TEXT),
                (HOVERED, TEXT_SECONDARY, TEXT),
            ]),
            (false, false, _) => Self::new([
                (CONTROL, BORDER_SUBTLE, TEXT),
                (HOVERED, BORDER, TEXT),
                (SELECTED, BORDER_STRONG, TEXT),
            ]),
        }
    }
}

pub fn translucent(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}
