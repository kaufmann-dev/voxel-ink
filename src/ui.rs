//! Flat widgets and vector icons in `trislice`'s style. Buttons take a palette.

use egui::{
    Align, Color32, FontId, Frame, Layout, Margin, Painter, Pos2, Rect, Response, RichText, Sense,
    Shape, Stroke, StrokeKind, Ui, Vec2, Widget, WidgetInfo, WidgetType, pos2, vec2,
};

use crate::theme::{self, ButtonPalette};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    FolderOpen,
    Save,
    SaveAs,
    Undo,
    Redo,
    Reset,
    Fit,
    Maximize,
    Restore,
    Close,
    Cube3d,
}

/// Paints a crisp vector icon inside `rect`.
fn paint_icon(painter: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let s = rect.width().min(rect.height());
    let o = rect.center() - vec2(s * 0.5, s * 0.5);
    let p = |x: f32, y: f32| pos2(o.x + x * s, o.y + y * s);
    let stroke = Stroke::new((s * 0.095).clamp(1.25, 2.0), color);

    match icon {
        Icon::FolderOpen => {
            painter.add(Shape::closed_line(
                vec![
                    p(0.12, 0.24),
                    p(0.40, 0.24),
                    p(0.50, 0.34),
                    p(0.88, 0.34),
                    p(0.88, 0.80),
                    p(0.12, 0.80),
                ],
                stroke,
            ));
        }
        Icon::Save | Icon::SaveAs => {
            painter.add(Shape::closed_line(
                vec![
                    p(0.14, 0.14),
                    p(0.68, 0.14),
                    p(0.86, 0.32),
                    p(0.86, 0.86),
                    p(0.14, 0.86),
                ],
                stroke,
            ));
            painter.line_segment([p(0.34, 0.32), p(0.58, 0.32)], stroke);
            if icon == Icon::Save {
                painter.add(Shape::line(
                    vec![p(0.32, 0.86), p(0.32, 0.58), p(0.68, 0.58), p(0.68, 0.86)],
                    stroke,
                ));
            } else {
                painter.line_segment([p(0.50, 0.46), p(0.50, 0.74)], stroke);
                painter.line_segment([p(0.36, 0.60), p(0.64, 0.60)], stroke);
            }
        }
        Icon::Undo | Icon::Redo => {
            let flip = |point: Pos2| {
                if icon == Icon::Redo {
                    pos2(2.0 * rect.center().x - point.x, point.y)
                } else {
                    point
                }
            };
            let mut path = vec![p(0.20, 0.42), p(0.58, 0.42)];
            path.extend((0..=10).map(|i| {
                let angle = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (i as f32 / 10.0);
                p(0.58, 0.60) + vec2(angle.cos(), angle.sin()) * s * 0.18
            }));
            path.push(p(0.36, 0.78));
            painter.add(Shape::line(path.into_iter().map(flip).collect(), stroke));
            painter.add(Shape::line(
                vec![
                    flip(p(0.36, 0.26)),
                    flip(p(0.20, 0.42)),
                    flip(p(0.36, 0.58)),
                ],
                stroke,
            ));
        }
        Icon::Reset => {
            let center = rect.center();
            let radius = s * 0.34;
            let segments = 16;
            let start = -std::f32::consts::FRAC_PI_2 - 0.35;
            let sweep = std::f32::consts::TAU * 0.74;
            let arc: Vec<Pos2> = (0..=segments)
                .map(|i| {
                    let angle = start + sweep * (i as f32 / segments as f32);
                    center + vec2(angle.cos(), angle.sin()) * radius
                })
                .collect();
            painter.add(Shape::line(arc, stroke));
            let tip = center + vec2(start.cos(), start.sin()) * radius;
            painter.line_segment([tip, tip + vec2(s * 0.18, -s * 0.04)], stroke);
            painter.line_segment([tip, tip + vec2(s * 0.04, s * 0.18)], stroke);
        }
        Icon::Fit => {
            for (x, dx) in [(0.14, 0.20), (0.86, -0.20)] {
                for (y, dy) in [(0.14, 0.20), (0.86, -0.20)] {
                    painter.add(Shape::line(
                        vec![p(x + dx, y), p(x, y), p(x, y + dy)],
                        stroke,
                    ));
                }
            }
            painter.circle_filled(rect.center(), s * 0.10, color);
        }
        Icon::Maximize => {
            painter.line_segment([p(0.56, 0.18), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.82, 0.18), p(0.82, 0.44)], stroke);
            painter.line_segment([p(0.56, 0.44), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.44, 0.82), p(0.18, 0.82)], stroke);
            painter.line_segment([p(0.18, 0.82), p(0.18, 0.56)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.18, 0.82)], stroke);
        }
        Icon::Restore => {
            painter.line_segment([p(0.56, 0.44), p(0.82, 0.18)], stroke);
            painter.line_segment([p(0.56, 0.22), p(0.56, 0.44)], stroke);
            painter.line_segment([p(0.56, 0.44), p(0.78, 0.44)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.18, 0.82)], stroke);
            painter.line_segment([p(0.22, 0.56), p(0.44, 0.56)], stroke);
            painter.line_segment([p(0.44, 0.56), p(0.44, 0.78)], stroke);
        }
        Icon::Cube3d => {
            let [top, bottom, center] = [p(0.50, 0.12), p(0.50, 0.88), p(0.50, 0.50)];
            let [top_left, top_right] = [p(0.16, 0.31), p(0.84, 0.31)];
            let [bottom_left, bottom_right] = [p(0.16, 0.69), p(0.84, 0.69)];
            painter.add(Shape::closed_line(
                vec![top, top_right, bottom_right, bottom, bottom_left, top_left],
                stroke,
            ));
            painter.line_segment([top_left, center], stroke);
            painter.line_segment([top_right, center], stroke);
            painter.line_segment([center, bottom], stroke);
        }
        Icon::Close => {
            painter.line_segment([p(0.24, 0.24), p(0.76, 0.76)], stroke);
            painter.line_segment([p(0.76, 0.24), p(0.24, 0.76)], stroke);
        }
    }
}

/// A flat button with an icon, a label or both.
#[derive(Clone, Copy, Debug)]
#[must_use = "add the button to a `Ui`"]
pub struct Button<'a> {
    label: &'a str,
    name: &'a str,
    icon: Option<Icon>,
    show_label: bool,
    palette: ButtonPalette,
    selected: Option<bool>,
    width: Option<f32>,
    height: f32,
    text_size: f32,
    shortcut: Option<&'a str>,
    radius: f32,
    glyph: f32,
}

impl<'a> Button<'a> {
    pub fn new(label: &'a str, palette: ButtonPalette) -> Self {
        Self {
            label,
            name: label,
            icon: None,
            show_label: true,
            palette,
            selected: None,
            width: None,
            height: 28.0,
            text_size: 12.5,
            shortcut: None,
            radius: theme::RADIUS,
            glyph: 15.0,
        }
    }

    /// A square button that shows only its icon; `name` is what screen readers announce.
    pub fn icon_only(icon: Icon, name: &'a str) -> Self {
        let mut button = Self::new(name, ButtonPalette::ghost()).icon(icon);
        button.show_label = false;
        button.width(28.0)
    }

    /// The square icon button on top of a pane.
    pub fn overlay(icon: Icon, name: &'a str) -> Self {
        let mut button = Self::new(name, ButtonPalette::overlay()).icon(icon);
        button.show_label = false;
        button.height = 24.0;
        button.radius = theme::RADIUS_SM;
        button.glyph = 12.0;
        button.width(24.0)
    }

    /// One segment of a switch on top of a pane.
    pub fn segment(label: &'a str, selected: bool) -> Self {
        let mut button = Self::new(label, ButtonPalette::segment(selected)).selected(selected);
        button.height = 20.0;
        button.text_size = 11.5;
        button.radius = 3.0;
        button
    }

    pub fn icon(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }

    /// Shows `shortcut` in a keycap after the label.
    pub fn shortcut(mut self, shortcut: &'a str) -> Self {
        self.shortcut = Some(shortcut);
        self
    }

    /// Announces `name` instead of the visible label.
    pub fn name(mut self, name: &'a str) -> Self {
        self.name = name;
        self
    }

    /// Makes the button a choice that is on or off.
    pub fn selected(mut self, selected: bool) -> Self {
        self.selected = Some(selected);
        self
    }

    /// Fixes the width; a longer label is cut.
    pub fn width(mut self, width: f32) -> Self {
        self.width = Some(width);
        self
    }

    /// The smaller size used inside rows.
    pub fn compact(mut self) -> Self {
        self.height = 24.0;
        self.text_size = 11.5;
        self
    }

    fn icon_width(&self) -> f32 {
        if self.icon.is_some() { 18.0 } else { 0.0 }
    }

    fn natural_width(&self, ui: &Ui) -> f32 {
        let font = FontId::proportional(self.text_size);
        let label = ui
            .painter()
            .layout_no_wrap(self.label.into(), font, theme::TEXT);
        (label.size().x + self.icon_width() + self.key_width(ui) + 18.0).ceil()
    }

    /// The width of the keycap with the gap before it.
    fn key_width(&self, ui: &Ui) -> f32 {
        self.shortcut.map_or(0.0, |text| {
            ui.painter()
                .layout_no_wrap(text.into(), FontId::monospace(10.5), theme::MUTED)
                .size()
                .x
                + 18.0
        })
    }
}

impl Widget for Button<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let width = self.width.unwrap_or_else(|| self.natural_width(ui));
        let (rect, response) = ui.allocate_exact_size(vec2(width, self.height), Sense::click());
        response.widget_info(|| WidgetInfo {
            selected: self.selected,
            ..WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), self.name)
        });
        let look = if response.is_pointer_button_down_on() {
            self.palette.active
        } else if response.hovered() {
            self.palette.hovered
        } else {
            self.palette.inactive
        };
        let painter = ui.painter();
        painter.rect(
            rect,
            self.radius,
            look.fill,
            look.stroke,
            StrokeKind::Inside,
        );
        focus_ring(ui, &response, self.radius);

        if !self.show_label {
            if let Some(icon) = self.icon {
                let icon_rect = Rect::from_center_size(rect.center(), Vec2::splat(self.glyph));
                paint_icon(painter, icon_rect, icon, look.text);
            }
            return response;
        }
        let mut job = egui::text::LayoutJob::simple_singleline(
            self.label.into(),
            FontId::proportional(self.text_size),
            look.text,
        );
        let extra = self.icon_width() + self.key_width(ui);
        job.wrap = egui::text::TextWrapping::truncate_at_width((width - extra - 8.0).max(8.0));
        let galley = painter.layout_job(job);
        let mut x = rect.center().x - (extra + galley.size().x) * 0.5;
        if let Some(icon) = self.icon {
            let icon_rect =
                Rect::from_center_size(pos2(x + 7.0, rect.center().y), Vec2::splat(14.0));
            paint_icon(painter, icon_rect, icon, look.text);
            x += self.icon_width();
        }
        let position = pos2(x, rect.center().y - galley.size().y * 0.5);
        painter.galley(position, galley, look.text);
        if let Some(text) = self.shortcut {
            paint_keycap(ui, pos2(rect.right() - 7.0, rect.center().y), text);
        }
        response
    }
}

/// Paints a shortcut keycap whose right edge is centred on `right`.
fn paint_keycap(ui: &Ui, right: Pos2, text: &str) {
    let painter = ui.painter();
    let visuals = ui.visuals();
    let galley = painter.layout_no_wrap(text.into(), FontId::monospace(10.5), theme::MUTED);
    let width = galley.size().x + 10.0;
    let rect = Rect::from_center_size(pos2(right.x - width * 0.5, right.y), vec2(width, 18.0));
    painter.rect(
        rect,
        theme::RADIUS_SM,
        visuals.extreme_bg_color,
        visuals.window_stroke,
        StrokeKind::Inside,
    );
    painter.galley(rect.center() - galley.size() * 0.5, galley, theme::MUTED);
}

/// Paints a card over the whole window while a file is dragged over it.
pub fn drop_overlay(ctx: &egui::Context, text: &str) {
    let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::new("drop"));
    let painter = ctx.layer_painter(layer);
    let screen = ctx.content_rect();
    painter.rect_filled(
        screen,
        0.0,
        Color32::from_rgba_unmultiplied(13, 15, 19, 214),
    );
    let card = egui::Align2::CENTER_CENTER.align_size_within_rect(vec2(320.0, 148.0), screen);
    let visuals = ctx.global_style().visuals.clone();
    let color = theme::TEXT;
    painter.rect(
        card,
        visuals.window_corner_radius,
        visuals.window_fill,
        Stroke::new(2.0, theme::BORDER_STRONG),
        StrokeKind::Inside,
    );
    paint_icon(
        &painter,
        Rect::from_center_size(card.center() - vec2(0.0, 22.0), vec2(32.0, 32.0)),
        Icon::FolderOpen,
        color,
    );
    painter.text(
        card.center() + vec2(0.0, 20.0),
        egui::Align2::CENTER_CENTER,
        text,
        FontId::proportional(16.0),
        color,
    );
}

/// Outlines the focused widget.
pub fn focus_ring(ui: &Ui, response: &Response, radius: f32) {
    if response.has_focus() {
        ui.painter().rect_stroke(
            response.rect,
            radius,
            Stroke::new(2.0, theme::FOCUS),
            StrokeKind::Inside,
        );
    }
}

/// What stands before the name in a [`viewport_header_chip`].
#[derive(Clone, Copy, Debug)]
pub enum HeaderLead {
    Bar(Color32),
    Icon(Icon),
}

/// Title chip in the top-left corner of a pane. The detail is left out where it would reach past
/// `max_right`.
pub fn viewport_header_chip(
    painter: &Painter,
    pane: Rect,
    name: &str,
    detail: &str,
    lead: HeaderLead,
    max_right: f32,
) {
    let (name_color, lead_width) = match lead {
        HeaderLead::Bar(color) => (color, 9.0),
        HeaderLead::Icon(_) => (theme::TEXT, 17.0),
    };
    let name = painter.layout_no_wrap(name.into(), FontId::proportional(12.5), name_color);
    let has_detail = !detail.is_empty();
    let detail = painter.layout_no_wrap(
        detail.into(),
        FontId::monospace(11.5),
        theme::TEXT_SECONDARY,
    );
    let short = (lead_width + name.size().x + 14.0).ceil();
    let long = (short + 10.0 + detail.size().x).ceil();
    let left_top = pane.min + vec2(8.0, 8.0);
    let show_detail = has_detail && left_top.x + long <= max_right;
    let width = if show_detail { long } else { short };
    let chip = Rect::from_min_size(left_top, vec2(width, 24.0));
    painter.rect(
        chip,
        theme::RADIUS_SM,
        theme::OVERLAY_BG,
        Stroke::new(1.0, theme::OVERLAY_BORDER),
        StrokeKind::Inside,
    );
    let x = chip.left() + 7.0;
    let middle = chip.center().y;
    match lead {
        HeaderLead::Bar(color) => {
            let bar = Rect::from_center_size(pos2(x + 1.5, middle), vec2(3.0, 12.0));
            painter.rect_filled(bar, 1.5, color);
        }
        HeaderLead::Icon(icon) => {
            let glyph = Rect::from_center_size(pos2(x + 6.0, middle), Vec2::splat(12.0));
            paint_icon(painter, glyph, icon, theme::TEXT_SECONDARY);
        }
    }
    let name_at = pos2(x + lead_width, middle - name.size().y * 0.5);
    painter.galley(name_at, name, name_color);
    if show_detail {
        let x = chip.right() - 7.0 - detail.size().x;
        painter.vline(
            x - 5.0,
            (chip.top() + 6.0)..=(chip.bottom() - 6.0),
            Stroke::new(1.0, theme::BORDER),
        );
        let detail_at = pos2(x, middle - detail.size().y * 0.5);
        painter.galley(detail_at, detail, theme::TEXT_SECONDARY);
    }
}

/// A one-pixel separator line across the available width.
pub fn hairline(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    let stroke = ui.visuals().widgets.noninteractive.bg_stroke;
    ui.painter().hline(rect.x_range(), rect.center().y, stroke);
}

/// A short vertical separator between groups of toolbar buttons.
pub fn separator(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(8.0, 20.0), Sense::hover());
    let stroke = ui.visuals().widgets.hovered.bg_stroke;
    ui.painter().vline(rect.center().x, rect.y_range(), stroke);
}

/// Quiet uppercase caption above a card.
pub fn section_label(ui: &mut Ui, title: &str) {
    let caption = RichText::new(title.to_uppercase()).size(10.5);
    ui.label(caption.color(theme::MUTED));
}

/// Text of the quiet label above or beside a single control.
pub fn field_text(text: &str) -> RichText {
    RichText::new(text).size(11.5).color(theme::TEXT_SECONDARY)
}

/// A checkbox whose empty box stands out from the card behind it.
pub fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) -> Response {
    ui.scope(|ui| {
        let widgets = &mut ui.visuals_mut().widgets;
        widgets.inactive.bg_fill = theme::WELL;
        for state in [
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
        ] {
            state.bg_stroke = Stroke::new(1.0, theme::BORDER_STRONG);
            state.corner_radius = egui::CornerRadius::same(3);
        }
        ui.checkbox(checked, label)
    })
    .inner
}

/// The raised card of the empty and loading screens.
pub fn card_frame(ui: &Ui) -> Frame {
    let visuals = ui.visuals();
    Frame::new()
        .fill(visuals.window_fill)
        .stroke(visuals.window_stroke)
        .corner_radius(visuals.window_corner_radius)
        .inner_margin(Margin::symmetric(28, 24))
}

/// What happened in a modal dialog.
pub struct ModalResponse {
    /// The footer button that was clicked.
    pub clicked: Option<usize>,
    /// The dialog was dismissed: close button, Esc or a click on the backdrop.
    pub dismissed: bool,
}

/// Shows a modal dialog: a dimmed backdrop, a title with a close button, a hairline, `message` and
/// `buttons` at the bottom right.
pub fn modal(
    ctx: &egui::Context,
    title: &str,
    message: &str,
    buttons: &[(&str, ButtonPalette)],
) -> ModalResponse {
    let mut close = false;
    let mut clicked = None;
    let visuals = ctx.global_style().visuals.clone();
    let id = egui::Id::new(("modal", title));
    let layer = egui::Modal::default_area(id).layer();
    if !ctx.memory(|memory| memory.areas().visible_last_frame(&layer)) {
        // egui measures a new dialog in an invisible pass and centres it in the next one. Doing both
        // in one frame shows the dialog where it stays.
        ctx.request_discard("measure and centre the dialog");
    }
    let modal = egui::Modal::new(id)
        .backdrop_color(Color32::from_black_alpha(156))
        .frame(
            Frame::new()
                .fill(visuals.window_fill)
                .stroke(visuals.window_stroke)
                .corner_radius(visuals.window_corner_radius)
                .inner_margin(18.0),
        )
        .show(ctx, |ui| {
            ui.set_width(440.0_f32.min(ctx.content_rect().width() - 40.0));
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).size(15.5));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    close = ui
                        .add(Button::icon_only(Icon::Close, "Close dialog"))
                        .on_hover_text("Close (Esc)")
                        .clicked();
                });
            });
            ui.add_space(10.0);
            hairline(ui);
            ui.add_space(12.0);
            ui.label(message);
            ui.add_space(theme::SPACING_LG);
            ui.horizontal(|ui| {
                let gap = theme::SPACING;
                let total: f32 = buttons
                    .iter()
                    .map(|&(label, palette)| Button::new(label, palette).natural_width(ui) + gap)
                    .sum::<f32>()
                    - gap;
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space((ui.available_width() - total).max(0.0));
                for (index, &(label, palette)) in buttons.iter().enumerate() {
                    if index > 0 {
                        ui.add_space(gap);
                    }
                    if ui.add(Button::new(label, palette)).clicked() {
                        clicked = Some(index);
                    }
                }
            });
        });
    ModalResponse {
        clicked,
        dismissed: close || modal.should_close(),
    }
}
