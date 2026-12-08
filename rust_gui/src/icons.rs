use egui::{Color32, Pos2, Rect, Shape, Stroke, Vec2};

use crate::models::Page;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SciIcon {
    WaveformLogo,
    Home,
    Database,
    DataShield,
    Activity,
    Layers,
    FilterFunnel,
    Spectrum,
    Cube,
    Scatter,
    Flask,
    Trend,
    Network,
    ShieldCheck,
    Download,
    Gear,
    BarChart,
    Play,
    Compare,
    Refresh,
    Folder,
    SidebarToggle,
    InspectorToggle,
    Info,
    Warning,
    Sensor,
}

impl SciIcon {
    pub fn for_page(page: Page) -> Self {
        match page {
            Page::Overview => SciIcon::Home,
            Page::Explorer => SciIcon::Database,
            Page::DataQuality => SciIcon::DataShield,
            Page::SignalOps => SciIcon::Activity,
            Page::Convolution => SciIcon::Layers,
            Page::DigitalFilter => SciIcon::FilterFunnel,
            Page::Frequency => SciIcon::Spectrum,
            Page::Features => SciIcon::Cube,
            Page::Pca => SciIcon::Scatter,
            Page::DatasetSpecific => SciIcon::Flask,
            Page::Drift | Page::Silhouette => SciIcon::Trend,
            Page::Classification => SciIcon::Network,
            Page::ValidationCenter => SciIcon::ShieldCheck,
            Page::ExportInfo => SciIcon::Download,
        }
    }

    pub fn for_dataset(dataset_id: &str) -> Self {
        match dataset_id {
            "beef" | "pork" => SciIcon::Flask,
            "nh3_h2" => SciIcon::Layers,
            "explosives" => SciIcon::Activity,
            "polymer" => SciIcon::Sensor,
            "staircase" => SciIcon::Trend,
            "calibration" => SciIcon::Database,
            "fruit" => SciIcon::Spectrum,
            _ => SciIcon::Database,
        }
    }
}

pub fn icon_widget(ui: &mut egui::Ui, icon: SciIcon, size: f32, color: Color32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        draw_icon(ui.painter(), rect, icon, color);
    }
    resp
}

pub fn draw_icon(painter: &egui::Painter, rect: Rect, icon: SciIcon, color: Color32) {
    let r = rect.shrink(1.5);
    let c = r.center();
    let w = r.width();
    let h = r.height();
    let sw = (w * 0.105).clamp(1.3, 2.0);
    let st = Stroke::new(sw, color);
    let p = |nx: f32, ny: f32| Pos2::new(r.left() + nx * w, r.top() + ny * h);

    match icon {
        SciIcon::WaveformLogo | SciIcon::Activity => {
            let pts = vec![
                p(0.05, 0.52),
                p(0.24, 0.52),
                p(0.37, 0.14),
                p(0.52, 0.86),
                p(0.66, 0.28),
                p(0.78, 0.52),
                p(0.95, 0.52),
            ];
            painter.add(Shape::line(pts, st));
        }
        SciIcon::Home => {
            painter.add(Shape::line(
                vec![p(0.10, 0.48), p(0.50, 0.12), p(0.90, 0.48)],
                st,
            ));
            painter.add(Shape::line(
                vec![p(0.22, 0.44), p(0.22, 0.88), p(0.78, 0.88), p(0.78, 0.44)],
                st,
            ));
        }
        SciIcon::Database => {
            painter.rect_stroke(Rect::from_min_max(p(0.18, 0.14), p(0.82, 0.36)), 4.0, st);
            painter.add(Shape::line(
                vec![p(0.18, 0.26), p(0.18, 0.80), p(0.82, 0.80), p(0.82, 0.26)],
                st,
            ));
            painter.line_segment([p(0.18, 0.56), p(0.82, 0.56)], st);
        }
        SciIcon::DataShield | SciIcon::ShieldCheck => {
            let shield = vec![
                p(0.50, 0.10),
                p(0.84, 0.24),
                p(0.82, 0.58),
                p(0.50, 0.90),
                p(0.18, 0.58),
                p(0.16, 0.24),
                p(0.50, 0.10),
            ];
            painter.add(Shape::line(shield, st));
            if icon == SciIcon::ShieldCheck {
                painter.add(Shape::line(
                    vec![p(0.34, 0.52), p(0.46, 0.65), p(0.68, 0.38)],
                    st,
                ));
            } else {
                painter.line_segment([p(0.36, 0.56), p(0.36, 0.42)], st);
                painter.line_segment([p(0.50, 0.62), p(0.50, 0.34)], st);
                painter.line_segment([p(0.64, 0.52), p(0.64, 0.44)], st);
            }
        }
        SciIcon::Layers | SciIcon::Sensor => {
            let top = vec![
                p(0.50, 0.14),
                p(0.88, 0.34),
                p(0.50, 0.52),
                p(0.12, 0.34),
                p(0.50, 0.14),
            ];
            painter.add(Shape::line(top, st));
            painter.add(Shape::line(
                vec![p(0.14, 0.54), p(0.50, 0.72), p(0.86, 0.54)],
                st,
            ));
            painter.add(Shape::line(
                vec![p(0.14, 0.70), p(0.50, 0.88), p(0.86, 0.70)],
                st,
            ));
        }
        SciIcon::FilterFunnel => {
            let funnel = vec![
                p(0.12, 0.16),
                p(0.88, 0.16),
                p(0.58, 0.52),
                p(0.58, 0.86),
                p(0.42, 0.78),
                p(0.42, 0.52),
                p(0.12, 0.16),
            ];
            painter.add(Shape::line(funnel, st));
        }
        SciIcon::Spectrum | SciIcon::BarChart => {
            for &(x, top_y) in &[
                (0.18, 0.62),
                (0.36, 0.28),
                (0.54, 0.16),
                (0.72, 0.44),
                (0.86, 0.70),
            ] {
                painter.line_segment([p(x, 0.86), p(x, top_y)], st);
            }
            painter.line_segment([p(0.10, 0.86), p(0.92, 0.86)], st);
        }
        SciIcon::Cube => {
            let hex = vec![
                p(0.50, 0.10),
                p(0.86, 0.30),
                p(0.86, 0.70),
                p(0.50, 0.90),
                p(0.14, 0.70),
                p(0.14, 0.30),
                p(0.50, 0.10),
            ];
            painter.add(Shape::line(hex, st));
            painter.add(Shape::line(
                vec![p(0.14, 0.30), p(0.50, 0.50), p(0.86, 0.30)],
                st,
            ));
            painter.line_segment([p(0.50, 0.50), p(0.50, 0.90)], st);
        }
        SciIcon::Scatter => {
            painter.add(Shape::line(
                vec![p(0.14, 0.14), p(0.14, 0.86), p(0.88, 0.86)],
                st,
            ));
            for &(x, y) in &[(0.34, 0.64), (0.48, 0.44), (0.68, 0.54), (0.76, 0.28)] {
                painter.circle_filled(p(x, y), sw * 1.35, color);
            }
        }
        SciIcon::Flask => {
            painter.line_segment([p(0.36, 0.14), p(0.64, 0.14)], st);
            painter.add(Shape::line(
                vec![
                    p(0.42, 0.14),
                    p(0.42, 0.40),
                    p(0.18, 0.84),
                    p(0.82, 0.84),
                    p(0.58, 0.40),
                    p(0.58, 0.14),
                ],
                st,
            ));
            painter.line_segment([p(0.28, 0.66), p(0.72, 0.66)], st);
        }
        SciIcon::Trend => {
            painter.add(Shape::line(
                vec![p(0.12, 0.74), p(0.38, 0.48), p(0.56, 0.60), p(0.86, 0.24)],
                st,
            ));
            painter.add(Shape::line(
                vec![p(0.66, 0.24), p(0.86, 0.24), p(0.86, 0.44)],
                st,
            ));
        }
        SciIcon::Network => {
            let n1 = p(0.24, 0.26);
            let n2 = p(0.24, 0.74);
            let n3 = p(0.76, 0.50);
            painter.line_segment([n1, n3], st);
            painter.line_segment([n2, n3], st);
            painter.line_segment([n1, n2], st);
            for n in [n1, n2, n3] {
                painter.circle_filled(n, sw * 1.5, color);
            }
        }
        SciIcon::Download => {
            painter.line_segment([p(0.50, 0.14), p(0.50, 0.68)], st);
            painter.add(Shape::line(
                vec![p(0.30, 0.48), p(0.50, 0.68), p(0.70, 0.48)],
                st,
            ));
            painter.add(Shape::line(
                vec![p(0.16, 0.68), p(0.16, 0.86), p(0.84, 0.86), p(0.84, 0.68)],
                st,
            ));
        }
        SciIcon::Gear => {
            painter.circle_stroke(c, w * 0.22, st);
            for k in 0..8 {
                let ang = k as f32 * std::f32::consts::FRAC_PI_4;
                let p0 = Pos2::new(c.x + ang.cos() * w * 0.27, c.y + ang.sin() * h * 0.27);
                let p1 = Pos2::new(c.x + ang.cos() * w * 0.40, c.y + ang.sin() * h * 0.40);
                painter.line_segment([p0, p1], st);
            }
        }
        SciIcon::Play => {
            painter.add(Shape::convex_polygon(
                vec![p(0.26, 0.18), p(0.82, 0.50), p(0.26, 0.82)],
                color,
                Stroke::NONE,
            ));
        }
        SciIcon::Compare => {
            painter.line_segment([p(0.16, 0.34), p(0.84, 0.34)], st);
            painter.add(Shape::line(
                vec![p(0.66, 0.18), p(0.84, 0.34), p(0.66, 0.50)],
                st,
            ));
            painter.line_segment([p(0.84, 0.68), p(0.16, 0.68)], st);
            painter.add(Shape::line(
                vec![p(0.34, 0.52), p(0.16, 0.68), p(0.34, 0.84)],
                st,
            ));
        }
        SciIcon::Refresh => {
            painter.circle_stroke(c, w * 0.32, st);
            painter.add(Shape::line(
                vec![p(0.66, 0.14), p(0.84, 0.24), p(0.70, 0.38)],
                st,
            ));
        }
        SciIcon::Folder => {
            painter.add(Shape::line(
                vec![
                    p(0.12, 0.24),
                    p(0.40, 0.24),
                    p(0.48, 0.34),
                    p(0.88, 0.34),
                    p(0.88, 0.82),
                    p(0.12, 0.82),
                    p(0.12, 0.24),
                ],
                st,
            ));
        }
        SciIcon::SidebarToggle => {
            painter.rect_stroke(Rect::from_min_max(p(0.12, 0.18), p(0.88, 0.82)), 2.5, st);
            painter.line_segment([p(0.38, 0.18), p(0.38, 0.82)], st);
        }
        SciIcon::InspectorToggle => {
            painter.rect_stroke(Rect::from_min_max(p(0.12, 0.18), p(0.88, 0.82)), 2.5, st);
            painter.line_segment([p(0.62, 0.18), p(0.62, 0.82)], st);
        }
        SciIcon::Info => {
            painter.circle_stroke(c, w * 0.38, st);
            painter.line_segment([p(0.50, 0.46), p(0.50, 0.74)], st);
            painter.circle_filled(p(0.50, 0.30), sw * 0.9, color);
        }
        SciIcon::Warning => {
            painter.add(Shape::line(
                vec![p(0.50, 0.14), p(0.88, 0.84), p(0.12, 0.84), p(0.50, 0.14)],
                st,
            ));
            painter.line_segment([p(0.50, 0.40), p(0.50, 0.64)], st);
            painter.circle_filled(p(0.50, 0.74), sw * 0.9, color);
        }
    }
}

/// Generate a crisp 32x32 RGBA window icon offline (blue-to-turquoise rounded badge + white waveform).
pub fn generate_window_icon() -> egui::IconData {
    let size = 32usize;
    let mut rgba = vec![0u8; size * size * 4];
    let wf = [
        (3.0_f32, 16.0_f32),
        (9.0, 16.0),
        (13.0, 6.0),
        (17.5, 25.0),
        (22.0, 10.0),
        (25.0, 16.0),
        (29.0, 16.0),
    ];

    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            // Rounded square mask (r = 6)
            let dx = (fx - 16.0).abs() - 10.0;
            let dy = (fy - 16.0).abs() - 10.0;
            let dist = dx.max(0.0).hypot(dy.max(0.0));
            if dist > 6.2 {
                continue;
            }
            let alpha = ((6.2 - dist) * 255.0).clamp(0.0, 255.0) as u8;
            let t = fx / 32.0;
            let mut r = (29.0 + (4.0 - 29.0) * t) as u8;
            let mut g = (78.0 + (120.0 - 78.0) * t) as u8;
            let mut b = (216.0 + (87.0 - 216.0) * t) as u8;

            // Distance to waveform polyline
            let mut min_d = 99.0_f32;
            for seg in wf.windows(2) {
                let (ax, ay) = seg[0];
                let (bx, by) = seg[1];
                let vx = bx - ax;
                let vy = by - ay;
                let len2 = vx * vx + vy * vy;
                let proj = (((fx - ax) * vx + (fy - ay) * vy) / len2).clamp(0.0, 1.0);
                let px = ax + proj * vx;
                let py = ay + proj * vy;
                min_d = min_d.min((fx - px).hypot(fy - py));
            }
            if min_d <= 1.55 {
                let w_blend = (1.65 - min_d).clamp(0.0, 1.0);
                r = (r as f32 + (255.0 - r as f32) * w_blend) as u8;
                g = (g as f32 + (255.0 - g as f32) * w_blend) as u8;
                b = (b as f32 + (255.0 - b as f32) * w_blend) as u8;
            }

            let idx = (y * size + x) * 4;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = alpha;
        }
    }
    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}
