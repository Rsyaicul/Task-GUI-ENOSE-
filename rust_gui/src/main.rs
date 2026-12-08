mod app;
mod backend_bridge;
mod components;
mod icons;
mod models;
mod screenshot;
mod theme;
mod views;

use app::EnoseApp;
use backend_bridge::{find_project_root, gui_log};
use icons::generate_window_icon;

fn main() -> eframe::Result<()> {
    let root = find_project_root();
    gui_log(
        &root,
        "Starting E-NOSE SIGNAL LAB V2.0 Glacier Cobalt & Emerald Workstation (Glow renderer, persist_window=false)...",
    );
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1366.0, 840.0])
            .with_min_inner_size([1024.0, 680.0])
            .with_position([50.0, 36.0])
            .with_visible(true)
            .with_active(true)
            .with_maximized(false)
            .with_icon(generate_window_icon())
            .with_title("E-NOSE SIGNAL LAB V2.0 | Glacier Cobalt & Emerald Workstation (ITS SPS)"),
        persist_window: false,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    let res = eframe::run_native(
        "E-NOSE SIGNAL LAB V2.0",
        options,
        Box::new(|cc| Ok(Box::new(EnoseApp::new(cc)))),
    );
    if let Err(ref e) = res {
        gui_log(&root, &format!("FATAL eframe::run_native error: {}", e));
    } else {
        gui_log(&root, "eframe::run_native exited cleanly.");
    }
    res
}
