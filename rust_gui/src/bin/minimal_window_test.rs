use eframe::egui;

fn main() -> eframe::Result<()> {
    eprintln!("[MINIMAL-TEST] Starting minimal eframe Glow window...");
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([640.0, 400.0])
            .with_position([120.0, 120.0])
            .with_visible(true)
            .with_active(true)
            .with_title("E-NOSE MINIMAL TEST WINDOW"),
        persist_window: false,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    eframe::run_native(
        "E-NOSE MINIMAL TEST WINDOW",
        options,
        Box::new(|_cc| Ok(Box::new(MinimalApp))),
    )
}

struct MinimalApp;

impl eframe::App for MinimalApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Minimal eframe Glow Test Window");
            ui.label("If you can see this, eframe + Glow works on this system.");
        });
    }
}
