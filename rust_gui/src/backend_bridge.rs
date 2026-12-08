use std::env;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::models::{BackendErrorInfo, BackendRequest, BackendResponse};

const REQUEST_TIMEOUT_SECS: u64 = 45;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionState {
    Disconnected,
    Connecting,
    Connected,
    Busy,
    Error(String),
}

pub fn gui_log(root: &Path, msg: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!("[{}][GUI] {}", ts, msg);
    eprintln!("{}", line);
    let log_dir = root.join("results").join("logs");
    let _ = fs::create_dir_all(&log_dir);
    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("gui.log"))
    {
        let _ = writeln!(f, "{}", line);
    }
}

pub struct BackendBridge {
    tx_req: Option<Sender<BackendRequest>>,
    rx_resp: Option<Receiver<BackendResponse>>,
    pub state: ConnectionState,
    pub pending_count: usize,
    pub oldest_pending_at: Option<Instant>,
    next_id: u64,
    pub project_root: PathBuf,
    pub python_exe: String,
    pub backend_script: PathBuf,
}

pub fn find_project_root() -> PathBuf {
    if let Ok(p) = env::var("ENOSE_PROJECT_ROOT") {
        let pb = PathBuf::from(p);
        if pb.join("python").join("backend.py").exists() {
            return pb;
        }
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(p) = cwd.parent() {
            candidates.push(p.to_path_buf());
        }
        if let Some(p) = cwd.parent().and_then(|x| x.parent()) {
            candidates.push(p.to_path_buf());
        }
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        for _ in 0..5 {
            if let Some(c) = cur {
                candidates.push(c.to_path_buf());
                cur = c.parent();
            }
        }
    }
    for c in candidates {
        if c.join("python").join("backend.py").exists() {
            return c;
        }
        let sub = c.join("ENose_SPS_Project");
        if sub.join("python").join("backend.py").exists() {
            return sub;
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn find_python(root: &Path) -> String {
    if let Ok(p) = env::var("ENOSE_PYTHON") {
        if !p.is_empty() {
            return p;
        }
    }
    let win_venv = root.join(".venv").join("Scripts").join("python.exe");
    if win_venv.exists() {
        return win_venv.to_string_lossy().to_string();
    }
    let unix_venv = root.join(".venv").join("bin").join("python");
    if unix_venv.exists() {
        return unix_venv.to_string_lossy().to_string();
    }
    "python".to_string()
}

fn err_resp(req_id: Option<String>, code: &str, msg: String) -> BackendResponse {
    BackendResponse {
        request_id: req_id,
        protocol_version: Some("2.0".into()),
        dataset_generation: None,
        elapsed_ms: None,
        status: "error".into(),
        data: serde_json::Value::Null,
        error: Some(BackendErrorInfo {
            code: code.into(),
            message: msg,
        }),
        warnings: vec![],
    }
}

impl BackendBridge {
    /// Buat bridge tanpa memblokir GUI thread; panggil `connect_async()` setelah frame pertama tampil.
    pub fn new_deferred() -> Self {
        let root = find_project_root();
        let python_exe = find_python(&root);
        let backend_script = root.join("python").join("backend.py");
        gui_log(
            &root,
            &format!(
                "BackendBridge initialized (deferred): root={}, python={}, script={}",
                root.display(),
                python_exe,
                backend_script.display()
            ),
        );
        Self {
            tx_req: None,
            rx_resp: None,
            state: ConnectionState::Disconnected,
            pending_count: 0,
            oldest_pending_at: None,
            next_id: 1,
            project_root: root,
            python_exe,
            backend_script,
        }
    }

    pub fn connect_async(&mut self) {
        self.tx_req = None;
        self.rx_resp = None;
        self.pending_count = 0;
        self.oldest_pending_at = None;

        if !self.backend_script.exists() {
            let msg = format!(
                "Backend script not found: {}",
                self.backend_script.display()
            );
            gui_log(&self.project_root, &msg);
            self.state = ConnectionState::Error(msg);
            return;
        }

        self.state = ConnectionState::Connecting;
        let (tx_req, rx_req) = mpsc::channel::<BackendRequest>();
        let (tx_resp, rx_resp) = mpsc::channel::<BackendResponse>();
        self.tx_req = Some(tx_req);
        self.rx_resp = Some(rx_resp);

        let python_exe = self.python_exe.clone();
        let backend_script = self.backend_script.clone();
        let root = self.project_root.clone();

        thread::spawn(move || {
            gui_log(&root, "Worker thread spawning Python backend...");
            let spawn_res = Command::new(&python_exe)
                .arg(&backend_script)
                .arg("--worker")
                .current_dir(&root)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();

            let mut child = match spawn_res {
                Ok(c) => c,
                Err(e) => {
                    let msg = format!("Failed to start Python ({}): {}", python_exe, e);
                    gui_log(&root, &msg);
                    let _ = tx_resp.send(err_resp(Some("_connect".into()), "SPAWN_FAILED", msg));
                    return;
                }
            };

            let mut stdin = match child.stdin.take() {
                Some(s) => s,
                None => {
                    let _ = tx_resp.send(err_resp(
                        Some("_connect".into()),
                        "PIPE_ERROR",
                        "Failed to open Python stdin".into(),
                    ));
                    let _ = child.kill();
                    return;
                }
            };
            let stdout = match child.stdout.take() {
                Some(s) => s,
                None => {
                    let _ = tx_resp.send(err_resp(
                        Some("_connect".into()),
                        "PIPE_ERROR",
                        "Failed to open Python stdout".into(),
                    ));
                    let _ = child.kill();
                    return;
                }
            };

            // Dedicated stdout line reader so we can enforce recv_timeout per request
            let (tx_line, rx_line) = mpsc::channel::<Result<String, String>>();
            thread::spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    let mut line = String::new();
                    match reader.read_line(&mut line) {
                        Ok(0) => {
                            let _ = tx_line.send(Err("Python worker exited (EOF)".into()));
                            break;
                        }
                        Ok(_) => {
                            if tx_line.send(Ok(line)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx_line.send(Err(format!("stdout read error: {}", e)));
                            break;
                        }
                    }
                }
            });

            gui_log(
                &root,
                "Python backend worker spawned; waiting for requests.",
            );
            for req in rx_req {
                let t0 = Instant::now();
                let line = match serde_json::to_string(&req) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx_resp.send(err_resp(
                            Some(req.request_id),
                            "SERIALIZE_ERROR",
                            e.to_string(),
                        ));
                        continue;
                    }
                };
                if writeln!(stdin, "{}", line).is_err() || stdin.flush().is_err() {
                    let msg = "Python worker stdin closed unexpectedly".to_string();
                    gui_log(&root, &msg);
                    let _ = tx_resp.send(err_resp(Some(req.request_id), "WORKER_BROKEN_PIPE", msg));
                    break;
                }

                match rx_line.recv_timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS)) {
                    Ok(Ok(resp_line)) => {
                        match serde_json::from_str::<BackendResponse>(&resp_line) {
                            Ok(r) => {
                                gui_log(
                                    &root,
                                    &format!(
                                        "req={} status={} elapsed={}ms",
                                        req.request_id,
                                        r.status,
                                        t0.elapsed().as_millis()
                                    ),
                                );
                                let _ = tx_resp.send(r);
                            }
                            Err(e) => {
                                let msg = format!("Invalid JSON from Python: {}", e);
                                gui_log(&root, &msg);
                                let _ = tx_resp.send(err_resp(
                                    Some(req.request_id),
                                    "JSON_PARSE_ERROR",
                                    msg,
                                ));
                            }
                        }
                    }
                    Ok(Err(eof_msg)) => {
                        gui_log(&root, &eof_msg);
                        let _ = tx_resp.send(err_resp(Some(req.request_id), "WORKER_EOF", eof_msg));
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        let msg = format!(
                            "Request '{}' timed out after {}s",
                            req.request_id, REQUEST_TIMEOUT_SECS
                        );
                        gui_log(&root, &msg);
                        let _ = tx_resp.send(err_resp(Some(req.request_id), "TIMEOUT", msg));
                        let _ = child.kill();
                        break;
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        let _ = tx_resp.send(err_resp(
                            Some(req.request_id),
                            "WORKER_EOF",
                            "Reader thread disconnected".into(),
                        ));
                        break;
                    }
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        });
    }

    pub fn send(&mut self, action: &str, parameters: serde_json::Value) -> Option<String> {
        self.send_with_gen(action, parameters, None)
    }

    pub fn send_with_gen(
        &mut self,
        action: &str,
        parameters: serde_json::Value,
        dataset_generation: Option<u64>,
    ) -> Option<String> {
        let req_id = format!("{}-{}", action, self.next_id);
        self.next_id += 1;
        if let Some(tx) = &self.tx_req {
            let req = BackendRequest {
                request_id: req_id.clone(),
                action: action.to_string(),
                dataset_generation,
                parameters,
            };
            if tx.send(req).is_ok() {
                self.pending_count += 1;
                if self.oldest_pending_at.is_none() {
                    self.oldest_pending_at = Some(Instant::now());
                }
                if !matches!(self.state, ConnectionState::Connecting) {
                    self.state = ConnectionState::Busy;
                }
                return Some(req_id);
            }
        }
        self.state = ConnectionState::Error("Backend worker is not connected".into());
        None
    }

    pub fn poll(&mut self) -> Vec<BackendResponse> {
        let mut out = Vec::new();
        if let Some(rx) = &self.rx_resp {
            while let Ok(resp) = rx.try_recv() {
                if self.pending_count > 0 {
                    self.pending_count -= 1;
                }
                if self.pending_count == 0 {
                    self.oldest_pending_at = None;
                }
                if resp.status == "error" {
                    if let Some(e) = &resp.error {
                        if matches!(
                            e.code.as_str(),
                            "WORKER_BROKEN_PIPE"
                                | "WORKER_EOF"
                                | "SPAWN_FAILED"
                                | "TIMEOUT"
                                | "PIPE_ERROR"
                        ) {
                            self.state = ConnectionState::Error(e.message.clone());
                        }
                    }
                } else if matches!(self.state, ConnectionState::Connecting) {
                    self.state = ConnectionState::Connected;
                }
                out.push(resp);
            }
        }
        if self.pending_count == 0
            && matches!(
                self.state,
                ConnectionState::Busy | ConnectionState::Connecting
            )
            && !out.is_empty()
        {
            self.state = ConnectionState::Connected;
        }
        out
    }
}
