use anyhow::{bail, Result};
use lineside_edge::{Config, Node};
use std::path::PathBuf;
use std::sync::mpsc::channel;

const USAGE: &str = "\
lineside-edge: visual part inspection at the edge

USAGE:
    lineside-edge --config <FILE>    run with a config file
    lineside-edge --demo             synthetic conveyor + mock model, no camera or key needed

OPTIONS:
    --bind <ADDR>                 override api.bind, e.g. 0.0.0.0:7480 for a phone on the LAN
    -h, --help                    show this help

ENVIRONMENT:
    ROBOFLOW_API_KEY              Roboflow API key (inference and dataset upload)
    LINESIDE_API_TOKEN               if set, write endpoints need `Authorization: Bearer <token>`
    RUST_LOG                      log level, default `info`
";

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut args = std::env::args().skip(1);
    let mut config: Option<Config> = None;
    let mut bind: Option<String> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" | "-c" => {
                let Some(p) = args.next() else {
                    bail!("--config needs a file")
                };
                config = Some(Config::load(&PathBuf::from(p))?);
            }
            "--demo" => config = Some(Config::demo()),
            "--bind" => bind = args.next(),
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument `{other}`\n\n{USAGE}"),
        }
    }
    let Some(mut cfg) = config else {
        print!("{USAGE}");
        std::process::exit(2);
    };
    if let Some(b) = bind {
        cfg.api.bind = b;
    }

    let node = Node::start(cfg)?;
    log::info!("dashboard: http://{}/", node.api_addr);

    // Block the main thread until Ctrl+C; no polling.
    let (tx, rx) = channel();
    ctrlc::set_handler(move || {
        let _ = tx.send(());
    })?;
    let _ = rx.recv();
    log::info!("shutting down");
    node.stop();
    Ok(())
}
