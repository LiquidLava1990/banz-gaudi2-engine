//! Every server start in deploy/ names its repetition guard window: the core default is 0 (off), so a start that
//! leaves it out runs its model with no loop guard. The windows per model are the owner's ruling of 12-23.

use std::fs;
use std::path::{Path, PathBuf};

const SERVE_MARK: &str = "--serve --live";
const WINDOW_FLAG: &str = "--max-repeat-window";
/// (text of the start's `--model` argument, window it must name)
const RULED_WINDOWS: [(&str, usize); 3] = [("glm53_flash", 64), ("qwen4_35b_a3b", 512), ("\"$MODEL_NAME\"", 512)];

fn deploy_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("deploy")
}

fn shell_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            shell_files(&path, out);
        } else if path.extension().is_some_and(|x| x == "sh") {
            out.push(path);
        }
    }
}

/// The start command from its `--serve --live` line to the end of its function (a line that is `}` or blank).
fn start_blocks(text: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    for (i, _) in lines.iter().enumerate().filter(|(_, l)| l.contains(SERVE_MARK)) {
        let end = (i + 1..lines.len())
            .find(|&j| matches!(lines[j].trim(), "}" | "") || lines[j].contains(SERVE_MARK))
            .unwrap_or(lines.len());
        blocks.push((i + 1, lines[i..end].join("\n")));
    }
    blocks
}

fn arg_after(block: &str, flag: &str) -> Option<String> {
    let mut words = block.split_whitespace();
    words.find(|w| *w == flag)?;
    // A bash array start ends its last word with the array's closing paren.
    words.next().map(|w| w.trim_end_matches(')').to_owned())
}

#[test]
fn every_server_start_names_its_repeat_window() {
    let mut files = Vec::new();
    shell_files(&deploy_dir(), &mut files);
    let mut starts = 0usize;
    for file in &files {
        let text = fs::read_to_string(file).unwrap_or_else(|e| panic!("read {}: {e}", file.display()));
        for (line, block) in start_blocks(&text) {
            starts += 1;
            let at = format!("{}:{line}", file.display());
            let window = arg_after(&block, WINDOW_FLAG)
                .unwrap_or_else(|| panic!("{at}: server start names no {WINDOW_FLAG} (core default is 0, no guard)"));
            let window: usize = window.parse().unwrap_or_else(|_| panic!("{at}: {WINDOW_FLAG} {window} is not a number"));
            let model = arg_after(&block, "--model").unwrap_or_else(|| panic!("{at}: server start names no --model"));
            let ruled = RULED_WINDOWS.iter().find(|(m, _)| *m == model).map(|(_, w)| *w);
            assert_eq!(Some(window), ruled, "{at}: model {model} must name its ruled window");
        }
    }
    assert!(starts >= RULED_WINDOWS.len(), "found {starts} server starts in deploy/, expected at least {}", RULED_WINDOWS.len());
}
