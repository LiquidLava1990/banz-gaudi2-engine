//! Muse-Glimmer 1.5 image input (`BANZ_CORE_MG_VISION=1`, off by default; the runner reads the same switch).
//!
//! The HTTP layer hands user `image_url` parts over as `data:` URLs. Before the chat template runs, each one becomes a
//! marker text part ([`marked_request`]); after it, every marker is a span of its own ([`split_markers`]) and the
//! marker's tokens become one image token 200092 ([`seat_placeholders`]). [`attach`] then decodes each image, resizes
//! it the way Astra 42C's tower expects ([`resize_grid`], Lanczos), cuts it into 14x14 patches of 1176 BF16 values (two
//! equal temporal frames x 3 channels), expands each 200092 to one position per merged 2x2 patch block, and writes the
//! runner's stage file (`BANZMGV1`, read by `tools/banz_mg_vision.hpp`). The runner request then carries
//! `vision_stage` and no `token_types`, and every prefix reuse tier stops at the first image
//! (`dsv41_media::apply_to_runner_request`). DeepSeek V4.1 images (129264, merge 3, 588 values a patch) stay with
//! `dsv41_media` and `dsv41_vision`, untouched.
//!
//! Refusals (HTTP 400 through `request_check`): an image while the switch is off, an image while the sidecar folder
//! (`BANZ_MG_VISION_DIR`, the runner's `--vision-dir`) is unset or incomplete, an image outside a user turn, a URL
//! that is not `data:image/...;base64`, more than [`MAX_IMAGES`] images, and text holding the reserved marker.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use base64::Engine as _;
use resin_http::ConversationRequest;
use resin_recipe::{Prompt, PromptSpan};
use serde_json::Value;

use crate::dsv41_media::VisionStage;
use crate::model_registry::ModelSpec;

/// Served model ids that take Muse-Glimmer images (`--model`).
pub const MODEL_IDS: &[&str] = &["muse_glimmer_1.5_30b"];
pub const IMAGE_TOKEN_ID: u32 = 200_092;
pub const PATCH: usize = 14;
pub const TEMPORAL: usize = 2;
pub const CHANNELS: usize = 3;
pub const MERGE: usize = 2;
/// 14 x 14 x 3 x 2: the tower's `patch_dim` (vit.cfg `patch_temporal=2`).
pub const VALUES_PER_PATCH: usize = TEMPORAL * CHANNELS * PATCH * PATCH;
/// Merged tokens of one image at most (vit.cfg `max_image_tokens`).
pub const MAX_IMAGE_TOKENS: usize = 4096;
/// Images of one request at most (`kMostImages` in `tools/banz_mg_vision.hpp`).
pub const MAX_IMAGES: usize = 32;
pub const STAGE_MAGIC: &[u8; 8] = b"BANZMGV1";
/// Stands for one image between the template and the tokenizer; text holding it is refused.
pub const MARKER: &str = "\u{F8FF}banz-mg-image\u{F8FF}";
pub const SWITCH: &str = "BANZ_CORE_MG_VISION";
pub const SIDECAR_DIR: &str = "BANZ_MG_VISION_DIR";
pub const STAGE_DIR: &str = "BANZ_MG_VISION_STAGE_DIR";
/// The files Astra 42C's tower checks before it loads (`Weights` in `banz_mg_vision_tower.hpp`).
const SIDECAR_FILES: [&str; 5] = ["vit.cfg", "manifest.tsv", "source_names.tsv", "weights.bf16", "SHA256SUMS"];
const STAGE_HEADER_BYTES: usize = 8 + 7 * 4;

const _: () = assert!(VALUES_PER_PATCH == 1176);

/// Whether this server takes Muse-Glimmer images, read once at start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Vision {
    Off,
    /// The switch is on but the sidecar is not there: why.
    Missing(String),
    On,
}

/// The state for a switch value and a sidecar folder (`None`: unset).
pub fn vision_from(switch: Option<&str>, sidecar: Option<&Path>) -> Vision {
    if switch.map(str::trim) != Some("1") {
        return Vision::Off;
    }
    let Some(dir) = sidecar.filter(|d| !d.as_os_str().is_empty()) else {
        return Vision::Missing(format!(
            "{SWITCH}=1 but {SIDECAR_DIR} is unset; set it to the folder the runner gets as --vision-dir"
        ));
    };
    match SIDECAR_FILES.iter().find(|f| !dir.join(f).is_file()) {
        Some(file) => Vision::Missing(format!("{} has no {file}; place Astra 42C's sidecar there", dir.display())),
        None => Vision::On,
    }
}

/// This process's state, from `BANZ_CORE_MG_VISION` and `BANZ_MG_VISION_DIR` at first use.
pub fn vision() -> &'static Vision {
    static STATE: OnceLock<Vision> = OnceLock::new();
    STATE.get_or_init(|| {
        let switch = std::env::var(SWITCH).ok();
        let dir = std::env::var_os(SIDECAR_DIR).map(PathBuf::from);
        vision_from(switch.as_deref(), dir.as_deref())
    })
}

pub fn is_mg_model(model_id: &str) -> bool {
    MODEL_IDS.contains(&model_id)
}

pub fn is_mg_spec(spec: &ModelSpec) -> bool {
    is_mg_model(&spec.model_id)
}

/// True when the served model is Muse-Glimmer and its images are on.
pub fn takes_images(spec: &ModelSpec) -> bool {
    is_mg_spec(spec) && *vision() == Vision::On
}

fn refusal(state: &Vision) -> Option<String> {
    let model = MODEL_IDS[0];
    match state {
        Vision::On => None,
        Vision::Off => Some(format!(
            "image input is off for {model}: start the server and its runner with {SWITCH}=1 and \
             {SIDECAR_DIR}=<pack>/vision (the runner's --vision-dir)"
        )),
        Vision::Missing(why) => Some(format!("image input for {model} is missing its vision sidecar: {why}")),
    }
}

fn is_image_part(part: &Value) -> bool {
    part.get("type").and_then(Value::as_str) == Some("image_url")
}

fn content_parts(message: &Value) -> &[Value] {
    message.get("content").and_then(Value::as_array).map_or(&[][..], Vec::as_slice)
}

fn has_image_parts(req: &ConversationRequest) -> bool {
    req.messages.iter().any(|m| content_parts(m).iter().any(is_image_part))
}

/// `image_url` URLs in prompt order; an image outside a user turn is refused.
pub fn image_urls(req: &ConversationRequest) -> Result<Vec<&str>, String> {
    let mut urls = Vec::new();
    for message in &req.messages {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("user");
        for part in content_parts(message).iter().filter(|p| is_image_part(p)) {
            if role != "user" {
                return Err(format!("{} takes images in user turns only, found one in a {role} turn", MODEL_IDS[0]));
            }
            let url = part["image_url"]["url"].as_str().ok_or("an image_url part has no url string")?;
            urls.push(url);
        }
    }
    Ok(urls)
}

fn text_holds_marker(req: &ConversationRequest) -> bool {
    let part_holds = |p: &Value| p.get("text").and_then(Value::as_str).is_some_and(|t| t.contains(MARKER));
    req.messages.iter().any(|m| match m.get("content") {
        Some(Value::String(s)) => s.contains(MARKER),
        Some(Value::Array(parts)) => parts.iter().any(part_holds),
        _ => false,
    })
}

/// `request_check`: an image request this server cannot take now is refused before it queues (HTTP 400).
pub fn check_request(spec: &ModelSpec, req: &ConversationRequest) -> Result<(), String> {
    if !is_mg_spec(spec) {
        return Ok(());
    }
    check_request_with(vision(), req)
}

pub fn check_request_with(state: &Vision, req: &ConversationRequest) -> Result<(), String> {
    let urls = image_urls(req)?;
    if urls.is_empty() {
        return Ok(());
    }
    if let Some(why) = refusal(state) {
        return Err(why);
    }
    if urls.len() > MAX_IMAGES {
        return Err(format!("{} images in one request; {} takes at most {MAX_IMAGES}", urls.len(), MODEL_IDS[0]));
    }
    if let Some(i) = urls.iter().position(|u| !u.starts_with("data:image/")) {
        return Err(format!("image {}: only data:image/...;base64 URLs are taken", i + 1));
    }
    if text_holds_marker(req) {
        return Err("message text holds the reserved image marker (U+F8FF banz-mg-image U+F8FF)".to_string());
    }
    Ok(())
}

/// The request the chat template renders: each image part a marker text part. Borrowed for every other request.
pub fn marked_request<'a>(spec: &ModelSpec, req: &'a ConversationRequest) -> Cow<'a, ConversationRequest> {
    if !is_mg_spec(spec) {
        return Cow::Borrowed(req);
    }
    mark_images(req)
}

fn mark_images(req: &ConversationRequest) -> Cow<'_, ConversationRequest> {
    if !has_image_parts(req) {
        return Cow::Borrowed(req);
    }
    let mut marked = req.clone();
    let parts = marked.messages.iter_mut().filter_map(|m| m.get_mut("content").and_then(Value::as_array_mut));
    for part in parts.flatten().filter(|p| is_image_part(p)) {
        *part = serde_json::json!({"type": "text", "text": MARKER});
    }
    Cow::Owned(marked)
}

/// The rendered prompt with every marker a text span of its own, so its tokens can be found by span.
pub fn split_markers(spec: &ModelSpec, prompt: Prompt) -> Prompt {
    if !is_mg_spec(spec) {
        return prompt;
    }
    split_marker_spans(prompt)
}

fn split_marker_spans(mut prompt: Prompt) -> Prompt {
    let holds = |s: &PromptSpan| matches!(s, PromptSpan::Text(t) if t.contains(MARKER));
    if !prompt.spans.iter().any(holds) {
        return prompt;
    }
    for span in std::mem::take(&mut prompt.spans) {
        match span {
            PromptSpan::Text(text) if text.contains(MARKER) => push_split(&mut prompt.spans, &text),
            other => prompt.spans.push(other),
        }
    }
    prompt
}

fn push_split(out: &mut Vec<PromptSpan>, text: &str) {
    for (i, piece) in text.split(MARKER).enumerate() {
        if i > 0 {
            out.push(PromptSpan::Text(MARKER.into()));
        }
        if !piece.is_empty() {
            out.push(PromptSpan::Text(piece.to_owned()));
        }
    }
}

/// The encoded prompt with each marker span's tokens (`offsets`, one pair a span) replaced by one image token.
pub fn seat_placeholders(
    spec: &ModelSpec,
    prompt: &Prompt,
    offsets: &[(usize, usize)],
    ids: Vec<u32>,
) -> Result<Vec<u32>, String> {
    if !is_mg_spec(spec) {
        return Ok(ids);
    }
    seat_marker_spans(prompt, offsets, ids)
}

fn is_marker(span: &PromptSpan) -> bool {
    matches!(span, PromptSpan::Text(t) if &**t == MARKER)
}

fn seat_marker_spans(prompt: &Prompt, offsets: &[(usize, usize)], ids: Vec<u32>) -> Result<Vec<u32>, String> {
    if !prompt.spans.iter().any(is_marker) {
        return Ok(ids);
    }
    if offsets.len() != prompt.spans.len() {
        return Err("image markers: the tokenizer gave no token offsets for every prompt span".to_string());
    }
    let mut out = Vec::with_capacity(ids.len());
    let mut at = 0usize;
    for (_, &(start, end)) in prompt.spans.iter().zip(offsets).filter(|(s, _)| is_marker(s)) {
        if start < at || end <= start || end > ids.len() {
            return Err(format!("image marker tokens [{start}, {end}) do not lie inside the prompt"));
        }
        out.extend_from_slice(&ids[at..start]);
        out.push(IMAGE_TOKEN_ID);
        at = end;
    }
    out.extend_from_slice(&ids[at..]);
    Ok(out)
}

/// One image for the tower: its patch grid (unmerged, both even), its BF16 patches and its first prompt position.
#[derive(Clone, Debug, PartialEq)]
pub struct MgImage {
    pub start: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub patches: Vec<u16>,
}

impl MgImage {
    /// Prompt positions it takes: one per merged 2x2 patch block.
    pub fn tokens(&self) -> usize {
        (self.grid_h / MERGE) * (self.grid_w / MERGE)
    }
}

/// Engine input: expanded ids and the images in prompt order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MgVisionInput {
    pub tokens: Vec<u32>,
    pub images: Vec<MgImage>,
}

impl MgVisionInput {
    pub fn first_image(&self) -> usize {
        self.images.first().map_or(self.tokens.len(), |i| i.start)
    }
}

/// `resize_grid` of the tower: unmerged patches (rows, columns) for an image of `height` x `width` pixels.
pub fn resize_grid(height: usize, width: usize) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("empty image".to_string());
    }
    let budget = MAX_IMAGE_TOKENS as f64;
    let (mut h, mut w) = (height as f64 / 28.0, width as f64 / 28.0);
    let ratio = w / h;
    if h * w > budget {
        h = (budget / ratio).sqrt();
        w = h * ratio;
    }
    let mut best = None;
    let mut error = f64::INFINITY;
    for (i, j) in [h.floor(), h.ceil()].into_iter().flat_map(|i| [(i, w.floor()), (i, w.ceil())]) {
        if i < 1.0 || j < 1.0 || i * j > budget {
            continue;
        }
        let e = (i / j - height as f64 / width as f64).abs();
        if e < error {
            error = e;
            best = Some((2 * i as usize, 2 * j as usize));
        }
    }
    best.ok_or_else(|| "image aspect ratio exceeds the image token budget".to_string())
}

/// `to_bf16` of the tower: round to nearest even.
pub fn to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn normalized_bf16(v: u8) -> u16 {
    to_bf16((f32::from(v) / 255.0 - 0.5) / 0.5)
}

/// `patchify_rgb8` of the tower as BF16: RGB8 pixels of `grid_h * 14` x `grid_w * 14` to patches in row major
/// order, each `[temporal][channel][y][x]` with both temporal frames the same picture.
pub fn patches_bf16(rgb: &[u8], grid_h: usize, grid_w: usize) -> Result<Vec<u16>, String> {
    let n = grid_h * grid_w;
    if rgb.len() != n * PATCH * PATCH * CHANNELS {
        return Err(format!("RGB buffer of {} bytes is not a {grid_h}x{grid_w} patch grid", rgb.len()));
    }
    let mut out = Vec::with_capacity(n * VALUES_PER_PATCH);
    for p in 0..n {
        push_patch(&mut out, rgb, grid_w, p);
    }
    Ok(out)
}

fn push_patch(out: &mut Vec<u16>, rgb: &[u8], grid_w: usize, p: usize) {
    const FRAME: usize = CHANNELS * PATCH * PATCH;
    let (py, px) = (p / grid_w, p % grid_w);
    let first = out.len();
    for c in 0..CHANNELS {
        for y in 0..PATCH {
            let row = ((py * PATCH + y) * grid_w * PATCH + px * PATCH) * CHANNELS + c;
            out.extend((0..PATCH).map(|x| normalized_bf16(rgb[row + x * CHANNELS])));
        }
    }
    for _ in 1..TEMPORAL {
        out.extend_from_within(first..first + FRAME);
    }
}

fn decode_data_url(url: &str) -> Result<image::RgbImage, String> {
    let (head, data) = url.split_once(',').ok_or("image data URL without a comma")?;
    if !head.starts_with("data:image/") || !head.ends_with(";base64") {
        let shown: String = head.chars().take(48).collect();
        return Err(format!("image URL must be data:image/...;base64, got {shown:?}"));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.trim())
        .map_err(|e| format!("image base64: {e}"))?;
    let img = image::load_from_memory(&bytes).map_err(|e| format!("image could not be decoded: {e}"))?;
    Ok(img.to_rgb8())
}

/// Decodes, resizes (Lanczos, the tower's grid) and cuts one image into patches; `start` is set by [`expand`].
pub fn prepare_image(url: &str) -> Result<MgImage, String> {
    let rgb = decode_data_url(url)?;
    let (grid_h, grid_w) = resize_grid(rgb.height() as usize, rgb.width() as usize)?;
    let (w, h) = ((grid_w * PATCH) as u32, (grid_h * PATCH) as u32);
    let resized = image::imageops::resize(&rgb, w, h, image::imageops::FilterType::Lanczos3);
    let patches = patches_bf16(resized.as_raw(), grid_h, grid_w)?;
    Ok(MgImage { start: 0, grid_h, grid_w, patches })
}

/// One image a placeholder id, each expanded in place to [`MgImage::tokens`] image tokens.
pub fn expand(prompt_ids: &[u32], images: Vec<MgImage>) -> Result<MgVisionInput, String> {
    let count = prompt_ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    if count != images.len() {
        return Err(format!("found {count} image placeholders but got {} images", images.len()));
    }
    let mut input = MgVisionInput::default();
    let mut images = images.into_iter();
    for &tok in prompt_ids {
        if tok != IMAGE_TOKEN_ID {
            input.tokens.push(tok);
            continue;
        }
        let mut image = images.next().ok_or("image count changed while expanding")?;
        image.start = input.tokens.len();
        input.tokens.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, image.tokens()));
        input.images.push(image);
    }
    Ok(input)
}

/// Runner hand-off file, little endian (format in `tools/banz_mg_vision.hpp`): magic, n_tokens, n_images, image token,
/// patch, temporal, merge and values a patch as u32, then per image start, grid_h, grid_w as u32 and its BF16 patches.
pub fn stage_bytes(input: &MgVisionInput) -> Vec<u8> {
    let u32le = |v: usize| (v as u32).to_le_bytes();
    let body: usize = input.images.iter().map(|i| 12 + 2 * i.patches.len()).sum();
    let mut out = Vec::with_capacity(STAGE_HEADER_BYTES + body);
    out.extend_from_slice(STAGE_MAGIC);
    let header = [input.tokens.len(), input.images.len(), IMAGE_TOKEN_ID as usize, PATCH, TEMPORAL, MERGE, VALUES_PER_PATCH];
    for v in header {
        out.extend(u32le(v));
    }
    for image in &input.images {
        for v in [image.start, image.grid_h, image.grid_w] {
            out.extend(u32le(v));
        }
        out.extend(image.patches.iter().flat_map(|p| p.to_le_bytes()));
    }
    out
}

/// Folder for the per request hand-off files (`BANZ_MG_VISION_STAGE_DIR`, else the temp dir); the runner reads them.
pub fn stage_dir() -> PathBuf {
    std::env::var_os(STAGE_DIR)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("banz_mg_vision"))
}

/// Writes the hand-off file for request `req_num` under `dir`; it is removed when the request ends.
pub fn write_stage(input: &MgVisionInput, dir: &Path, req_num: u64) -> Result<VisionStage, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("vision stage folder {}: {e}", dir.display()))?;
    let path = dir.join(format!("req_{}_{req_num}.mgvis", std::process::id()));
    std::fs::write(&path, stage_bytes(input)).map_err(|e| format!("vision stage file {}: {e}", path.display()))?;
    Ok(VisionStage { path, token_types: Vec::new(), first_image: input.first_image() })
}

/// Server hook after tokenizing: Muse-Glimmer image requests get expanded ids and a stage file; every other request
/// keeps its ids.
pub async fn attach(
    spec: &ModelSpec,
    req: &ConversationRequest,
    prompt_ids: Vec<u32>,
    req_num: u64,
) -> Result<(Vec<u32>, Option<VisionStage>), String> {
    if !is_mg_spec(spec) {
        return Ok((prompt_ids, None));
    }
    let urls: Vec<String> = image_urls(req)?.into_iter().map(str::to_owned).collect();
    if urls.is_empty() {
        return Ok((prompt_ids, None));
    }
    if let Some(why) = refusal(vision()) {
        return Err(why);
    }
    tokio::task::spawn_blocking(move || {
        let images = urls.iter().map(|u| prepare_image(u)).collect::<Result<Vec<_>, _>>()?;
        let input = expand(&prompt_ids, images)?;
        let stage = write_stage(&input, &stage_dir(), req_num)?;
        Ok((input.tokens, Some(stage)))
    })
    .await
    .map_err(|e| format!("image preparation task failed: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn png_data_url(width: u32, height: u32) -> String {
        let mut out = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(width, height, image::Rgb([30, 120, 200]))
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(out.into_inner()))
    }

    fn request(messages: Value) -> ConversationRequest {
        serde_json::from_value(json!({
            "id": "t", "model": "muse_glimmer_1.5_30b", "messages": messages, "tools": [], "max_output_tokens": null,
            "temperature": 0.0, "top_p": 1.0, "top_k": null, "seed": null, "logprobs": false, "top_logprobs": 0,
            "prompt_logprobs": false, "routed_dp_rank": null, "stop": [], "reasoning_effort": null, "extra": {}
        }))
        .unwrap()
    }

    fn image_request(url: &str) -> ConversationRequest {
        request(json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": url}}
            ]}
        ]))
    }

    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mg_vision_test_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn geometry_matches_the_tower() {
        assert_eq!(VALUES_PER_PATCH, 1176);
        assert_eq!(resize_grid(600, 600).unwrap(), (42, 42));
        assert_eq!(resize_grid(28, 28).unwrap(), (2, 2));
        assert_eq!(resize_grid(10, 10).unwrap(), (2, 2));
        let (h, w) = resize_grid(5000, 5000).unwrap();
        assert_eq!((h, w), (128, 128));
        assert!((h / MERGE) * (w / MERGE) <= MAX_IMAGE_TOKENS);
        assert!(resize_grid(0, 5).is_err());
        assert_eq!((to_bf16(1.0), to_bf16(-1.0)), (0x3f80, 0xbf80));
        assert_eq!((normalized_bf16(255), normalized_bf16(0)), (0x3f80, 0xbf80));
    }

    #[test]
    fn patches_are_row_major_temporal_channel_y_x() {
        let (gh, gw) = (2, 2);
        let mut rgb = vec![0u8; gh * gw * PATCH * PATCH * CHANNELS];
        rgb[0] = 255; // pixel (0, 0), red
        rgb[PATCH * CHANNELS + 1] = 255; // pixel (0, 14), the first of patch 1: its green
        let p = patches_bf16(&rgb, gh, gw).unwrap();
        assert_eq!(p.len(), gh * gw * VALUES_PER_PATCH);
        let frame = CHANNELS * PATCH * PATCH;
        assert_eq!(p[0], 0x3f80, "patch 0, frame 0, red, y 0, x 0");
        assert_eq!(p[..frame], p[frame..2 * frame], "the second temporal frame repeats the first");
        assert_eq!(p[VALUES_PER_PATCH + PATCH * PATCH], 0x3f80, "patch 1, frame 0, green, y 0, x 0");
        assert!(patches_bf16(&rgb[1..], gh, gw).is_err());
    }

    #[test]
    fn expand_and_stage_file_follow_the_runner_format() {
        let image = MgImage { start: 0, grid_h: 2, grid_w: 4, patches: vec![7; 8 * VALUES_PER_PATCH] };
        let input = expand(&[5, IMAGE_TOKEN_ID, 6], vec![image]).unwrap();
        assert_eq!(input.tokens, [5, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 6]);
        assert_eq!(input.first_image(), 1);
        assert!(expand(&[5, 6], input.images.clone()).is_err());
        let bytes = stage_bytes(&input);
        assert_eq!(&bytes[..8], STAGE_MAGIC);
        let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let header: Vec<u32> = (0..7).map(|k| u32_at(8 + 4 * k)).collect();
        assert_eq!(header, [4, 1, IMAGE_TOKEN_ID, 14, 2, 2, 1176]);
        assert_eq!((u32_at(36), u32_at(40), u32_at(44)), (1, 2, 4));
        assert_eq!(bytes.len(), STAGE_HEADER_BYTES + 12 + 2 * 8 * VALUES_PER_PATCH);
        let dir = test_dir("stage");
        let stage = write_stage(&input, &dir, 1).unwrap();
        assert!(stage.token_types.is_empty() && stage.first_image == 1);
        assert_eq!(std::fs::read(&stage.path).unwrap(), bytes);
        let path = stage.path.clone();
        drop(stage);
        assert!(!path.exists(), "stage file is removed when the request ends");
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn switch_and_sidecar_decide_the_state() {
        assert_eq!(vision_from(None, None), Vision::Off);
        assert_eq!(vision_from(Some("0"), None), Vision::Off);
        let Vision::Missing(why) = vision_from(Some("1"), None) else { panic!("missing dir") };
        assert!(why.contains(SIDECAR_DIR), "{why}");
        let dir = test_dir("sidecar");
        let Vision::Missing(why) = vision_from(Some("1"), Some(&dir)) else { panic!("empty dir") };
        assert!(why.contains("vit.cfg"), "{why}");
        for f in SIDECAR_FILES {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        assert_eq!(vision_from(Some("1"), Some(&dir)), Vision::On);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn image_requests_are_refused_by_name_unless_on() {
        let url = png_data_url(64, 48);
        let text = request(json!([{"role": "user", "content": "hi"}]));
        assert_eq!(check_request_with(&Vision::Off, &text), Ok(()));
        let off = check_request_with(&Vision::Off, &image_request(&url)).unwrap_err();
        assert!(off.contains("BANZ_CORE_MG_VISION=1") && off.contains(SIDECAR_DIR), "{off}");
        let missing = check_request_with(&Vision::Missing("no vit.cfg".into()), &image_request(&url)).unwrap_err();
        assert!(missing.contains("missing its vision sidecar"), "{missing}");
        assert_eq!(check_request_with(&Vision::On, &image_request(&url)), Ok(()));
        assert!(check_request_with(&Vision::On, &image_request("https://x/y.png")).is_err());
        let in_assistant = request(json!([{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": url}}]}]));
        assert!(check_request_with(&Vision::On, &in_assistant).unwrap_err().contains("user turns only"));
        let marker = request(json!([{"role": "user", "content": [
            {"type": "text", "text": format!("x{MARKER}")}, {"type": "image_url", "image_url": {"url": url}}
        ]}]));
        assert!(check_request_with(&Vision::On, &marker).unwrap_err().contains("reserved image marker"));
    }

    #[test]
    fn markers_become_one_image_token_each() {
        let url = png_data_url(64, 48);
        let req = image_request(&url);
        let marked = mark_images(&req);
        assert_eq!(marked.messages[1]["content"][1], json!({"type": "text", "text": MARKER}));
        let text = request(json!([{"role": "user", "content": "hi"}]));
        assert!(matches!(mark_images(&text), Cow::Borrowed(_)));
        let mut prompt = Prompt::new();
        prompt.special("<s>").text(format!("look\n{MARKER}\nnow"));
        let split = split_marker_spans(prompt);
        assert_eq!(split.spans.len(), 4);
        assert!(is_marker(&split.spans[2]));
        let offsets = [(0, 1), (1, 3), (3, 6), (6, 8)];
        let ids = seat_marker_spans(&split, &offsets, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(ids, [1, 2, 3, IMAGE_TOKEN_ID, 7, 8]);
        assert!(seat_marker_spans(&split, &offsets[..3], vec![1, 2, 3]).is_err());
    }

    #[test]
    fn a_decoded_image_expands_to_its_merged_grid() {
        let image = prepare_image(&png_data_url(64, 48)).unwrap();
        assert_eq!((image.grid_h, image.grid_w), resize_grid(48, 64).unwrap());
        assert_eq!(image.patches.len(), image.grid_h * image.grid_w * VALUES_PER_PATCH);
        let input = expand(&[9, IMAGE_TOKEN_ID], vec![image.clone()]).unwrap();
        assert_eq!(input.tokens.len(), 1 + image.tokens());
        assert!(prepare_image("data:image/png,abc").is_err());
    }
}
