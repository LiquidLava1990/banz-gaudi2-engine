//! Keeps an open chat alive when the runner process restarts under it (`BANZ_RESUME_AFTER_RESTART=1`, default off).
//!
//! The chat's reader drains every token the dead runner delivered, then the same request is sent once more to the new
//! runner with those tokens appended to the prompt. Everything behind the reader (text decoding, stop strings, tool
//! calls, repetition guard) keeps its state and sees one unbroken token stream. A chat is continued at most once.

use std::future::Future;
use std::pin::Pin;

use tokio::sync::OwnedSemaphorePermit;

use crate::runner_bridge::{
    RunnerBridge, RunnerEventStats, RunnerGenerateRequest, RunnerStreamHandle, RunnerTokenEvent,
    is_runner_poison_error,
};

/// Errors of a failed card step. The card is usually gone for good after one, and the next request finds out.
const STEP_FAILURE_MARKERS: [&str; 5] = [
    "forward_",
    "commit_verify_rollback",
    "run_direct_fused_spec_cycle failed",
    "run_spec_megachain_k1_cycle failed",
    "reset_single_slot",
];

/// Odd constant that spreads the token count over the seed, so a continued chat does not draw its first numbers again.
const SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

type Reopened = Result<(RunnerStreamHandle, RunnerTokenEvent), String>;

/// The new runner's answer to a continued chat, still on its way.
struct Reopening {
    answer: Pin<Box<dyn Future<Output = Reopened> + Send>>,
    /// What the client gets when the chat cannot be continued.
    original: RunnerTokenEvent,
}

/// One chat's token stream that outlives one runner restart.
pub struct ChatStream {
    bridge: RunnerBridge,
    handle: RunnerStreamHandle,
    /// The request as first sent. `None`: this chat is not continued (flag off, used up, or not repeatable).
    request: Option<RunnerGenerateRequest>,
    /// Tokens handed to the reader, in order.
    sent: Vec<u32>,
    /// Tokens the current runner got as part of its prompt.
    replayed: usize,
    reopening: Option<Reopening>,
}

impl ChatStream {
    pub async fn open(bridge: &RunnerBridge, req: RunnerGenerateRequest) -> Result<Self, String> {
        let request = (bridge.continues_chats() && is_repeatable(&req)).then(|| req.clone());
        let mut handle = bridge.submit(req).await?;
        handle.hold_permit(request.is_some());
        Ok(Self {
            bridge: bridge.clone(),
            handle,
            request,
            sent: Vec::new(),
            replayed: 0,
            reopening: None,
        })
    }

    /// Generation of the runner that serves the chat now.
    pub fn admitted_generation(&self) -> u64 {
        self.handle.admitted_generation()
    }

    /// The reply is complete and only the runner's closing frame is awaited: a restart must not continue it.
    pub fn expect_end(&mut self) {
        self.request = None;
        self.handle.hold_permit(false);
    }

    pub fn cancel(&mut self) {
        self.request = None;
        self.reopening = None;
        self.handle.hold_permit(false);
        self.handle.cancel();
    }

    /// Next event. Safe to drop and call again: a pending continuation is kept in `self`.
    pub async fn recv(&mut self) -> Option<RunnerTokenEvent> {
        if self.reopening.is_none() {
            let ev = self.handle.recv().await?;
            let Some(request) = self.request_to_continue(&ev) else {
                return Some(self.deliver(ev));
            };
            self.start_reopening(request, ev);
        }
        let reopening = self.reopening.as_mut()?;
        let answer = reopening.answer.as_mut().await;
        let original = self.reopening.take()?.original;
        Some(self.finish_reopening(answer, original))
    }

    /// Takes the stored request when `ev` says the runner is gone and there is still something to write.
    fn request_to_continue(&mut self, ev: &RunnerTokenEvent) -> Option<RunnerGenerateRequest> {
        if !runner_step_was_lost(ev) || self.bridge.is_shutting_down() {
            return None;
        }
        let request = self.request.take()?;
        (self.sent.len() < request.max_tokens).then_some(request)
    }

    fn start_reopening(&mut self, request: RunnerGenerateRequest, original: RunnerTokenEvent) {
        let next = continued_request(request, &self.sent);
        let answer = Box::pin(reopen(
            self.bridge.clone(),
            next,
            self.handle.take_permit(),
            self.handle.admitted_generation(),
        ));
        self.reopening = Some(Reopening { answer, original });
    }

    fn finish_reopening(&mut self, answer: Reopened, original: RunnerTokenEvent) -> RunnerTokenEvent {
        let written = self.sent.len();
        match answer {
            Ok((handle, first)) => {
                eprintln!(
                    "[info] chat continued after a runner restart (req_id={} now {}, tokens kept={written})",
                    self.handle.id(),
                    handle.id()
                );
                self.handle = handle;
                self.replayed = written;
                self.deliver(first)
            }
            Err(e) => {
                eprintln!("[warn] chat not continued (req_id={}, tokens written={written}): {e}", self.handle.id());
                original
            }
        }
    }

    /// Books the event's token as sent and corrects the runner's counts for the tokens it got as prompt.
    fn deliver(&mut self, mut ev: RunnerTokenEvent) -> RunnerTokenEvent {
        let has_output = ev.tool_call.is_some() || ev.text.as_deref().is_some_and(|t| !t.is_empty());
        match ev.tok.map(u32::try_from) {
            Some(Ok(tok)) if self.request.is_some() => self.sent.push(tok),
            Some(Ok(_)) => {}
            Some(Err(_)) => self.expect_end(),
            // Output without a token id cannot be given back to a new runner.
            None if has_output => self.expect_end(),
            None => {}
        }
        if self.replayed > 0
            && let Some(stats) = ev.stats.as_mut()
        {
            correct_counts(stats, self.replayed);
        }
        ev
    }
}

/// Images are handed over once, and a structured answer's format starts at the first reply token: neither can be repeated.
fn is_repeatable(req: &RunnerGenerateRequest) -> bool {
    let unformatted = req.vocab_bitmask.is_none() && req.guided.is_none();
    req.vision_stage.is_none() && req.token_types.is_empty() && unformatted
}

fn card_is_down(ev: &RunnerTokenEvent) -> bool {
    ev.runner_lost || ev.error.as_deref().is_some_and(is_runner_poison_error)
}

fn runner_step_was_lost(ev: &RunnerTokenEvent) -> bool {
    card_is_down(ev)
        || ev
            .error
            .as_deref()
            .is_some_and(|e| STEP_FAILURE_MARKERS.iter().any(|m| e.starts_with(m)))
}

/// The first request plus the tokens already written, without the dead runner's checkpoint.
fn continued_request(mut req: RunnerGenerateRequest, sent: &[u32]) -> RunnerGenerateRequest {
    req.id = 0;
    req.req_id = None;
    req.prompt_ids.extend_from_slice(sent);
    req.max_tokens -= sent.len();
    req.seed = req.seed.map(|s| s ^ (sent.len() as u64).wrapping_mul(SEED_STEP));
    req.checkpoint_id = None;
    req.checkpoint_tokens = None;
    req.slot_affinity = None;
    req.cached_prefix_tokens = 0;
    req.fence_generation = None;
    req
}

/// The runner counted the replayed tokens as prompt; the client asked for them as output.
fn correct_counts(stats: &mut RunnerEventStats, replayed: usize) {
    stats.output_tokens = stats.output_tokens.map(|n| n + replayed);
    stats.prompt_tokens = stats.prompt_tokens.map(|n| n.saturating_sub(replayed));
    if stats.checkpoint_id.is_some() && stats.checkpoint_tokens.is_none() {
        // No length given means "the whole prompt", and that holds reply tokens here: never file it under the prompt.
        stats.checkpoint_tokens = Some(usize::MAX);
    }
}

/// Sends the request and waits for its first event. A runner that is still the lost one refuses it or dies with it
/// before writing a token; that costs nothing, so the request then waits for the next runner.
async fn reopen(
    bridge: RunnerBridge,
    req: RunnerGenerateRequest,
    permit: Option<OwnedSemaphorePermit>,
    lost_generation: u64,
) -> Reopened {
    let retry = req.clone();
    let permit = match first_answer(&bridge, req, permit).await {
        Ok((mut handle, ev)) => {
            let refused = handle.admitted_generation() == lost_generation && card_is_down(&ev);
            if !refused {
                handle.hold_permit(false);
                return Ok((handle, ev));
            }
            handle.take_permit()
        }
        Err(e) => {
            eprintln!("[warn] continued chat waits for the next runner: {e}");
            None
        }
    };
    bridge.wait_for_runner_after(lost_generation).await?;
    let (mut handle, ev) = first_answer(&bridge, retry, permit).await?;
    handle.hold_permit(false);
    Ok((handle, ev))
}

async fn first_answer(
    bridge: &RunnerBridge,
    req: RunnerGenerateRequest,
    permit: Option<OwnedSemaphorePermit>,
) -> Reopened {
    let mut handle = bridge.submit_with_permit(req, permit).await?;
    handle.hold_permit(true);
    let ev = handle
        .recv()
        .await
        .ok_or_else(|| "the runner closed the stream without an answer".to_owned())?;
    Ok((handle, ev))
}
