//! Minimal safe-Rust parallel sub-chunk dispatcher (`std::thread::scope`) for `LPCodec1`.
//!
//! Evaluates `f(0), ..., f(n - 1)` independently across up to `min(n, threads)` scoped worker
//! threads with zero `unsafe` code and deterministic index ordering (`out[i]`).
//! If any worker fails, its slot remains `None` and the verified caller recomputes serially,
//! guaranteeing 100% byte-identical output across all thread counts.

use vstd::prelude::*;

verus! {

/// Minimum total element count before automatic parallelism (`num_threads == 0`) spawns OS threads.
/// Explicit `num_threads >= 2` always honors the caller's thread count when multiple work items exist.
const MIN_AUTO_PAR_ELEMS: usize = 49_152;

/// Target elements per worker thread for automatic parallelism (`num_threads == 0`) so small chunks
/// do not pay full-machine OS thread-spawn overhead while medium chunks saturate available cores.
const AUTO_ELEMS_PER_THREAD: usize = 16_384;

/// Resolve `num_threads` (`0` => scaled `std::thread::available_parallelism()` when
/// `num_elems >= MIN_AUTO_PAR_ELEMS`, `1` on smaller chunks to avoid OS thread-spawn overhead;
/// explicit `> 0` honored as-is).
/// Postcondition-free hint: Verus soundness holds for any returned `usize`.
#[cfg_attr(verus_only, verifier::external_body)]
pub(crate) fn effective_threads(num_threads: usize, num_elems: usize) -> usize {
    if num_threads > 0 {
        num_threads
    } else if num_elems < MIN_AUTO_PAR_ELEMS {
        1
    } else {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let want = (num_elems / AUTO_ELEMS_PER_THREAD).max(1);
        avail.min(want)
    }
}

/// Safe-Rust (`zero unsafe`) scoped parallel map over `0..n`.
///
/// Uses `std::thread::Builder::new().spawn_scoped(...)` rather than panicking `s.spawn(...)`
/// so OS thread-creation failures (`EAGAIN` / `pids.max`) never panic and degrade cleanly
/// to fewer workers or verified serial fallback on `None`.
///
/// TCB contract (pinned verbatim in `tests/verification_harness_audit.rs`):
/// every `Some(v)` returned at slot `i` was produced by calling `f(i)` and therefore
/// satisfies `f.ensures((i as usize,), v)`.
#[cfg_attr(verus_only, verifier::external_body)]
pub(crate) fn run<T: Send, F: Fn(usize) -> T + Sync>(
    n: usize,
    threads: usize,
    f: &F,
) -> (out: Vec<Option<T>>)
    requires
        forall|i: usize| i < n ==> #[trigger] f.requires((i,)),
    ensures
        out@.len() == n,
        forall|i: int| 0 <= i < n ==> match #[trigger] out@[i] {
            Some(v) => f.ensures((i as usize,), v),
            None => true,
        },
{
    if n == 0 {
        return Vec::new();
    }
    let nw = threads.min(n);
    if nw <= 1 {
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            out.push(Some(f(i)));
            i += 1;
        }
        return out;
    }
    let mut out: Vec<Option<T>> = Vec::with_capacity(n);
    let mut zi = 0usize;
    while zi < n {
        out.push(None);
        zi += 1;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nw);
        let mut wi = 0usize;
        while wi < nw {
            let next_ref = &next;
            if let Ok(h) = std::thread::Builder::new().spawn_scoped(s, move || {
                let mut local = Vec::new();
                loop {
                    if next_ref.load(std::sync::atomic::Ordering::Relaxed) >= n {
                        break;
                    }
                    let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    local.push((i, f(i)));
                }
                local
            }) {
                handles.push(h);
            }
            wi += 1;
        }
        let mut collected = Vec::with_capacity(handles.len());
        let mut iter = handles.into_iter();
        while let Some(h) = iter.next() {
            if let Ok(local) = h.join() {
                collected.push(local);
            }
        }
        collected
    });
    let mut p_iter = parts.into_iter();
    while let Some(part) = p_iter.next() {
        let mut item_iter = part.into_iter();
        while let Some((i, val)) = item_iter.next() {
            if i < n {
                out[i] = Some(val);
            }
        }
    }
    out
}

} // verus!
