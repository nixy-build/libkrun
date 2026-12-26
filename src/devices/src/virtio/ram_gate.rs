//! Process-wide gate that quiesces device worker threads before guest RAM
//! mappings are replaced during suspend-in-place (`nixy-build/libkrun#5`).

use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

struct GateState {
    claimed: bool,
    closed: bool,
    active: usize,
}

struct Gate {
    state: Mutex<GateState>,
    cv_open: Condvar,
    cv_drained: Condvar,
}

fn gate() -> &'static Gate {
    static GATE: OnceLock<Gate> = OnceLock::new();
    GATE.get_or_init(|| Gate {
        state: Mutex::new(GateState {
            claimed: false,
            closed: false,
            active: 0,
        }),
        cv_open: Condvar::new(),
        cv_drained: Condvar::new(),
    })
}

/// Exclusive handle to close and open the process-wide RAM gate. At most one
/// [`Owner`] can exist at a time.
pub struct Owner(());

/// Claims the process-wide RAM gate. Returns `None` if another [`Owner`] is
/// already alive.
pub fn claim() -> Option<Owner> {
    let g = gate();
    let mut st = g.state.lock().unwrap();
    if st.claimed {
        return None;
    }
    st.claimed = true;
    Some(Owner(()))
}

impl Owner {
    /// Closes the gate and waits until every active [`Pass`] is dropped, up to
    /// `deadline`. Returns `true` if the gate is closed with zero active passes;
    /// returns `false` and reopens the gate on timeout.
    pub fn close(&self, deadline: Instant) -> bool {
        let g = gate();
        let mut st = g.state.lock().unwrap();
        st.closed = true;
        while st.active > 0 {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                st.closed = false;
                g.cv_open.notify_all();
                return false;
            }
            let (next, _) = g.cv_drained.wait_timeout(st, rem).unwrap();
            st = next;
        }
        true
    }

    /// Reopens the gate and wakes all waiting device threads.
    pub fn open(&self) {
        let g = gate();
        let mut st = g.state.lock().unwrap();
        st.closed = false;
        g.cv_open.notify_all();
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        let g = gate();
        let mut st = g.state.lock().unwrap();
        st.claimed = false;
        st.closed = false;
        g.cv_open.notify_all();
    }
}

/// Active lease permitting a device thread to access guest RAM and virtqueues.
/// Dropping the [`Pass`] releases it.
pub struct Pass(());

/// Enters the RAM gate, blocking while the gate is closed. Never call while
/// already holding a [`Pass`] on the same thread.
pub fn enter() -> Pass {
    let g = gate();
    let mut st = g.state.lock().unwrap();
    while st.closed {
        st = g.cv_open.wait(st).unwrap();
    }
    st.active += 1;
    Pass(())
}

impl Drop for Pass {
    fn drop(&mut self) {
        let g = gate();
        let mut st = g.state.lock().unwrap();
        st.active -= 1;
        if st.active == 0 && st.closed {
            g.cv_drained.notify_all();
        }
    }
}

#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn second_claim_fails_until_owner_dropped() {
        let _guard = test_lock();
        let owner = claim().expect("first claim succeeds");
        assert!(claim().is_none(), "second claim must fail");
        drop(owner);
        let owner2 = claim().expect("claim succeeds after drop");
        drop(owner2);
    }

    #[test]
    fn enter_blocks_while_closed_and_open_wakes_waiters() {
        let _guard = test_lock();
        let owner = claim().expect("claim");
        assert!(owner.close(Instant::now() + Duration::from_secs(1)));

        let entered = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let entered = Arc::clone(&entered);
            handles.push(thread::spawn(move || {
                let _pass = enter();
                entered.fetch_add(1, Ordering::SeqCst);
            }));
        }

        thread::sleep(Duration::from_millis(50));
        assert_eq!(
            entered.load(Ordering::SeqCst),
            0,
            "waiters must stay blocked while gate is closed"
        );

        owner.open();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(entered.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn close_waits_for_pass_and_times_out_leaving_gate_open() {
        let _guard = test_lock();
        let owner = claim().expect("claim");

        // Timeout case: active pass held past deadline leaves gate open.
        let pass = enter();
        assert!(
            !owner.close(Instant::now() + Duration::from_millis(40)),
            "close must time out while pass is held"
        );
        // Gate must now be open so a fresh enter() completes without blocking.
        let (tx, rx) = crossbeam_channel::bounded(1);
        let probe = thread::spawn(move || {
            let _p = enter();
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(1))
            .expect("gate must be open after close timeout");
        probe.join().unwrap();
        drop(pass);

        // Drain case: active pass dropped before deadline allows close to succeed.
        let pass2 = enter();
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            drop(pass2);
        });
        assert!(
            owner.close(Instant::now() + Duration::from_secs(1)),
            "close must wait for pass release and succeed"
        );
        releaser.join().unwrap();
        owner.open();
    }
}
