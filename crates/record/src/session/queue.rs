//! A bounded queue from a lane to its encoder.
//!
//! A channel of the standard library does not work on macOS after a fork. There,
//! a thread that has waited for a channel keeps a semaphore of the kernel, which
//! its child process does not inherit. Here the threads wait for a condition
//! variable that belongs to the queue, and a child makes a new queue.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

struct State<T> {
    items: VecDeque<T>,
    /// Whether one of the ends is gone.
    is_closed: bool,
}

struct Queue<T> {
    state: Mutex<State<T>>,
    has_changed: Condvar,
    capacity: usize,
}

impl<T> Queue<T> {
    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits as long as `is_waiting` holds.
    fn wait(&self, is_waiting: impl Fn(&State<T>) -> bool) -> MutexGuard<'_, State<T>> {
        let state = self.lock();
        let state = self
            .has_changed
            .wait_while(state, |state| is_waiting(state));
        state.unwrap_or_else(PoisonError::into_inner)
    }

    fn close(&self) {
        self.lock().is_closed = true;
        self.has_changed.notify_all();
    }
}

/// The end of a queue that adds items.
pub(super) struct Sender<T>(Arc<Queue<T>>);

/// The end of a queue that takes items out.
pub(super) struct Receiver<T>(Arc<Queue<T>>);

/// A queue with room for `capacity` items.
pub(super) fn queue<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
    let state = State {
        items: VecDeque::with_capacity(capacity),
        is_closed: false,
    };
    let queue = Arc::new(Queue {
        state: Mutex::new(state),
        has_changed: Condvar::new(),
        capacity,
    });
    (Sender(Arc::clone(&queue)), Receiver(queue))
}

impl<T> Sender<T> {
    /// Adds an item once there is room for it. Returns whether the receiver
    /// still exists; otherwise the item is lost.
    pub fn send(&self, item: T) -> bool {
        let Self(queue) = self;
        let mut state = queue.wait(|state| state.items.len() >= queue.capacity && !state.is_closed);
        if state.is_closed {
            return false;
        }
        state.items.push_back(item);
        drop(state);
        queue.has_changed.notify_all();
        true
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        self.0.close();
    }
}

impl<T> Iterator for Receiver<T> {
    type Item = T;

    /// Waits for the next item. There is none after the sender is gone and
    /// everything has been taken out.
    fn next(&mut self) -> Option<T> {
        let Self(queue) = self;
        let mut state = queue.wait(|state| state.items.is_empty() && !state.is_closed);
        let item = state.items.pop_front();
        drop(state);
        queue.has_changed.notify_all();
        item
    }
}

impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        self.0.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_arrive_in_order_and_the_sender_waits_for_room() {
        for capacity in [1, 2, 7] {
            let (sender, receiver) = queue(capacity);
            let items = std::thread::scope(|scope| {
                let receiver = scope.spawn(move || {
                    let mut items = Vec::new();
                    for item in receiver {
                        items.push(item);
                        if item % 100 == 0 {
                            std::thread::yield_now();
                        }
                    }
                    items
                });
                for item in 0..1000 {
                    assert!(sender.send(item));
                    assert!(sender.0.lock().items.len() <= capacity);
                }
                // What is in the queue still arrives.
                drop(sender);
                receiver.join().unwrap()
            });
            assert_eq!(items, (0..1000).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_sender_does_not_wait_for_a_receiver_that_is_gone() {
        let (sender, mut receiver) = queue(1);
        assert!(sender.send(1));
        assert_eq!(receiver.next(), Some(1));
        assert!(sender.send(2));
        std::thread::scope(|scope| {
            let sender = scope.spawn(move || sender.send(3));
            drop(receiver);
            assert!(!sender.join().unwrap());
        });
    }
}
