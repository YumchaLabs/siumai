//! Bounded polling for asynchronous generation and media jobs.

use std::future::Future;

use siumai_core::{CallOptions, Error, ErrorKind, VideoPollOptions};
use tokio::time::{Instant, sleep, sleep_until};

/// The outcome of a single poll of an existing job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PollStep<T> {
    Pending,
    Ready(T),
}

/// Poll immediately, then wait `policy.poll_interval` between pending results.
///
/// The time budget includes in-flight polls and sleeps. Each poll receives the original call
/// options with the earlier of the call deadline and the polling deadline. Cancellation ends
/// local polling, and provider errors from the closure are returned directly.
pub async fn poll_until_ready<T, F>(
    policy: VideoPollOptions,
    options: CallOptions,
    mut poll: impl FnMut(CallOptions) -> F,
) -> Result<T, Error>
where
    F: Future<Output = Result<PollStep<T>, Error>>,
{
    let options = options.resolve_deadline()?;
    let cancellation = options.cancellation().clone();
    let max_wait_deadline = Instant::now().checked_add(policy.max_wait);
    let deadline = match (max_wait_deadline, options.deadline().map(Instant::from_std)) {
        (Some(poll_deadline), Some(call_deadline)) => poll_deadline.min(call_deadline),
        (Some(deadline), None) | (None, Some(deadline)) => deadline,
        (None, None) => return Err(Error::invalid_input("job polling time limit is too large")),
    };
    let options = options.with_deadline(deadline.into_std());
    let cancelled = || Error::cancelled("job polling was cancelled");
    let timed_out = || Error::new(ErrorKind::Timeout, "job polling time limit was reached");
    let run = async {
        for attempt in 0..policy.max_polls {
            if Instant::now() >= deadline {
                return Err(timed_out());
            }
            let result = poll(options.clone()).await;
            if cancellation.is_cancelled() {
                return Err(cancelled());
            }
            if Instant::now() >= deadline {
                return Err(timed_out());
            }
            if let PollStep::Ready(value) = result? {
                return Ok(value);
            }
            if attempt + 1 < policy.max_polls {
                sleep(policy.poll_interval).await;
            }
        }
        Err(Error::new(
            ErrorKind::Timeout,
            "job polling count limit was reached",
        ))
    };

    tokio::select! {
        biased;
        () = cancellation.cancelled() => Err(cancelled()),
        () = sleep_until(deadline) => Err(timed_out()),
        result = run => result,
    }
}

#[cfg(test)]
mod tests {
    use std::future::{pending, ready};
    use std::time::Duration;

    use siumai_core::Cancellation;

    use super::*;

    fn policy() -> VideoPollOptions {
        VideoPollOptions {
            poll_interval: Duration::from_secs(2),
            max_wait: Duration::from_secs(10),
            max_polls: 3,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn completes_immediately_on_first_ready_result() {
        let start = Instant::now();
        let result = poll_until_ready(policy(), CallOptions::default(), |call| {
            assert_eq!(
                call.deadline(),
                Some((start + policy().max_wait).into_std())
            );
            ready(Ok(PollStep::Ready("ready")))
        })
        .await
        .unwrap();
        assert_eq!(result, "ready");
        assert_eq!(Instant::now(), start);
    }

    #[tokio::test(start_paused = true)]
    async fn waits_between_polls_and_can_complete_on_last_attempt() {
        let start = Instant::now();
        let mut attempts = 0;
        let result = poll_until_ready(policy(), CallOptions::default(), |_| {
            attempts += 1;
            ready(Ok(if attempts == 3 {
                PollStep::Ready(42)
            } else {
                PollStep::Pending
            }))
        })
        .await
        .unwrap();
        assert_eq!(result, 42);
        assert_eq!(attempts, 3);
        assert_eq!(start.elapsed(), Duration::from_secs(4));
    }

    #[tokio::test(start_paused = true)]
    async fn times_out_at_max_polls_without_another_sleep() {
        let start = Instant::now();
        let mut attempts = 0;
        let error = poll_until_ready(policy(), CallOptions::default(), |_| {
            attempts += 1;
            ready(Ok(PollStep::<()>::Pending))
        })
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
        assert_eq!(attempts, 3);
        assert_eq!(start.elapsed(), Duration::from_secs(4));
    }

    #[tokio::test(start_paused = true)]
    async fn max_wait_interrupts_an_in_flight_poll() {
        let start = Instant::now();
        let error = poll_until_ready(policy(), CallOptions::default(), |_| {
            pending::<Result<PollStep<()>, Error>>()
        })
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
        assert_eq!(start.elapsed(), policy().max_wait);
    }

    #[tokio::test(start_paused = true)]
    async fn call_deadline_interrupts_the_wait_between_polls() {
        let start = Instant::now();
        let deadline = start + Duration::from_secs(1);
        let mut attempts = 0;
        let error = poll_until_ready(
            policy(),
            CallOptions::default().with_deadline(deadline.into_std()),
            |call| {
                assert_eq!(call.deadline(), Some(deadline.into_std()));
                attempts += 1;
                ready(Ok(PollStep::<()>::Pending))
            },
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
        assert_eq!(Instant::now(), deadline);
        assert_eq!(attempts, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn cancellation_interrupts_an_in_flight_poll() {
        let cancellation = Cancellation::new();
        let start = Instant::now();
        let cancel = tokio::spawn({
            let cancellation = cancellation.clone();
            async move {
                sleep(Duration::from_secs(1)).await;
                cancellation.cancel();
            }
        });
        let error = poll_until_ready(
            policy(),
            CallOptions::default().with_cancellation(cancellation),
            |_| pending::<Result<PollStep<()>, Error>>(),
        )
        .await
        .unwrap_err();
        cancel.await.unwrap();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(start.elapsed(), Duration::from_secs(1));
    }
}
