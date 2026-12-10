//! Bounded, order-preserving concurrency for independent calls.

use std::future::{Future, IntoFuture, poll_fn};
use std::pin::pin;
use std::task::Poll;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use siumai_core::{Cancellation, Error};

const READY_COMPLETIONS_BEFORE_YIELD: usize = 16;

/// Controls admission of work into [`batch_map`].
#[derive(Clone, Debug)]
pub struct BatchOptions {
    /// Maximum in-flight items. Must be in `1..=256` and defaults to eight.
    pub max_concurrency: usize,
    /// Stop admitting items when the first item error is observed. Defaults to `false`.
    pub fail_fast: bool,
    /// Shared signal checked before admission and while awaiting in-flight items.
    pub cancellation: Cancellation,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            max_concurrency: 8,
            fail_fast: false,
            cancellation: Cancellation::new(),
        }
    }
}

/// Run independent calls concurrently and collect their results in input order.
///
/// Items are consumed lazily. Only the admitted results accumulate in memory.
/// The input iterator and mapper are dropped as soon as admission ends.
/// On cancellation or a fail-fast error, the batch returns the ordered prefix
/// of items it admitted, including errors. Admitted futures are allowed to
/// finish. To cancel their work cooperatively, pass the same cancellation token
/// to those calls. Dropping the batch drops all its in-flight futures.
///
/// ```
/// use siumai_core::testing::MockLanguageModel;
/// use siumai_runtime::{batch_map_bounded, generate_text};
///
/// # async fn example() -> Result<(), siumai_core::Error> {
/// let model = MockLanguageModel::echo();
/// let replies = batch_map_bounded(["first", "second"], 2, |prompt| {
///     generate_text(model.clone()).prompt(prompt)
/// }).await?;
/// let first = replies.into_iter().next().unwrap()?.into_completed()?;
/// assert_eq!(first.text, "first");
/// # Ok(())
/// # }
/// ```
pub async fn batch_map<I, T, E, F, Fut>(
    items: I,
    options: BatchOptions,
    f: F,
) -> Result<Vec<Result<T, E>>, Error>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: IntoFuture<Output = Result<T, E>>,
{
    if !(1..=256).contains(&options.max_concurrency) {
        return Err(Error::invalid_input(
            "batch max_concurrency must be in 1..=256",
        ));
    }

    let mut admission = Some((items.into_iter(), f));
    let mut cancelled = pin!(options.cancellation.cancelled());
    let mut in_flight = FuturesUnordered::new();
    let mut results = Vec::new();
    let mut ready_completions = 0;
    loop {
        if let Some((items, f)) = &mut admission {
            while in_flight.len() < options.max_concurrency && !options.cancellation.is_cancelled()
            {
                let Some(item) = items.next() else {
                    admission = None;
                    break;
                };
                if options.cancellation.is_cancelled() {
                    break;
                }
                let index = results.len();
                results.push(None);
                let future = f(item).into_future();
                in_flight.push(async move { (index, future.await) });
            }
        }

        let next = poll_fn(|context| {
            if admission.is_some() && cancelled.as_mut().poll(context).is_ready() {
                admission = None;
            }
            let next = in_flight.poll_next_unpin(context);
            if next.is_pending() {
                ready_completions = 0;
            }
            next
        })
        .await;
        let Some((index, result)) = next else {
            break;
        };
        if options.fail_fast && result.is_err() {
            admission = None;
        }
        results[index] = Some(result);

        ready_completions += 1;
        if ready_completions == READY_COMPLETIONS_BEFORE_YIELD {
            ready_completions = 0;
            let mut yielded = false;
            poll_fn(|context| {
                if yielded {
                    return Poll::Ready(());
                }
                yielded = true;
                context.waker().wake_by_ref();
                Poll::Pending
            })
            .await;
        }
    }
    Ok(results.into_iter().flatten().collect())
}

/// Run [`batch_map`] with a concurrency limit and the other default options.
pub async fn batch_map_bounded<I, T, E, F, Fut>(
    items: I,
    max_concurrency: usize,
    f: F,
) -> Result<Vec<Result<T, E>>, Error>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: IntoFuture<Output = Result<T, E>>,
{
    batch_map(
        items,
        BatchOptions {
            max_concurrency,
            ..BatchOptions::default()
        },
        f,
    )
    .await
}
