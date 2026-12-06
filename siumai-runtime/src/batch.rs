//! Bounded, order-preserving concurrency for independent calls.

use std::future::IntoFuture;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use siumai_core::{Cancellation, Error};

/// Controls admission of work into [`batch_map`].
#[derive(Clone, Debug)]
pub struct BatchOptions {
    /// Maximum in-flight items. Must be in `1..=256` and defaults to eight.
    pub max_concurrency: usize,
    /// Stop admitting items when the first item error is observed. Defaults to `false`.
    pub fail_fast: bool,
    /// Shared signal checked before admitting each item.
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
/// assert_eq!(replies[0].as_ref().unwrap().text(), "first");
/// # Ok(())
/// # }
/// ```
pub async fn batch_map<I, T, E, F, Fut>(
    items: I,
    options: BatchOptions,
    mut f: F,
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

    let mut items = items.into_iter();
    let mut admitting = true;
    let mut in_flight = FuturesUnordered::new();
    let mut results = Vec::new();
    loop {
        while admitting
            && in_flight.len() < options.max_concurrency
            && !options.cancellation.is_cancelled()
        {
            let Some(item) = items.next() else {
                admitting = false;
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

        let Some((index, result)) = in_flight.next().await else {
            break;
        };
        if options.fail_fast && result.is_err() {
            admitting = false;
        }
        results[index] = Some(result);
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
