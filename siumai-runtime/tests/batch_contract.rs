#![deny(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::future::{pending, ready};
use std::task::Poll;
use std::time::Duration;

use futures::future::BoxFuture;
use futures::poll;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{Cancellation, ErrorKind};
use siumai_runtime::{BatchOptions, batch_map, batch_map_bounded, generate_text};
use tokio::sync::oneshot;

#[tokio::test]
async fn batch_is_bounded_and_preserves_input_order_after_out_of_order_completion() {
    let (first_tx, first_rx) = oneshot::channel();
    let (second_tx, second_rx) = oneshot::channel();
    let (third_tx, third_rx) = oneshot::channel();
    let in_flight = Cell::new(0);
    let peak = Cell::new(0);
    let finished = RefCell::new(Vec::new());
    let mut batch = Box::pin(batch_map_bounded(
        [first_rx, second_rx, third_rx].into_iter().enumerate(),
        2,
        |(index, reply)| {
            in_flight.set(in_flight.get() + 1);
            peak.set(peak.get().max(in_flight.get()));
            let (in_flight, finished) = (&in_flight, &finished);
            async move {
                let value = reply.await;
                in_flight.set(in_flight.get() - 1);
                finished.borrow_mut().push(index);
                value
            }
        },
    ));

    assert!(poll!(batch.as_mut()).is_pending());
    assert_eq!(in_flight.get(), 2);
    second_tx.send("second").unwrap();
    assert!(poll!(batch.as_mut()).is_pending());
    assert_eq!(in_flight.get(), 2);
    third_tx.send("third").unwrap();
    assert!(poll!(batch.as_mut()).is_pending());
    first_tx.send("first").unwrap();
    assert_eq!(
        batch.await.unwrap(),
        [Ok("first"), Ok("second"), Ok("third")]
    );
    assert_eq!(finished.into_inner(), [1, 2, 0]);
    assert_eq!(peak.get(), 2);
}

#[tokio::test]
async fn fail_fast_keeps_admitted_results_and_leaves_the_iterator_lazy() {
    let (slow_tx, slow_rx) = oneshot::channel::<()>();
    let admitted = Cell::new(0);
    let read = Cell::new(0);
    let mut slow_rx = Some(slow_rx);
    let mut batch = Box::pin(batch_map(
        (0..).inspect(|_| read.set(read.get() + 1)),
        BatchOptions {
            max_concurrency: 2,
            fail_fast: true,
            ..BatchOptions::default()
        },
        |index| {
            admitted.set(admitted.get() + 1);
            let slow_rx = slow_rx.take();
            async move {
                if index == 0 {
                    slow_rx.unwrap().await.unwrap();
                    Ok(index)
                } else {
                    Err("item failed")
                }
            }
        },
    ));

    assert!(poll!(batch.as_mut()).is_pending());
    assert_eq!(admitted.get(), 2);
    assert_eq!(read.get(), 2);
    slow_tx.send(()).unwrap();
    assert_eq!(batch.await.unwrap(), [Ok(0), Err("item failed")]);
    assert_eq!(admitted.get(), 2);
    assert_eq!(read.get(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn stopping_admission_drops_the_iterator_and_mapper_before_draining() {
    for fail_fast in [true, false] {
        let (unadmitted_tx, unadmitted_rx) = oneshot::channel::<()>();
        let (mapper_tx, mapper_rx) = oneshot::channel::<()>();
        let (second_started_tx, second_started_rx) = oneshot::channel();
        let (first_finished_tx, first_finished_rx) = oneshot::channel();
        let cancellation = Cancellation::new();
        let cancel_task = (!fail_fast).then(|| {
            let cancellation = cancellation.clone();
            tokio::spawn(async move {
                second_started_rx.await.unwrap();
                cancellation.cancel();
            })
        });

        let items: [BoxFuture<'_, Result<u8, &str>>; 3] = [
            Box::pin(async move {
                assert!(unadmitted_rx.await.is_err());
                assert!(mapper_rx.await.is_err());
                let _ = first_finished_tx.send(());
                Ok(1)
            }),
            Box::pin(async move {
                if fail_fast {
                    return Err("item failed");
                }
                second_started_tx.send(()).unwrap();
                first_finished_rx.await.unwrap();
                Ok(2)
            }),
            Box::pin(async move {
                drop(unadmitted_tx);
                panic!("admitted item 3 after stopping admission");
            }),
        ];
        let batch = batch_map(
            items,
            BatchOptions {
                max_concurrency: 2,
                fail_fast,
                cancellation,
            },
            move |item| {
                assert!(!mapper_tx.is_closed());
                item
            },
        );
        let results = tokio::time::timeout(Duration::from_secs(2), batch)
            .await
            .expect("in-flight items depend on resources owned by admission")
            .unwrap();
        let second = if let Some(task) = cancel_task {
            task.await.unwrap();
            Ok(2)
        } else {
            Err("item failed")
        };
        assert_eq!(results, [Ok(1), second]);
    }
}

#[tokio::test]
async fn batch_collects_item_errors_and_accepts_model_call_builders() {
    let values = batch_map_bounded(0..3, 1, |item| {
        ready(if item == 1 {
            Err("item failed")
        } else {
            Ok(item)
        })
    })
    .await
    .unwrap();
    assert_eq!(values, [Ok(0), Err("item failed"), Ok(2)]);

    let model = MockLanguageModel::echo();
    let results = batch_map(["first", "second"], BatchOptions::default(), |prompt| {
        generate_text(model.clone()).prompt(prompt)
    })
    .await
    .unwrap();
    let output: Vec<_> = results
        .into_iter()
        .map(|item| item.unwrap().into_completed().unwrap().text)
        .collect();
    assert_eq!(output, ["first", "second"]);
}

#[tokio::test]
async fn cancellation_stops_admission_before_start_and_between_items() {
    let cancellation = Cancellation::new();
    cancellation.cancel();
    let results = batch_map(
        std::iter::from_fn(|| -> Option<()> { panic!("cancelled batch read an item") }),
        BatchOptions {
            cancellation,
            ..BatchOptions::default()
        },
        |_| ready(Ok::<_, ()>(())),
    )
    .await
    .unwrap();
    assert!(results.is_empty());

    let cancellation = Cancellation::new();
    let admitted = Cell::new(0);
    let results = batch_map(
        0..5,
        BatchOptions {
            max_concurrency: 1,
            cancellation: cancellation.clone(),
            ..BatchOptions::default()
        },
        |index| {
            admitted.set(admitted.get() + 1);
            let cancellation = &cancellation;
            async move {
                cancellation.cancel();
                Ok::<_, ()>(index)
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(results, [Ok(0)]);
    assert_eq!(admitted.get(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn immediately_ready_items_yield_to_a_concurrent_cancellation_task() {
    let cancellation = Cancellation::new();
    let token = cancellation.clone();
    let cancel_task = tokio::spawn(async move { token.cancel() });
    let item_count = 1_024;
    let results = batch_map(
        0..item_count,
        BatchOptions {
            max_concurrency: 1,
            cancellation,
            ..BatchOptions::default()
        },
        |item| ready(Ok::<_, ()>(item)),
    )
    .await
    .unwrap();

    cancel_task.await.unwrap();
    assert!((16..item_count).contains(&results.len()));
}

#[tokio::test]
async fn batch_rejects_invalid_concurrency_even_for_empty_input() {
    for maximum in [0, 257] {
        let error = batch_map_bounded([], maximum, |item: ()| ready(Ok::<_, ()>(item)))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}

#[tokio::test]
async fn dropping_the_batch_drops_its_in_flight_futures() {
    struct OnDrop<'a>(&'a Cell<usize>);
    impl Drop for OnDrop<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    let dropped = Cell::new(0);
    let mut batch = Box::pin(batch_map_bounded(0..4, 2, |_| {
        let guard = OnDrop(&dropped);
        async move {
            let _guard = guard;
            pending::<Result<(), ()>>().await
        }
    }));
    assert!(matches!(poll!(batch.as_mut()), Poll::Pending));
    assert_eq!(dropped.get(), 0);
    drop(batch);
    assert_eq!(dropped.get(), 2);
}
