//! Multimodal vision/PDF prompts plus ergonomic embeddings and cosine similarity.
//!
//! Set `OPENAI_API_KEY`, then run the embedding demo:
//! `cargo run -p siumai --example multimodal_and_embeddings --features openai,runtime`
//!
//! Append `-- <image.png> <document.pdf>` to also send a multimodal prompt with those local files.

#![deny(unsafe_code)]

use std::ffi::OsString;
use std::io;
use std::path::PathBuf;

use siumai::prelude::*;

fn multimodal_paths(
    mut args: impl Iterator<Item = OsString>,
) -> io::Result<Option<(PathBuf, PathBuf)>> {
    match (args.next(), args.next(), args.next()) {
        (None, None, None) => Ok(None),
        (Some(image), Some(document), None) => Ok(Some((image.into(), document.into()))),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "pass both <image.png> and <document.pdf>, or no arguments for embeddings only",
        )),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Some((image, document)) = multimodal_paths(std::env::args_os().skip(1))? {
        let multimodal_message = Message::user_parts([
            ContentPart::text("Compare this diagram against the attached spec."),
            ContentPart::image_bytes("image/png", tokio::fs::read(image).await?),
            ContentPart::pdf_bytes(tokio::fs::read(document).await?),
        ])?;

        let vision_reply = generate_text(openai(openai::models::GPT_6_2_SOL))
            .messages([multimodal_message])
            .await?
            .into_completed()?;
        println!("Vision reply: {}", vision_reply.text());
    }

    let rust_vec = embed_text(
        openai::embedding(openai::embeddings::TEXT_EMBEDDING_3_SMALL),
        "Rust async SDK",
    )
    .dimensions(256)
    .await?;
    let batch = embed_many(
        openai::embedding(openai::embeddings::TEXT_EMBEDDING_3_SMALL),
        ["Tokio HTTP client", "Banana bread recipe"],
    )
    .dimensions(256)
    .max_parallel_calls(2)
    .await?;

    for (label, candidate) in ["Tokio HTTP client", "Banana bread recipe"]
        .into_iter()
        .zip(batch.embeddings.iter())
    {
        let score = cosine_similarity(&rust_vec.embedding, candidate).unwrap_or_default();
        println!("Similarity to '{label}': {score:.4}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_attachments_selects_embeddings_only() {
        assert_eq!(multimodal_paths(std::iter::empty()).unwrap(), None);
    }

    #[test]
    fn two_paths_select_local_multimodal_input() {
        let args = ["my diagram.png", "my spec.pdf"]
            .into_iter()
            .map(OsString::from);
        assert_eq!(
            multimodal_paths(args).unwrap(),
            Some((
                PathBuf::from("my diagram.png"),
                PathBuf::from("my spec.pdf")
            ))
        );
    }

    #[test]
    fn incomplete_or_extra_attachment_paths_are_rejected() {
        for paths in [
            &["diagram.png"][..],
            &["diagram.png", "spec.pdf", "extra.pdf"][..],
        ] {
            let args = paths.iter().copied().map(OsString::from);
            assert_eq!(
                multimodal_paths(args).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }
}
