//! Configure Vertex Gemini Standard and Express modes and prepare lazy calls offline.
//!
//! This example constructs handles locally. For live calls, check model availability for your
//! project and location. Google Cloud lists `global` for `gemini-3.6-flash`.
//! [Gemini 3.6 Flash model card](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-6-flash)
//!
//! `cargo run -p siumai --example vertex_gemini --no-default-features --features google-vertex-gemini,runtime`

#![deny(unsafe_code)]

use std::sync::Arc;

use siumai::Model;
use siumai::prelude::*;
use siumai::vertex_gemini::{
    VertexGeminiAccessToken, VertexGeminiProvider, VertexGeminiTokenSource,
};
use tokio::sync::watch;

// An application can publish refreshed OAuth 2.0 tokens from its credential manager.
struct CurrentToken(watch::Receiver<VertexGeminiAccessToken>);

#[async_trait::async_trait]
impl VertexGeminiTokenSource for CurrentToken {
    async fn token(&self) -> Result<VertexGeminiAccessToken, Error> {
        Ok(self.0.borrow().clone())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (updates, current) = watch::channel(VertexGeminiAccessToken::new("offline-token")?);
    let standard = Siumai::builder()
        .google_vertex_gemini()
        .configure(|builder| {
            builder
                .with_project_location("example-project", "global")
                .with_token_source(Arc::new(CurrentToken(current)))
        })
        .build()?;
    let gemini = standard.language("gemini-3.6-flash")?;
    let embedding = standard.embedding("gemini-embedding-001")?;
    // Historical model ID for demonstrating the Imagen predict handle offline.
    let imagen = standard.image("imagen-4.0-generate-001")?;
    updates.send(VertexGeminiAccessToken::new("offline-rotated-token")?)?;
    println!(
        "Standard handles: {}, {}, {}",
        gemini.model_id(),
        embedding.model_id(),
        imagen.model_id()
    );

    let express = VertexGeminiProvider::builder()
        .with_express_api_key("offline-express-key")
        .build()?;
    let gemini = express.language("gemini-3.6-flash")?;
    println!("Express language handle: {}", gemini.model_id());

    // These calls would read the Vertex environment when awaited. Keep them unpolled here.
    let _language = generate_text(vertex_gemini("gemini-3.6-flash")).prompt("Describe a redwood.");
    let _embedding = embed_text(
        vertex_gemini::embedding("gemini-embedding-001"),
        "Redwood forest",
    );
    let _image = generate_image(vertex_gemini::image("your-imagen-predict-model"))
        .prompt("A redwood forest at dawn");
    Ok(())
}
