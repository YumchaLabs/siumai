use std::collections::VecDeque;
use std::io;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex, PoisonError};

use futures_util::{SinkExt, StreamExt};
use rmcp::RoleClient;
use rmcp::service::{RxJsonRpcMessage, TxJsonRpcMessage};
use rmcp::transport::Transport;
use rmcp::transport::async_rw::JsonRpcMessageCodec;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tokio_util::codec::{FramedRead, FramedWrite};
use tokio_util::sync::CancellationToken;

use crate::config::McpStdioStderr;
use crate::limits::fits_json;
use crate::session::DispatchState;

pub(crate) type StderrBuffer = Arc<StdMutex<VecDeque<u8>>>;

type ClientReader<R> = FramedRead<R, JsonRpcMessageCodec<RxJsonRpcMessage<RoleClient>>>;
type ClientWriter<W> = FramedWrite<W, JsonRpcMessageCodec<TxJsonRpcMessage<RoleClient>>>;

pub(crate) struct BoundedIoTransport<R, W> {
    reader: ClientReader<R>,
    writer: Arc<Mutex<Option<ClientWriter<W>>>>,
    max_message_bytes: usize,
}

impl<R, W> BoundedIoTransport<R, W>
where
    R: AsyncRead + Send + Unpin,
    W: AsyncWrite + Send + Unpin + 'static,
{
    pub(crate) fn new(reader: R, writer: W, max_message_bytes: usize) -> Self {
        Self {
            reader: FramedRead::new(
                reader,
                JsonRpcMessageCodec::new_with_max_length(max_message_bytes),
            ),
            writer: Arc::new(Mutex::new(Some(FramedWrite::new(
                writer,
                JsonRpcMessageCodec::new(),
            )))),
            max_message_bytes,
        }
    }
}

impl<R, W> Transport<RoleClient> for BoundedIoTransport<R, W>
where
    R: AsyncRead + Send + Unpin,
    W: AsyncWrite + Send + Unpin + 'static,
{
    type Error = std::io::Error;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        let writer = self.writer.clone();
        let max_message_bytes = self.max_message_bytes;
        async move {
            if !fits_json(&item, max_message_bytes) {
                return Err(message_too_large(max_message_bytes));
            }
            let dispatch = DispatchState::from_message(&item);
            let mut writer_guard = match &dispatch {
                Some(dispatch) => tokio::select! {
                    biased;
                    () = dispatch.stopped() => return Err(interrupted_write()),
                    guard = writer.lock() => guard,
                },
                None => writer.lock().await,
            };
            let writer = writer_guard.as_mut().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotConnected, "MCP stdio transport closed")
            })?;
            if dispatch
                .as_ref()
                .is_some_and(|state| !state.begin_submission())
            {
                return Err(interrupted_write());
            }
            writer.send(item).await.map_err(Into::into)
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        match self.reader.next().await {
            Some(Ok(message)) => Some(message),
            Some(Err(_)) => None,
            None => None,
        }
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        self.writer.lock().await.take();
        Ok(())
    }
}

fn message_too_large(maximum: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("MCP stdio message exceeded {maximum} bytes"),
    )
}

fn interrupted_write() -> io::Error {
    io::Error::new(
        io::ErrorKind::Interrupted,
        "MCP stdio request was interrupted",
    )
}

pub(crate) struct BoundedChildProcess {
    lifetime: CancellationToken,
    child: tokio::task::JoinHandle<io::Result<()>>,
    stderr_task: Option<tokio::task::JoinHandle<()>>,
    transport: BoundedIoTransport<ChildStdout, ChildStdin>,
}

impl BoundedChildProcess {
    pub(crate) fn spawn(
        mut command: Command,
        max_message_bytes: usize,
        stderr_mode: McpStdioStderr,
        lifetime: CancellationToken,
    ) -> Result<(Self, Option<StderrBuffer>), std::io::Error> {
        let stderr_stdio = match stderr_mode {
            McpStdioStderr::Inherit => Stdio::inherit(),
            McpStdioStderr::Null => Stdio::null(),
            McpStdioStderr::PipedBounded { .. } => Stdio::piped(),
        };
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr_stdio)
            .kill_on_drop(true);
        let mut child = command.spawn()?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| std::io::Error::other("MCP child stdout was unavailable after spawn"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| std::io::Error::other("MCP child stdin was unavailable after spawn"))?;
        let (stderr_buffer, stderr_task) = match stderr_mode {
            McpStdioStderr::PipedBounded { max_bytes } => {
                let stderr = child.stderr.take().ok_or_else(|| {
                    std::io::Error::other("MCP child stderr was unavailable after spawn")
                })?;
                let buffer = Arc::new(StdMutex::new(VecDeque::with_capacity(max_bytes.min(4096))));
                let task = tokio::spawn(drain_stderr(
                    stderr,
                    Arc::clone(&buffer),
                    max_bytes,
                    lifetime.clone(),
                ));
                (Some(buffer), Some(task))
            }
            McpStdioStderr::Inherit | McpStdioStderr::Null => (None, None),
        };
        let stop = lifetime.clone();
        Ok((
            Self {
                lifetime,
                child: tokio::spawn(async move { reap_child(child, stop).await }),
                stderr_task,
                transport: BoundedIoTransport::new(stdout, stdin, max_message_bytes),
            },
            stderr_buffer,
        ))
    }
}

async fn drain_stderr(
    mut stderr: ChildStderr,
    buffer: StderrBuffer,
    max_bytes: usize,
    lifetime: CancellationToken,
) {
    let mut chunk = [0_u8; 4096];
    loop {
        let read = tokio::select! {
            biased;
            () = lifetime.cancelled() => break,
            result = stderr.read(&mut chunk) => result,
        };
        let Ok(count) = read else {
            break;
        };
        if count == 0 {
            break;
        }
        let mut guard = buffer.lock().unwrap_or_else(PoisonError::into_inner);
        let data = &chunk[..count];
        if data.len() >= max_bytes {
            guard.clear();
            guard.extend(&data[data.len() - max_bytes..]);
        } else {
            let overflow = guard
                .len()
                .saturating_add(data.len())
                .saturating_sub(max_bytes);
            if overflow > 0 {
                guard.drain(..overflow);
            }
            guard.extend(data);
        }
    }
}

impl Transport<RoleClient> for BoundedChildProcess {
    type Error = std::io::Error;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        let send = self.transport.send(item);
        let lifetime = self.lifetime.clone();
        async move {
            tokio::select! {
                biased;
                () = lifetime.cancelled() => Err(io::Error::new(io::ErrorKind::Interrupted, "MCP stdio transport closed")),
                result = send => result,
            }
        }
    }

    fn receive(&mut self) -> impl Future<Output = Option<RxJsonRpcMessage<RoleClient>>> + Send {
        self.transport.receive()
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        self.lifetime.cancel();
        self.transport.close().await?;
        if let Some(task) = self.stderr_task.take() {
            let _ = task.await;
        }
        (&mut self.child).await.map_err(io::Error::other)?
    }
}

impl Drop for BoundedChildProcess {
    fn drop(&mut self) {
        self.lifetime.cancel();
    }
}

async fn reap_child(mut child: Child, lifetime: CancellationToken) -> io::Result<()> {
    tokio::select! {
        result = child.wait() => { result?; }
        () = lifetime.cancelled() => {
            if child.try_wait()?.is_none() {
                child.kill().await?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rmcp::model::{
        CallToolRequestParams, ClientJsonRpcMessage, ClientRequest, PingRequest, RequestId,
    };
    use rmcp::service::ServiceExt;
    use serde_json::{Value, json};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::time::timeout;

    use super::*;

    const REAP_PROBE: &str = "SIUMAI_MCP_STDIO_REAP_PROBE";
    const CONFIG_PROBE: &str = "SIUMAI_MCP_STDIO_CONFIG_PROBE";
    const SECRET_ENV_KEY: &str = "SIUMAI_MCP_STDIO_SECRET_ENV";

    #[test]
    fn stalling_stdio_child_fixture() {
        if std::env::var_os(REAP_PROBE).is_some() {
            println!("ready to stall");
            loop {
                std::thread::park();
            }
        }
    }

    #[test]
    fn stdio_config_probe_fixture() {
        if std::env::var_os(CONFIG_PROBE).is_some() {
            use std::io::Write as _;
            let val = std::env::var(SECRET_ENV_KEY).unwrap_or_default();
            let cwd = std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            // Emit more than 64 bytes to stderr to test bounded capture without blocking.
            eprintln!("stderr-start:{}:stderr-end", "z".repeat(120));
            let _ = std::io::stderr().flush();
            println!("probe:{val}:{cwd}");
            let _ = std::io::stdout().flush();
        }
    }

    #[tokio::test]
    async fn stdio_config_applies_env_cwd_and_bounded_piped_stderr() {
        use secrecy::ExposeSecret as _;

        use crate::{McpStdioConfig, McpStdioStderr};

        let temp_dir = std::env::temp_dir();
        let config = McpStdioConfig::new(
            std::env::current_exe().unwrap(),
            [
                "--exact",
                "transport::stdio::tests::stdio_config_probe_fixture",
                "--nocapture",
            ],
        )
        .with_env(CONFIG_PROBE, "1")
        .unwrap()
        .with_env(SECRET_ENV_KEY, "TOP_SECRET_STDIO_TOKEN")
        .unwrap()
        .with_cwd(&temp_dir)
        .with_stderr(McpStdioStderr::piped_bounded(64).unwrap())
        .unwrap();

        let debug = format!("{config:?}");
        assert!(
            !debug.contains("TOP_SECRET_STDIO_TOKEN"),
            "McpStdioConfig Debug must redact secret env values: {debug}"
        );
        assert!(debug.contains("env_count: 2"));
        assert!(debug.contains("has_cwd: true"));

        // Invalid env key and zero-sized piped stderr fail validation.
        assert!(
            McpStdioConfig::new("demo", Vec::<&str>::new())
                .with_env("BAD=KEY", "value")
                .is_err()
        );
        assert!(McpStdioStderr::piped_bounded(0).is_err());

        let mut command = Command::new(&config.program);
        command.args(&config.args);
        if config.clear_env {
            command.env_clear();
        }
        for (key, value) in &config.env {
            command.env(key, value.expose_secret());
        }
        if let Some(dir) = &config.cwd {
            command.current_dir(dir);
        }

        let lifetime = CancellationToken::new();
        let (mut transport, stderr_buf) =
            BoundedChildProcess::spawn(command, 4096, config.stderr, lifetime.clone()).unwrap();
        let stderr_buf = stderr_buf.expect("PipedBounded must return a StderrBuffer");

        let mut observed_stdout = String::new();
        timeout(Duration::from_secs(5), async {
            let mut stdout = BufReader::new(transport.transport.reader.get_mut()).lines();
            while let Some(line) = stdout.next_line().await.unwrap() {
                if line.starts_with("probe:") {
                    observed_stdout = line;
                    break;
                }
            }
        })
        .await
        .unwrap();

        timeout(Duration::from_secs(5), &mut transport.child)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        assert!(observed_stdout.contains("probe:TOP_SECRET_STDIO_TOKEN:"));
        // Wait briefly for the stderr drainer task to flush.
        let mut excerpt = Vec::new();
        for _ in 0..40 {
            excerpt = stderr_buf
                .lock()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>();
            if !excerpt.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !excerpt.is_empty() && excerpt.len() <= 64,
            "captured stderr must be non-empty and bounded to <= 64 bytes, got {} bytes",
            excerpt.len()
        );
    }

    #[tokio::test]
    async fn cancellation_kills_and_reaps_a_real_stdio_child() {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "transport::stdio::tests::stalling_stdio_child_fixture",
                "--nocapture",
            ])
            .env(REAP_PROBE, "1");
        let lifetime = CancellationToken::new();
        let (mut transport, _) =
            BoundedChildProcess::spawn(command, 4096, McpStdioStderr::Inherit, lifetime.clone())
                .unwrap();
        let within = Duration::from_secs(5);
        timeout(within, async {
            let mut stdout = BufReader::new(transport.transport.reader.get_mut()).lines();
            while let Some(line) = stdout.next_line().await.unwrap() {
                if line.contains("ready to stall") {
                    return;
                }
            }
            panic!("child exited before signalling readiness");
        })
        .await
        .unwrap();
        assert!(!transport.child.is_finished());
        lifetime.cancel();
        timeout(within, &mut transport.child)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    fn ping() -> ClientJsonRpcMessage {
        ClientJsonRpcMessage::request(
            ClientRequest::PingRequest(PingRequest::default()),
            RequestId::Number(1),
        )
    }

    #[tokio::test]
    async fn outbound_message_is_rejected_before_stdio_write() {
        let (mut peer, transport_side) = tokio::io::duplex(256);
        let (reader, writer) = tokio::io::split(transport_side);
        let mut transport = BoundedIoTransport::new(reader, writer, 16);

        let error = transport.send(ping()).await.unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("exceeded 16 bytes"));
        let mut byte = [0_u8; 1];
        assert!(
            timeout(Duration::from_millis(25), peer.read(&mut byte))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn inbound_raw_limit_fails_an_established_rmcp_call() {
        let (client_side, server_side) = tokio::io::duplex(4096);
        let (reader, writer) = tokio::io::split(client_side);
        let transport = BoundedIoTransport::new(reader, writer, 512);
        let raw_server = tokio::spawn(async move {
            let (reader, mut writer) = tokio::io::split(server_side);
            let mut lines = BufReader::new(reader).lines();
            let initialize: Value = serde_json::from_str(
                &lines
                    .next_line()
                    .await
                    .unwrap()
                    .expect("initialize request"),
            )
            .unwrap();
            assert_eq!(initialize["method"], "initialize");
            let response = json!({
                "jsonrpc": "2.0",
                "id": initialize["id"],
                "result": {
                    "protocolVersion": initialize["params"]["protocolVersion"],
                    "capabilities": {},
                    "serverInfo": { "name": "raw-limit-probe", "version": "1" }
                }
            });
            writer
                .write_all(format!("{response}\n").as_bytes())
                .await
                .unwrap();
            let initialized: Value = serde_json::from_str(
                &lines
                    .next_line()
                    .await
                    .unwrap()
                    .expect("initialized notification"),
            )
            .unwrap();
            assert_eq!(initialized["method"], "notifications/initialized");

            let request: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().expect("tool request"))
                    .unwrap();
            assert_eq!(request["method"], "tools/call");
            let oversized = format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[]}}}}{}\n",
                request["id"],
                " ".repeat(1024),
            );
            writer.write_all(oversized.as_bytes()).await.unwrap();
        });
        let service = ().serve(transport).await.unwrap();

        let result = timeout(
            Duration::from_secs(1),
            service
                .peer()
                .call_tool(CallToolRequestParams::new("raw_limit_probe")),
        )
        .await
        .expect("oversized response must settle the caller");

        assert!(result.is_err());
        raw_server.await.unwrap();
        let _ = service.cancel().await;
    }
}
