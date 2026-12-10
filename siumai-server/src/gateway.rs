use std::collections::HashSet;
use std::sync::Arc;

use siumai_core::{
    CallOptions, Error, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, RouteId,
};
use siumai_runtime::tool::{
    ApprovalDecider, ApprovalDecisionFuture, ApprovalPolicyFingerprint, ApprovalRequest, ToolSet,
};
use siumai_runtime::{Agent, RunOutcome, RunStream, StepOptions, ToolOutcomePolicy};
use thiserror::Error;

use crate::ServerTrustContext;

/// Host policy for a required local tool call under an authenticated request.
pub trait TrustedApprovalDecider: Send + Sync + 'static {
    fn decide<'a>(
        &'a self,
        trust: &'a ServerTrustContext,
        request: &'a ApprovalRequest,
    ) -> ApprovalDecisionFuture<'a>;

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint;
}

/// Server gateway configuration or runtime failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ServerGatewayError {
    #[error("local tool execution is disabled for this route")]
    LocalToolsDisabled,
    #[error("authenticated request route does not match the trusted tool route")]
    TrustRouteMismatch,
    #[error("configured tool route does not match the model's Registry route")]
    ModelRouteMismatch,
    #[error(transparent)]
    Runtime(#[from] Error),
}

#[derive(Clone)]
struct LocalToolRoute {
    route: RouteId,
    tools: ToolSet,
    approvals: Arc<dyn TrustedApprovalDecider>,
}

struct BoundApprovalDecider {
    trust: ServerTrustContext,
    inner: Arc<dyn TrustedApprovalDecider>,
}

impl ApprovalDecider for BoundApprovalDecider {
    fn decide<'a>(&'a self, request: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        self.inner.decide(&self.trust, request)
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        self.inner.fingerprint()
    }
}

/// Clone-cheap server route over one model and one shared runtime.
///
/// `generate` and `stream` are always single-call routes. The host must call
/// [`ServerGateway::enable_local_tools`] and then use `run`/`run_stream` to
/// enter the explicit tool-loop surface.
#[derive(Clone)]
pub struct ServerGateway {
    model: Arc<dyn LanguageModel>,
    step_options: StepOptions,
    local_tools: Option<LocalToolRoute>,
    tool_outcome_policy: ToolOutcomePolicy,
}

impl std::fmt::Debug for ServerGateway {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ServerGateway")
            .field("descriptor", self.model.descriptor())
            .field("route", &self.model.route_id())
            .field("local_tools_enabled", &self.local_tools.is_some())
            .field(
                "local_tool_route",
                &self.local_tools.as_ref().map(|route| &route.route),
            )
            .finish_non_exhaustive()
    }
}

impl ServerGateway {
    pub fn new(model: Arc<dyn LanguageModel>) -> Self {
        Self {
            model,
            step_options: StepOptions::default(),
            local_tools: None,
            tool_outcome_policy: ToolOutcomePolicy::default(),
        }
    }

    /// Set provider defaults for trusted runs. Single model calls use their supplied `CallOptions`.
    pub fn with_step_options(mut self, options: StepOptions) -> Self {
        self.step_options = options;
        self
    }

    /// Install trusted host bindings for this route.
    ///
    /// Client-supplied tool definitions remain untrusted request data. The
    /// runtime rejects collisions with this frozen catalog before dispatch.
    pub fn enable_local_tools(
        mut self,
        route: RouteId,
        tools: ToolSet,
        approvals: Arc<dyn TrustedApprovalDecider>,
    ) -> Self {
        self.local_tools = Some(LocalToolRoute {
            route,
            tools,
            approvals,
        });
        self
    }

    pub fn with_tool_outcome_policy(mut self, policy: ToolOutcomePolicy) -> Self {
        self.tool_outcome_policy = policy;
        self
    }

    pub fn local_tools_enabled(&self) -> bool {
        self.local_tools.is_some()
    }

    pub fn local_tool_route(&self) -> Option<&RouteId> {
        self.local_tools.as_ref().map(|route| &route.route)
    }

    /// Execute exactly one model call. Local bindings are never consulted.
    pub async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, ServerGatewayError> {
        let options = self.prepare_single_call(&request, options)?;
        self.model
            .generate(request, options)
            .await
            .map_err(Into::into)
    }

    /// Establish exactly one provider stream. Local bindings are never consulted.
    pub async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, ServerGatewayError> {
        let options = self.prepare_single_call(&request, options)?;
        self.model
            .stream(request, options)
            .await
            .map_err(Into::into)
    }

    /// Run an enabled tool route to settlement, including a possible approval suspension.
    pub async fn run(
        &self,
        trust: &ServerTrustContext,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<RunOutcome<String>, ServerGatewayError> {
        let options = resolve_options(options)?;
        self.trusted_agent(trust)?
            .generate(request)
            .call_options(options)
            .await
            .map_err(Into::into)
    }

    /// Stream a trusted run. [`RunStream::finish`] yields any pending approval suspension.
    pub async fn run_stream(
        &self,
        trust: &ServerTrustContext,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<RunStream, ServerGatewayError> {
        let options = resolve_options(options)?;
        self.trusted_agent(trust)?
            .stream(request)
            .call_options(options)
            .await
            .map_err(Into::into)
    }

    fn prepare_single_call(
        &self,
        request: &LanguageRequest,
        options: CallOptions,
    ) -> Result<CallOptions, ServerGatewayError> {
        let options = resolve_options(options)?;
        request.validate().map_err(|source| {
            Error::invalid_input("invalid language request").with_source(source)
        })?;
        if options.tools_disabled() && !self.model.supports_tool_suppression() {
            return Err(
                Error::unsupported("selected model does not enforce tool suppression").into(),
            );
        }
        Ok(options)
    }

    fn trusted_agent(&self, trust: &ServerTrustContext) -> Result<Agent, ServerGatewayError> {
        let route = self
            .local_tools
            .as_ref()
            .ok_or(ServerGatewayError::LocalToolsDisabled)?;
        if trust.route() != &route.route {
            return Err(ServerGatewayError::TrustRouteMismatch);
        }
        if !model_matches_route(self.model.as_ref(), &route.route) {
            return Err(ServerGatewayError::ModelRouteMismatch);
        }

        let approvals: Arc<dyn ApprovalDecider> = Arc::new(BoundApprovalDecider {
            trust: trust.clone(),
            inner: Arc::clone(&route.approvals),
        });
        Ok(Agent::builder(self.model.clone())
            .tool_set(route.tools.clone())
            .step_options(self.step_options.clone())
            .approval_decider(approvals)
            .allowed_route(route.route.clone())
            .tool_outcome_policy(self.tool_outcome_policy)
            .build()?)
    }
}

const MAX_GATEWAY_FALLBACK_DEPTH: usize = 16;

fn model_matches_route(model: &(dyn LanguageModel + 'static), route: &RouteId) -> bool {
    fn visit(
        model: &(dyn LanguageModel + 'static),
        route: &RouteId,
        depth: usize,
        matched: &mut HashSet<(*const dyn LanguageModel, usize)>,
    ) -> bool {
        let key = (std::ptr::from_ref(model), depth);
        if matched.contains(&key) {
            return true;
        }
        if model
            .route_id()
            .is_some_and(|model_route| model_route != route)
        {
            return false;
        }
        if let Some(plan) = model.fallback_plan()
            && (depth >= MAX_GATEWAY_FALLBACK_DEPTH
                || !plan
                    .candidates()
                    .iter()
                    .all(|candidate| visit(candidate.as_ref(), route, depth + 1, matched)))
        {
            return false;
        }
        matched.insert(key);
        true
    }

    visit(model, route, 0, &mut HashSet::new())
}

fn resolve_options(options: CallOptions) -> Result<CallOptions, ServerGatewayError> {
    options
        .resolve_deadline()
        .map_err(Error::from)
        .map_err(ServerGatewayError::from)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use async_trait::async_trait;
    use siumai_core::stream::established_stream;
    use siumai_core::{
        ContentPart, FallbackPlan, FallbackPolicy, LanguageCompletionReason, LanguageStream,
        LanguageStreamEvent, Message, MessageRole, Model, ModelDescriptor, ModelFamily, ModelId,
        ProviderId, StreamTerminal, Usage,
    };
    use siumai_runtime::approval::TrustIdentity;
    use siumai_runtime::tool::{ApprovalDecision, ApprovalDecisionError};

    use super::*;

    struct NeverCalledModel {
        descriptor: ModelDescriptor,
    }

    struct RecordingModel {
        descriptor: ModelDescriptor,
        generate_options: Mutex<Vec<CallOptions>>,
        stream_options: Mutex<Vec<CallOptions>>,
    }

    struct AwaitExternal {
        fingerprint: ApprovalPolicyFingerprint,
    }

    impl AwaitExternal {
        fn new() -> Self {
            Self {
                fingerprint: ApprovalPolicyFingerprint::new("test.server-approval.v1").unwrap(),
            }
        }
    }

    impl TrustedApprovalDecider for AwaitExternal {
        fn decide<'a>(
            &'a self,
            _trust: &'a ServerTrustContext,
            _request: &'a ApprovalRequest,
        ) -> ApprovalDecisionFuture<'a> {
            Box::pin(async {
                Ok::<ApprovalDecision, ApprovalDecisionError>(ApprovalDecision::AwaitExternal)
            })
        }

        fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
            &self.fingerprint
        }
    }

    impl NeverCalledModel {
        fn new() -> Self {
            Self {
                descriptor: ModelDescriptor::new(
                    ProviderId::new("test").unwrap(),
                    ModelId::new("never-called").unwrap(),
                    ModelFamily::Language,
                ),
            }
        }
    }

    impl RecordingModel {
        fn new() -> Self {
            Self {
                descriptor: ModelDescriptor::new(
                    ProviderId::new("test").unwrap(),
                    ModelId::new("recording").unwrap(),
                    ModelFamily::Language,
                ),
                generate_options: Mutex::new(Vec::new()),
                stream_options: Mutex::new(Vec::new()),
            }
        }
    }

    impl Model for NeverCalledModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    impl Model for RecordingModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    #[async_trait]
    impl LanguageModel for RecordingModel {
        async fn generate(
            &self,
            _request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            self.generate_options.lock().unwrap().push(options);
            Ok(LanguageResponse::completed(
                vec![ContentPart::Text {
                    text: "ok".to_string(),
                }],
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap())
        }

        async fn stream(
            &self,
            _request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            self.stream_options.lock().unwrap().push(options.clone());
            let cancellation = options.cancellation().clone();
            let response = LanguageResponse::completed(
                vec![ContentPart::Text {
                    text: "done".to_string(),
                }],
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap();
            Ok(established_stream(cancellation, |_| {
                futures::stream::iter([Ok(LanguageStreamEvent::Terminal(
                    StreamTerminal::Completed {
                        response: Box::new(response),
                    },
                ))])
            }))
        }
    }

    #[async_trait]
    impl LanguageModel for NeverCalledModel {
        async fn generate(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            panic!("disabled route must not invoke the model")
        }

        async fn stream(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            panic!("disabled route must not invoke the model")
        }
    }

    #[tokio::test]
    async fn local_tool_route_is_default_deny() {
        let gateway = ServerGateway::new(Arc::new(NeverCalledModel::new()));
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);
        let trust = ServerTrustContext::new(
            TrustIdentity::new("issuer", "audience", "subject", "tenant").unwrap(),
            RouteId::new("tools").unwrap(),
        );

        let error = gateway
            .run(&trust, request, CallOptions::default())
            .await
            .unwrap_err();

        assert!(matches!(error, ServerGatewayError::LocalToolsDisabled));
    }

    #[tokio::test]
    async fn gateway_preserves_resolved_call_intent_for_single_and_runtime_routes() {
        let model = Arc::new(RecordingModel::new());
        let route = RouteId::new("tools").unwrap();
        let gateway = ServerGateway::new(model.clone()).enable_local_tools(
            route.clone(),
            ToolSet::default(),
            Arc::new(AwaitExternal::new()),
        );
        let trust = ServerTrustContext::new(
            TrustIdentity::new("issuer", "audience", "subject", "tenant").unwrap(),
            route,
        );
        let options = || {
            CallOptions::default()
                .with_timeout(Duration::from_secs(1))
                .unwrap()
                .with_max_attempts(2)
                .unwrap()
        };
        let generate_options = options();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let generate_invoked_at = Instant::now();

        gateway
            .generate(
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                generate_options,
            )
            .await
            .unwrap();

        {
            let generate_options = model.generate_options.lock().unwrap();
            assert_eq!(generate_options.len(), 1);
            assert_eq!(generate_options[0].timeout(), None);
            assert_eq!(generate_options[0].retry().maximum_attempts(), Some(2));
            assert!(
                generate_options[0].deadline().unwrap()
                    >= generate_invoked_at + Duration::from_millis(925)
            );
        }

        let run_options = options();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let run_invoked_at = Instant::now();
        let terminal = gateway
            .run(
                &trust,
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                run_options,
            )
            .await
            .unwrap();
        assert!(matches!(terminal, RunOutcome::Completed(_)));
        let generate_options = model.generate_options.lock().unwrap();
        assert_eq!(generate_options.len(), 2);
        assert_eq!(generate_options[1].timeout(), None);
        assert_eq!(generate_options[1].retry().maximum_attempts(), Some(2));
        assert!(
            generate_options[1].deadline().unwrap() >= run_invoked_at + Duration::from_millis(925)
        );
    }

    #[tokio::test]
    async fn gateway_resolves_call_options_before_route_policy_work() {
        let gateway = ServerGateway::new(Arc::new(NeverCalledModel::new())).enable_local_tools(
            RouteId::new("tools").unwrap(),
            ToolSet::default(),
            Arc::new(AwaitExternal::new()),
        );
        let wrong_trust = ServerTrustContext::new(
            TrustIdentity::new("issuer", "audience", "subject", "tenant").unwrap(),
            RouteId::new("other-route").unwrap(),
        );

        let error = gateway
            .run(
                &wrong_trust,
                LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]),
                CallOptions::default().with_timeout(Duration::MAX).unwrap(),
            )
            .await
            .unwrap_err();

        assert!(matches!(
            error,
            ServerGatewayError::Runtime(error) if error.kind() == siumai_core::ErrorKind::InvalidInput
        ));
    }

    #[tokio::test]
    async fn trusted_tool_route_rejects_cross_route_context() {
        let gateway = ServerGateway::new(Arc::new(NeverCalledModel::new())).enable_local_tools(
            RouteId::new("tools").unwrap(),
            ToolSet::default(),
            Arc::new(AwaitExternal::new()),
        );
        let trust = ServerTrustContext::new(
            TrustIdentity::new("issuer", "audience", "subject", "tenant").unwrap(),
            RouteId::new("other-route").unwrap(),
        );
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);

        let error = gateway
            .run(&trust, request, CallOptions::default())
            .await
            .unwrap_err();

        assert!(matches!(error, ServerGatewayError::TrustRouteMismatch));
    }

    struct RoutedGatewayModel {
        descriptor: ModelDescriptor,
        route: RouteId,
    }

    impl Model for RoutedGatewayModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }

        fn route_id(&self) -> Option<&RouteId> {
            Some(&self.route)
        }
    }

    #[async_trait]
    impl LanguageModel for RoutedGatewayModel {
        async fn generate(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            panic!("model must not be called when route check fails")
        }

        async fn stream(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            panic!("model must not be called when route check fails")
        }
    }

    #[tokio::test]
    async fn trusted_tool_route_rejects_nested_and_wrapped_fallback_route_mismatch() {
        use siumai_core::{
            DefaultSettingsMiddleware, FallbackLanguageModel, GenerationConfig, wrap_language_model,
        };

        let route_a = RouteId::new("route-a").unwrap();
        let route_b = RouteId::new("route-b").unwrap();
        let make_model = |route: RouteId| RoutedGatewayModel {
            descriptor: ModelDescriptor::new(
                ProviderId::new("test").unwrap(),
                ModelId::new("model").unwrap(),
                ModelFamily::Language,
            ),
            route,
        };

        let inner = FallbackLanguageModel::builder(make_model(route_a.clone()))
            .fallback(make_model(route_b))
            .build()
            .unwrap();
        let nested = FallbackLanguageModel::builder(inner.clone())
            .fallback(make_model(route_a.clone()))
            .build()
            .unwrap();
        let wrapped = wrap_language_model(inner)
            .layer(DefaultSettingsMiddleware::new(GenerationConfig::default()));

        let trust = ServerTrustContext::new(
            TrustIdentity::new("issuer", "audience", "subject", "tenant").unwrap(),
            route_a.clone(),
        );
        let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);

        for model in [
            Arc::new(nested) as Arc<dyn LanguageModel>,
            Arc::new(wrapped) as Arc<dyn LanguageModel>,
        ] {
            let gateway = ServerGateway::new(model).enable_local_tools(
                route_a.clone(),
                ToolSet::default(),
                Arc::new(AwaitExternal::new()),
            );
            let error = gateway
                .run(&trust, request.clone(), CallOptions::default())
                .await
                .unwrap_err();
            assert!(matches!(error, ServerGatewayError::ModelRouteMismatch));
        }
    }

    struct RouteGraphModel {
        model: RoutedGatewayModel,
        candidates: Vec<Arc<dyn LanguageModel>>,
        policy: FallbackPolicy,
        checks: Arc<AtomicUsize>,
    }

    impl Model for RouteGraphModel {
        fn descriptor(&self) -> &ModelDescriptor {
            self.model.descriptor()
        }

        fn route_id(&self) -> Option<&RouteId> {
            self.checks.fetch_add(1, Ordering::Relaxed);
            self.model.route_id()
        }
    }

    #[async_trait]
    impl LanguageModel for RouteGraphModel {
        async fn generate(
            &self,
            request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            self.model.generate(request, options).await
        }

        async fn stream(
            &self,
            request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            self.model.stream(request, options).await
        }

        fn fallback_plan(&self) -> Option<FallbackPlan<'_>> {
            (!self.candidates.is_empty())
                .then(|| FallbackPlan::new(&self.candidates, &self.policy, None))
        }
    }

    fn route_graph_node(
        route: &RouteId,
        checks: &Arc<AtomicUsize>,
        candidates: Vec<Arc<dyn LanguageModel>>,
    ) -> Arc<dyn LanguageModel> {
        Arc::new(RouteGraphModel {
            model: RoutedGatewayModel {
                descriptor: NeverCalledModel::new().descriptor,
                route: route.clone(),
            },
            candidates,
            policy: FallbackPolicy::default(),
            checks: Arc::clone(checks),
        })
    }

    #[test]
    fn shared_fallback_dag_checks_each_node_once_at_the_same_depth() {
        let route = RouteId::new("tools").unwrap();
        let checks = Arc::new(AtomicUsize::new(0));
        let mut root = route_graph_node(&route, &checks, Vec::new());
        for _ in 0..8 {
            root = route_graph_node(&route, &checks, vec![root; 4]);
        }
        assert!(model_matches_route(root.as_ref(), &route));
        assert_eq!(checks.load(Ordering::Relaxed), 9);
    }

    #[test]
    fn shared_fallback_checked_shallow_is_still_rejected_at_depth_limit() {
        let route = RouteId::new("tools").unwrap();
        let checks = Arc::new(AtomicUsize::new(0));
        let leaf = route_graph_node(&route, &checks, Vec::new());
        let shared = route_graph_node(&route, &checks, vec![leaf]);
        let mut deep = Arc::clone(&shared);
        for _ in 0..MAX_GATEWAY_FALLBACK_DEPTH - 1 {
            deep = route_graph_node(&route, &checks, vec![deep]);
        }
        assert!(model_matches_route(deep.as_ref(), &route));

        let root = route_graph_node(&route, &checks, vec![shared, deep]);
        assert!(!model_matches_route(root.as_ref(), &route));
    }
}
