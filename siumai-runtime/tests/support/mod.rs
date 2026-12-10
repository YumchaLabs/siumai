use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Error, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, Model,
    ModelDescriptor, RouteId, StructuredOutputSchemaRules,
};

#[derive(Clone)]
pub struct FixtureModel {
    pub mock: MockLanguageModel,
    pub rules: StructuredOutputSchemaRules,
    pub route: Option<RouteId>,
    pub options: Arc<Mutex<Vec<CallOptions>>>,
}

impl FixtureModel {
    pub fn new(mock: MockLanguageModel, rules: StructuredOutputSchemaRules) -> Self {
        Self {
            mock,
            rules,
            route: None,
            options: Arc::default(),
        }
    }
}

impl Model for FixtureModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.mock.descriptor()
    }
    fn route_id(&self) -> Option<&RouteId> {
        self.route.as_ref()
    }
}

#[async_trait]
impl LanguageModel for FixtureModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        self.options.lock().unwrap().push(options.clone());
        self.mock.generate(request, options).await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        self.options.lock().unwrap().push(options.clone());
        self.mock.stream(request, options).await
    }

    fn structured_output_schema_rules(&self) -> StructuredOutputSchemaRules {
        self.rules
    }
    fn supports_tool_suppression(&self) -> bool {
        self.mock.supports_tool_suppression()
    }
}
