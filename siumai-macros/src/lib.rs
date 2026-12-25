//! Procedural macros for defining typed, callable Siumai tools.
//!
//! This crate provides the [`tool`] attribute macro (re-exported as `#[siumai::tool]` when the
//! `macros` feature is enabled on `siumai`).
//!
//! # How `#[tool]` Works
//!
//! - **Preserves the original function**: the annotated `fn` or `async fn` remains directly
//!   callable in normal Rust code and unit tests with its original signature (minus `#[state]`
//!   helper attributes).
//! - **Generates a typed factory**: emits a sibling `<fn>_tool(...) -> siumai_runtime::Tool`
//!   factory (customizable via `factory = "..."`) with the same visibility and generics.
//! - **Injects host state & runtime context**: parameters marked `#[state]` become owned,
//!   `Clone + Send + Sync + 'static` factory arguments excluded from the model's JSON Schema; an
//!   optional `ToolContext` parameter receives per-invocation runtime metadata and cancellation.
//! - **Derives schemas & execution metadata**: remaining parameters form a `serde::Deserialize +
//!   schemars::JsonSchema` input schema, doc comments become the default tool description, and
//!   attributes configure `name`, `description`, `read_only`, `parallel_safe`, `needs_approval`,
//!   `to_model_output`, `strict`, `input_examples`, `allowed_callers`, `blocking`, `revision`, and
//!   `crate`.
//!
//! See [`tool`] for full attribute documentation and examples.

#![deny(unsafe_code)]

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Expr, ExprLit, FnArg, GenericParam, Ident, ItemFn, Lit, LitStr, Meta, Pat, Path,
    Token, Type, parse_macro_input,
};

#[derive(Default)]
struct ToolAttrArgs {
    name: Option<String>,
    factory: Option<Ident>,
    description: Option<String>,
    revision: Option<String>,
    read_only: bool,
    parallel_safe: bool,
    approval: Option<ToolApproval>,
    blocking: bool,
    strict: bool,
    to_model_output: Option<Path>,
    input_examples: Option<Expr>,
    allowed_callers: Vec<LitStr>,
    runtime_crate: Option<Path>,
}

enum ToolApproval {
    Required,
    Predicate(Path),
}

impl Parse for ToolAttrArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut args = Self::default();
        let metas = Punctuated::<Meta, Token![,]>::parse_terminated(input)?;
        for meta in metas {
            let name = meta.path().get_ident().map(Ident::to_string);
            match (name.as_deref(), meta) {
                (Some("read_only"), Meta::Path(_)) => args.read_only = true,
                (Some("parallel_safe"), Meta::Path(_)) => args.parallel_safe = true,
                (Some("blocking"), Meta::Path(_)) => args.blocking = true,
                (Some("strict"), Meta::Path(_)) => args.strict = true,
                (Some("name"), Meta::NameValue(nv)) => {
                    args.name = Some(expect_string_lit(&nv.value)?);
                }
                (Some("factory"), Meta::NameValue(nv)) => {
                    let name = expect_string_lit(&nv.value)?;
                    let factory = syn::parse_str::<Ident>(&name).map_err(|_| {
                        syn::Error::new_spanned(&nv.value, "expected a Rust function name")
                    })?;
                    args.factory = Some(factory);
                }
                (Some("description"), Meta::NameValue(nv)) => {
                    args.description = Some(expect_string_lit(&nv.value)?);
                }
                (Some("revision"), Meta::NameValue(nv)) => {
                    args.revision = Some(expect_string_lit(&nv.value)?);
                }
                (Some("crate"), Meta::NameValue(nv)) => {
                    args.runtime_crate = Some(expect_path(&nv.value)?);
                }
                (Some("to_model_output"), Meta::NameValue(nv)) => {
                    args.to_model_output = Some(expect_path(&nv.value)?);
                }
                (Some("needs_approval"), meta) => {
                    if args.approval.is_some() {
                        return Err(syn::Error::new_spanned(meta, "duplicate `needs_approval`"));
                    }
                    args.approval = Some(match meta {
                        Meta::Path(_) => ToolApproval::Required,
                        Meta::NameValue(nv) => ToolApproval::Predicate(expect_path(&nv.value)?),
                        _ => {
                            return Err(syn::Error::new_spanned(
                                meta,
                                "use `needs_approval` or `needs_approval = \"path\"`",
                            ));
                        }
                    });
                }
                (Some("input_examples"), Meta::NameValue(nv)) => {
                    args.input_examples = Some(nv.value);
                }
                (Some("allowed_callers"), Meta::List(list)) => {
                    args.allowed_callers = list
                        .parse_args_with(Punctuated::<LitStr, Token![,]>::parse_terminated)?
                        .into_iter()
                        .collect();
                }
                (_, unsupported) => {
                    return Err(syn::Error::new_spanned(
                        unsupported,
                        "unsupported #[tool] argument",
                    ));
                }
            }
        }
        Ok(args)
    }
}

fn expect_path(expr: &Expr) -> syn::Result<Path> {
    syn::parse_str(&expect_string_lit(expr)?)
        .map_err(|_| syn::Error::new_spanned(expr, "expected a Rust path"))
}

fn expect_string_lit(expr: &Expr) -> syn::Result<String> {
    if let Expr::Lit(ExprLit {
        lit: Lit::Str(s), ..
    }) = expr
    {
        Ok(s.value())
    } else {
        Err(syn::Error::new_spanned(expr, "expected a string literal"))
    }
}

fn extract_doc_comment(attrs: &[Attribute]) -> String {
    let mut lines = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("doc") {
            continue;
        }
        if let Meta::NameValue(nv) = &attr.meta
            && let Expr::Lit(ExprLit {
                lit: Lit::Str(s), ..
            }) = &nv.value
        {
            lines.push(s.value().trim().to_string());
        }
    }
    lines.join("\n").trim().to_string()
}

fn resolve_runtime_path(override_path: Option<Path>) -> (TokenStream2, String) {
    if let Some(path) = override_path {
        let s = quote!(#path).to_string().replace(' ', "");
        return (quote!(#path), s);
    }

    if let Ok(found) = crate_name("siumai") {
        return match found {
            FoundCrate::Itself => (
                quote!(::siumai::__private::siumai_runtime),
                "::siumai::__private::siumai_runtime".to_string(),
            ),
            FoundCrate::Name(name) => {
                let ident = Ident::new(&name, Span::call_site());
                (
                    quote!(::#ident::__private::siumai_runtime),
                    format!("::{name}::__private::siumai_runtime"),
                )
            }
        };
    }

    if let Ok(found) = crate_name("siumai-runtime") {
        return match found {
            FoundCrate::Itself => {
                let is_lib_itself = std::env::var("CARGO_CRATE_NAME").as_deref()
                    == Ok("siumai_runtime")
                    && std::env::var_os("CARGO_BIN_NAME").is_none()
                    && std::env::var_os("UNSTABLE_RUSTDOC_TEST_PATH").is_none();
                if is_lib_itself {
                    (quote!(crate), "crate".to_string())
                } else {
                    (quote!(::siumai_runtime), "::siumai_runtime".to_string())
                }
            }
            FoundCrate::Name(name) => {
                let ident = Ident::new(&name, Span::call_site());
                (quote!(::#ident), format!("::{name}"))
            }
        };
    }

    (quote!(::siumai_runtime), "::siumai_runtime".to_string())
}

fn is_tool_context_type(ty: &Type) -> bool {
    const CONTEXT_PATHS: &[&[&str]] = &[
        &["ToolContext"],
        &["siumai", "runtime", "ToolContext"],
        &["siumai_runtime", "ToolContext"],
        &["siumai_runtime", "tool", "ToolContext"],
    ];
    let Type::Path(path) = ty else {
        return false;
    };
    let segments = &path.path.segments;
    path.qself.is_none()
        && (path.path.leading_colon.is_none() || segments.len() > 1)
        && CONTEXT_PATHS.iter().any(|expected| {
            segments.len() == expected.len()
                && segments
                    .iter()
                    .zip(expected.iter())
                    .all(|(segment, name)| segment.ident == *name && segment.arguments.is_none())
        })
}

fn parameter_type(mut ty: &Type) -> &Type {
    loop {
        ty = match ty {
            Type::Group(group) => &group.elem,
            Type::Paren(paren) => &paren.elem,
            _ => return ty,
        };
    }
}

/// Define an executable Siumai tool from a safe `fn` or `async fn`.
///
/// The original function stays directly callable. The generated `<function>_tool` factory
/// has the same visibility and generic bounds. For a stateless tool, register either
/// `.tool(get_weather_tool)` or `.tool(get_weather_tool())`. Use explicit generic arguments
/// on the factory when its state parameters do not let Rust infer them. An optional
/// `ToolContext` parameter receives runtime metadata when the runtime calls the function.
/// Import the runtime type as `ToolContext` or use a canonical qualified path such as
/// `siumai::runtime::ToolContext` or `siumai_runtime::ToolContext`.
///
/// Parameters marked `#[state]` become constructor arguments in declaration order. Each
/// value must be owned and implement `Clone + Send + Sync + 'static`. The tool clones these
/// values per invocation and excludes them from the model-visible schema.
///
/// The implementation may return a serializable value, `ToolOutput`, or `Result` with either
/// success type. Use `ToolError` for model-visible recoverable failures or to end the run with
/// the original SDK error. Ordinary `Result` errors become sanitized recoverable failures.
/// Use `#[tool(blocking)]` for synchronous blocking I/O or heavy CPU work. The
/// runtime bounds the number of blocking jobs across callers. Running synchronous code can use
/// `ToolContext::cancellation()` to stop cooperatively after a timeout or cancellation.
/// Plain synchronous tools run directly on the calling async task.
///
/// When changing injected state, construct the replacement tool with a new non-secret revision
/// using `.with_revision(...)`. Frozen calls and approvals are scoped to that revision.
///
/// ```
/// use std::sync::Arc;
/// use siumai_macros::tool;
///
/// #[tool]
/// fn greet(#[state] prefix: Arc<str>, name: String) -> String {
///     format!("{prefix}, {name}!")
/// }
///
/// assert_eq!(greet(Arc::from("Hi"), "Sam".into()), "Hi, Sam!");
/// let greeting = greet_tool(Arc::from("Hello"));
/// assert_eq!(greeting.as_binding().unwrap().name(), "greet");
/// ```
///
/// For parallel scheduling, the runtime requires both a read-only effect and parallel-safe
/// concurrency. `read_only` sets both. `parallel_safe` alone leaves the tool side-effecting,
/// so the runtime still schedules it sequentially.
///
/// ```
/// use siumai_macros::tool;
/// use siumai_runtime::tool::{ToolConcurrency, ToolEffect};
///
/// #[tool(read_only, parallel_safe)]
/// fn lookup(id: u32) -> u32 {
///     id
/// }
///
/// let lookup = lookup_tool();
/// let binding = lookup.as_binding().unwrap();
/// assert_eq!(binding.effect(), ToolEffect::ReadOnly);
/// assert!(matches!(binding.concurrency(), ToolConcurrency::SafeParallel { .. }));
/// ```
///
/// ```compile_fail
/// use siumai_macros::tool;
///
/// #[tool]
/// fn borrowed_state(#[state] prefix: &str) -> String {
///     prefix.to_owned()
/// }
/// ```
///
/// ```compile_fail
/// use siumai_macros::tool;
/// use siumai_runtime::ToolContext;
///
/// #[tool]
/// fn duplicate_context(first: ToolContext, second: ToolContext) {}
/// ```
///
/// ```compile_fail
/// use siumai_macros::tool;
///
/// #[tool]
/// unsafe fn unsafe_tool() {}
/// ```
///
/// ```compile_fail
/// use siumai_macros::tool;
///
/// #[tool(blocking)]
/// async fn async_tool() {}
/// ```
///
/// # Attributes
/// - `description = "..."` — tool description (defaults to the function's `///` doc comments)
/// - `name = "..."` — wire tool name (defaults to the Rust function name)
/// - `factory = "..."` — override the generated factory function name
/// - `read_only` — marks the tool as read-only and parallel-safe
/// - `parallel_safe` — sets the concurrency flag without changing the tool effect
/// - `needs_approval` — requires explicit host approval before execution
/// - `needs_approval = "path"` — use `Fn(&Value) -> bool` on the validated arguments
/// - `to_model_output = "path"` — use `Fn(Value) -> ToolOutput` to map a successful result
/// - `strict` — store a strict schema hint on the binding
/// - `input_examples = [...]` — store an iterable of JSON examples on the binding
/// - `allowed_callers("direct", "code_execution")` — store caller labels on the binding
/// - `blocking` — runs a synchronous function on a bounded Tokio blocking pool
/// - `revision = "..."` — sets the host-controlled binding revision (defaults to `"v1"`)
/// - `crate = "path::to::siumai_runtime"` — override runtime crate path
#[proc_macro_attribute]
pub fn tool(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as ToolAttrArgs);
    let func = parse_macro_input!(item as ItemFn);

    match expand_tool(args, func) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Generated generic factories supply the type of each model-visible field to the local
/// argument struct so its derives do not need to capture the enclosing type parameters.
fn expand_tool(args: ToolAttrArgs, mut func: ItemFn) -> syn::Result<TokenStream2> {
    match func.sig.safety {
        syn::Safety::Unsafe(unsafety) => {
            return Err(syn::Error::new_spanned(
                unsafety,
                "#[tool] does not support unsafe functions",
            ));
        }
        syn::Safety::Safe(safe_token) => {
            return Err(syn::Error::new_spanned(
                safe_token,
                "#[tool] does not support explicit `safe` qualifiers",
            ));
        }
        syn::Safety::Default => {}
    }
    if args.blocking
        && let Some(asyncness) = func.sig.asyncness
    {
        return Err(syn::Error::new_spanned(
            asyncness,
            "#[tool(blocking)] requires a synchronous function",
        ));
    }

    let vis = &func.vis;
    let fn_ident = &func.sig.ident;
    let factory_ident = args
        .factory
        .unwrap_or_else(|| format_ident!("{}_tool", fn_ident));
    if factory_ident.unraw() == fn_ident.unraw() {
        return Err(syn::Error::new_spanned(
            factory_ident,
            "the tool factory name must differ from the original function name",
        ));
    }
    let tool_name = args.name.unwrap_or_else(|| fn_ident.unraw().to_string());
    let description = args
        .description
        .unwrap_or_else(|| extract_doc_comment(&func.attrs));
    let (rt_path, rt_path_str) = resolve_runtime_path(args.runtime_crate);
    let serde_crate_str = format!("{rt_path_str}::__private::serde");
    let schemars_crate_str = format!("{rt_path_str}::__private::schemars");

    let mut arg_fields = Vec::new();
    let mut arg_field_params = Vec::new();
    let mut arg_field_types = Vec::new();
    let mut call_args = Vec::new();
    let mut state_params = Vec::new();
    let mut state_clones = Vec::new();
    let mut has_context = false;
    let is_generic = !func.sig.generics.params.is_empty();
    let decoded_args = Ident::new("__args", Span::mixed_site());
    let context = Ident::new("__ctx", Span::mixed_site());

    for input in &mut func.sig.inputs {
        let FnArg::Typed(pat_type) = input else {
            return Err(syn::Error::new_spanned(
                input,
                "#[tool] cannot be used on methods with `self`; wrap state in Arc with Tool::typed",
            ));
        };
        let ident = match pat_type.pat.as_ref() {
            Pat::Ident(pat_ident) if pat_ident.subpat.is_none() => &pat_ident.ident,
            pat => {
                return Err(syn::Error::new_spanned(
                    pat,
                    "#[tool] parameters must be simple identifiers",
                ));
            }
        };
        let ty = &pat_type.ty;
        let base_ty = parameter_type(ty);
        if matches!(base_ty, Type::ImplTrait(_)) {
            return Err(syn::Error::new_spanned(
                ty,
                "#[tool] requires a concrete type for each parameter",
            ));
        }

        let mut state_attrs = pat_type
            .attrs
            .iter()
            .filter(|attr| attr.path().is_ident("state"));
        if let Some(attr) = state_attrs.next() {
            if !matches!(attr.meta, Meta::Path(_)) || state_attrs.next().is_some() {
                return Err(syn::Error::new_spanned(
                    attr,
                    "use a single #[state] attribute without arguments",
                ));
            }
            if matches!(base_ty, Type::Reference(_)) {
                return Err(syn::Error::new_spanned(
                    ty,
                    "#[state] requires an owned value such as Arc<T>",
                ));
            }
            if is_tool_context_type(base_ty) {
                return Err(syn::Error::new_spanned(
                    attr,
                    "omit #[state] from ToolContext parameters injected by the runtime",
                ));
            }
            let state = if ident.unraw() == fn_ident.unraw() {
                Ident::new("__siumai_state", Span::mixed_site())
            } else {
                ident.clone()
            };
            state_params.push(quote!(#state: #ty));
            state_clones.push(quote!(let #state = ::core::clone::Clone::clone(&#state);));
            call_args.push(quote!(#state));
            pat_type.attrs.retain(|attr| !attr.path().is_ident("state"));
        } else if is_tool_context_type(base_ty) {
            if has_context {
                return Err(syn::Error::new_spanned(
                    pat_type,
                    "#[tool] accepts at most one ToolContext parameter",
                ));
            }
            has_context = true;
            call_args.push(quote!(#context));
        } else {
            let doc_attrs: Vec<&Attribute> = pat_type
                .attrs
                .iter()
                .filter(|attr| attr.path().is_ident("doc"))
                .collect();
            let field_type = if is_generic {
                let param =
                    format_ident!("Arg{}", arg_field_params.len(), span = Span::mixed_site());
                arg_field_params.push(param.clone());
                arg_field_types.push(ty);
                quote!(#param)
            } else {
                quote!(#ty)
            };
            arg_fields.push(quote! {
                #(#doc_attrs)*
                #ident: #field_type
            });
            call_args.push(quote!(#decoded_args.#ident));
        }
    }

    let args_struct_ident = Ident::new("__SiumaiToolArgs", Span::mixed_site());
    let args_params = (!arg_field_params.is_empty()).then(|| quote!(<#(#arg_field_params),*>));
    let args_types = (!arg_field_types.is_empty()).then(|| quote!(<#(#arg_field_types),*>));
    let cfg_attrs: Vec<&Attribute> = func
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"))
        .collect();
    let factory_doc = format!("Create a tool binding for `{fn_ident}`.");
    let (factory_generics, _, factory_bounds) = func.sig.generics.split_for_impl();
    let generic_arguments = func
        .sig
        .generics
        .params
        .iter()
        .filter_map(|param| match param {
            GenericParam::Type(param) => {
                let ident = &param.ident;
                Some(quote!(#ident))
            }
            GenericParam::Const(param) => {
                let ident = &param.ident;
                Some(quote!(#ident))
            }
            GenericParam::Lifetime(_) => None,
        })
        .collect::<Vec<_>>();
    let turbofish = (!generic_arguments.is_empty()).then(|| quote!(::<#(#generic_arguments),*>));

    let await_result = func.sig.asyncness.map(|_| quote!(.await));

    let invoke_expr = quote! {
        use #rt_path::__private::IntoToolResult as _;

        let __tool_return = #fn_ident #turbofish(#(#call_args),*)#await_result;
        (&#rt_path::__private::ToolReturn::of(&__tool_return)).into_tool_result(__tool_return)
    };

    let mut modifiers = TokenStream2::new();
    if args.read_only {
        modifiers.extend(quote! { .read_only() });
    }
    if args.parallel_safe {
        modifiers.extend(quote! { .parallel_safe() });
    }
    match args.approval {
        Some(ToolApproval::Required) => modifiers.extend(quote! { .needs_approval() }),
        Some(ToolApproval::Predicate(predicate)) => {
            modifiers.extend(quote! { .with_approval_predicate(#predicate) });
        }
        None => {}
    }
    if let Some(mapper) = args.to_model_output {
        modifiers.extend(quote! { .with_to_model_output(#mapper) });
    }
    if args.strict {
        modifiers.extend(quote! { .with_strict(true) });
    }
    if let Some(examples) = args.input_examples {
        modifiers.extend(quote! { .with_input_examples(#examples) });
    }
    if !args.allowed_callers.is_empty() {
        let callers = args.allowed_callers;
        modifiers.extend(quote! { .with_allowed_callers([#(#callers),*]) });
    }
    if let Some(revision) = args.revision {
        modifiers.extend(quote! { .with_revision(#revision) });
    }

    let (constructor, context_param, invoke_expr) = if args.blocking {
        (
            quote!(typed_with_execution_context),
            quote!(, #context: #rt_path::ToolContext),
            quote!(#rt_path::Tool::run_blocking_tool(#context.clone(), move || { #invoke_expr }).await),
        )
    } else if has_context {
        (
            quote!(typed_with_context),
            quote!(, #context: #rt_path::ToolContext),
            invoke_expr,
        )
    } else {
        (quote!(typed), TokenStream2::new(), invoke_expr)
    };

    Ok(quote! {
        #func

        #(#cfg_attrs)*
        #[doc = #factory_doc]
        #vis fn #factory_ident #factory_generics(#(#state_params),*) -> #rt_path::Tool #factory_bounds {
            #[derive(
                #rt_path::__private::serde::Deserialize,
                #rt_path::__private::schemars::JsonSchema,
            )]
            #[serde(crate = #serde_crate_str)]
            #[schemars(crate = #schemars_crate_str)]
            struct #args_struct_ident #args_params {
                #(#arg_fields,)*
            }

            #rt_path::Tool::#constructor(
                #tool_name,
                #description,
                move |#decoded_args: #args_struct_ident #args_types #context_param| {
                    #(#state_clones)*
                    async move { #invoke_expr }
                },
            )
            #modifiers
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::{Item, Stmt, parse_quote};

    #[test]
    fn parses_blocking_and_revision_and_rejects_async_blocking_tools() {
        let args: ToolAttrArgs = parse_quote!(blocking, revision = "v2", read_only);
        assert!(args.blocking && args.read_only);
        assert_eq!(args.revision.as_deref(), Some("v2"));
        let error = expand_tool(
            args,
            parse_quote!(
                async fn example() {}
            ),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "#[tool(blocking)] requires a synchronous function"
        );
    }

    #[test]
    fn rejects_unsupported_tool_signatures() {
        for (function, diagnostic) in [
            (
                quote!(
                    async unsafe fn bad() {}
                ),
                "#[tool] does not support unsafe functions",
            ),
            (
                quote!(
                    unsafe fn bad() {}
                ),
                "#[tool] does not support unsafe functions",
            ),
            (
                quote!(
                    fn bad(#[state] value: (&'static str)) {}
                ),
                "#[state] requires an owned value such as Arc<T>",
            ),
            (
                quote!(
                    fn bad(#[state(future)] data: String) {}
                ),
                "use a single #[state] attribute without arguments",
            ),
            (
                quote!(
                    fn bad(
                        #[state]
                        #[state]
                        data: String,
                    ) {
                    }
                ),
                "use a single #[state] attribute without arguments",
            ),
            (
                quote!(
                    fn bad(#[state] context: ToolContext) {}
                ),
                "omit #[state] from ToolContext parameters injected by the runtime",
            ),
            (
                quote!(
                    fn bad(first: ToolContext, second: siumai_runtime::ToolContext) {}
                ),
                "#[tool] accepts at most one ToolContext parameter",
            ),
            (
                quote!(
                    fn bad(#[state] value: impl Clone) {}
                ),
                "#[tool] requires a concrete type for each parameter",
            ),
            (
                quote!(
                    fn bad(&self) {}
                ),
                "#[tool] cannot be used on methods with `self`; wrap state in Arc with Tool::typed",
            ),
            (
                quote!(
                    fn bad((a, b): (u32, u32)) {}
                ),
                "#[tool] parameters must be simple identifiers",
            ),
            (
                quote!(
                    fn bad(#[state] whole @ _: u32) {}
                ),
                "#[tool] parameters must be simple identifiers",
            ),
        ] {
            let error = expand_tool(
                ToolAttrArgs::default(),
                syn::parse2(function.clone()).unwrap(),
            )
            .expect_err("unsupported tool signature");
            assert_eq!(error.to_string(), diagnostic, "{function}");
        }
    }

    #[test]
    fn recognizes_only_supported_tool_context_paths() {
        for ty in [
            parse_quote!(ToolContext),
            parse_quote!(siumai::runtime::ToolContext),
            parse_quote!(siumai_runtime::ToolContext),
            parse_quote!(::siumai_runtime::tool::ToolContext),
        ] {
            assert!(is_tool_context_type(&ty), "{ty:?}");
        }
        for ty in [
            parse_quote!(::ToolContext),
            parse_quote!(domain::ToolContext),
            parse_quote!(domain::siumai_runtime::ToolContext),
            parse_quote!(<Domain as Trait>::ToolContext),
            parse_quote!(ToolContext<Domain>),
        ] {
            assert!(!is_tool_context_type(&ty), "{ty:?}");
        }
    }

    #[test]
    fn expansion_keeps_state_in_the_constructor_and_out_of_the_schema() {
        let function: ItemFn = parse_quote! {
            pub async fn example(#[state] db: Arc<Db>, id: u64, ctx: ToolContext, #[state] tenant: String) {}
        };
        let args = ToolAttrArgs {
            runtime_crate: Some(parse_quote!(runtime)),
            ..ToolAttrArgs::default()
        };
        let expanded: syn::File =
            syn::parse2(expand_tool(args, function.clone()).unwrap()).unwrap();
        let [Item::Fn(original), Item::Fn(factory)] = expanded.items.as_slice() else {
            panic!("expected the original function and its tool factory");
        };
        let expected_original: ItemFn = parse_quote! {
            pub async fn example(db: Arc<Db>, id: u64, ctx: ToolContext, tenant: String) {}
        };
        assert_eq!(original.vis, expected_original.vis);
        assert_eq!(original.sig, expected_original.sig);
        assert_eq!(original.block, function.block);
        let expected: ItemFn = parse_quote! {
            pub fn example_tool(db: Arc<Db>, tenant: String) -> runtime::Tool {}
        };
        assert_eq!(factory.vis, expected.vis);
        assert_eq!(factory.sig, expected.sig);
        let [Stmt::Item(Item::Struct(schema_args)), ..] = factory.block.stmts.as_slice() else {
            panic!("expected an argument struct in the factory");
        };
        assert_eq!(schema_args.fields.len(), 1);
        assert_eq!(
            schema_args
                .fields
                .iter()
                .next()
                .unwrap()
                .ident
                .as_ref()
                .unwrap(),
            "id"
        );
    }
}
