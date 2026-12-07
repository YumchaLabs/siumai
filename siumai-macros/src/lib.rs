//! Procedural macros for defining typed Siumai tools.
//!
//! `#[tool]` wraps a function in a constructor returning `siumai_runtime::Tool`.
//! The constructor accepts the function's `#[state]` parameters. The generated tool
//! derives its input schema from the parameters supplied by the model.

#![deny(unsafe_code)]

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Expr, ExprLit, FnArg, Ident, ItemFn, Lit, Meta, Pat, Path, Token, Type,
    parse_macro_input,
};

#[derive(Default)]
struct ToolAttrArgs {
    name: Option<String>,
    description: Option<String>,
    revision: Option<String>,
    read_only: bool,
    parallel_safe: bool,
    needs_approval: bool,
    blocking: bool,
    runtime_crate: Option<Path>,
}

impl Parse for ToolAttrArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut args = Self::default();
        if input.is_empty() {
            return Ok(args);
        }

        let metas = Punctuated::<Meta, Token![,]>::parse_terminated(input)?;
        for meta in metas {
            match meta {
                Meta::Path(path) => {
                    if path.is_ident("read_only") {
                        args.read_only = true;
                    } else if path.is_ident("parallel_safe") {
                        args.parallel_safe = true;
                    } else if path.is_ident("needs_approval") {
                        args.needs_approval = true;
                    } else if path.is_ident("blocking") {
                        args.blocking = true;
                    } else {
                        return Err(syn::Error::new_spanned(
                            path,
                            "unsupported #[tool] flag; expected `read_only`, `parallel_safe`, `needs_approval`, or `blocking`",
                        ));
                    }
                }
                Meta::NameValue(nv) => {
                    if nv.path.is_ident("name") {
                        args.name = Some(expect_string_lit(&nv.value)?);
                    } else if nv.path.is_ident("description") {
                        args.description = Some(expect_string_lit(&nv.value)?);
                    } else if nv.path.is_ident("revision") {
                        args.revision = Some(expect_string_lit(&nv.value)?);
                    } else if nv.path.is_ident("crate") {
                        let raw = expect_string_lit(&nv.value)?;
                        args.runtime_crate = Some(syn::parse_str::<Path>(&raw)?);
                    } else {
                        return Err(syn::Error::new_spanned(
                            nv.path,
                            "unsupported #[tool] argument; expected `name`, `description`, `revision`, or `crate`",
                        ));
                    }
                }
                Meta::List(list) => {
                    return Err(syn::Error::new_spanned(
                        list,
                        "unsupported #[tool(...)] list attribute",
                    ));
                }
            }
        }
        Ok(args)
    }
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
    if let Type::Path(tp) = ty
        && let Some(last) = tp.path.segments.last()
    {
        return last.ident == "ToolContext";
    }
    false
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

/// Transform a safe `fn` or `async fn` into a constructor returning a typed Siumai `Tool`.
///
/// The generated function preserves visibility and name. A tool without state has a
/// zero-argument constructor, so callers can register it with `.tool(get_weather)` or
/// `.tool(get_weather())`. An optional `ToolContext` parameter receives runtime metadata.
///
/// Parameters marked `#[state]` become constructor arguments in declaration order. Each
/// value must be owned and implement `Clone + Send + Sync + 'static`. The tool clones these
/// values per invocation and excludes them from the model-visible schema.
///
/// The implementation may return a serializable value, `ToolOutput`, or `Result` with either
/// success type. Use `#[tool(blocking)]` for synchronous blocking I/O or heavy CPU work. The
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
/// let greeting = greet(Arc::from("Hello"));
/// assert_eq!(greeting.as_binding().unwrap().name(), "greet");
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
/// - `read_only` — marks the tool as read-only and parallel-safe
/// - `parallel_safe` — allows concurrent execution across tool calls
/// - `needs_approval` — requires explicit host approval before execution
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
    if !func.sig.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &func.sig.generics,
            "#[tool] does not support generic parameters; use Tool::typed directly",
        ));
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
    let tool_name = args.name.unwrap_or_else(|| fn_ident.to_string());
    let description = args
        .description
        .unwrap_or_else(|| extract_doc_comment(&func.attrs));
    let (rt_path, rt_path_str) = resolve_runtime_path(args.runtime_crate);
    let serde_crate_str = format!("{rt_path_str}::__private::serde");
    let schemars_crate_str = format!("{rt_path_str}::__private::schemars");

    let mut arg_fields = Vec::new();
    let mut call_args = Vec::new();
    let mut state_params = Vec::new();
    let mut state_clones = Vec::new();
    let mut has_context = false;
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
            state_params.push(quote!(#ident: #ty));
            state_clones.push(quote!(let #ident = ::core::clone::Clone::clone(&#ident);));
            call_args.push(quote!(#ident));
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
            arg_fields.push(quote! {
                #(#doc_attrs)*
                #ident: #ty
            });
            call_args.push(quote!(#decoded_args.#ident));
        }
    }

    let args_struct_ident = format_ident!("__SiumaiToolArgs");
    let inner_fn_ident = format_ident!("__siumai_tool_impl_{}", fn_ident);
    let block = &func.block;
    let return_type = &func.sig.output;
    let doc_attrs: Vec<&Attribute> = func
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .collect();

    let inner_params = &func.sig.inputs;
    let asyncness = func.sig.asyncness;
    let await_result = asyncness.map(|_| quote!(.await));

    let invoke_expr = quote! {
        use #rt_path::__private::IntoToolResult as _;

        let __tool_return = #inner_fn_ident(#(#call_args),*)#await_result;
        (&#rt_path::__private::ToolReturn::of(&__tool_return)).into_tool_result(__tool_return)
    };

    let mut modifiers = TokenStream2::new();
    if args.read_only {
        modifiers.extend(quote! { .read_only() });
    }
    if args.parallel_safe {
        modifiers.extend(quote! { .parallel_safe() });
    }
    if args.needs_approval {
        modifiers.extend(quote! { .needs_approval() });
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
        #(#doc_attrs)*
        #[allow(non_snake_case)]
        #vis fn #fn_ident(#(#state_params),*) -> #rt_path::Tool {
            #[allow(dead_code)]
            #[derive(
                #rt_path::__private::serde::Deserialize,
                #rt_path::__private::schemars::JsonSchema,
            )]
            #[serde(crate = #serde_crate_str)]
            #[schemars(crate = #schemars_crate_str)]
            struct #args_struct_ident {
                #(#arg_fields,)*
            }

            #asyncness fn #inner_fn_ident(#inner_params) #return_type #block

            #rt_path::Tool::#constructor(
                #tool_name,
                #description,
                move |#decoded_args: #args_struct_ident #context_param| {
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
                    fn bad(first: ToolContext, second: runtime::ToolContext) {}
                ),
                "#[tool] accepts at most one ToolContext parameter",
            ),
            (
                quote!(
                    fn bad<T>(value: T) {}
                ),
                "#[tool] does not support generic parameters; use Tool::typed directly",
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
    fn expansion_keeps_state_in_the_constructor_and_out_of_the_schema() {
        let function: ItemFn = parse_quote! {
            pub async fn example(#[state] db: Arc<Db>, id: u64, ctx: ToolContext, #[state] tenant: String) {}
        };
        let args = ToolAttrArgs {
            runtime_crate: Some(parse_quote!(runtime)),
            ..ToolAttrArgs::default()
        };
        let expanded: ItemFn = syn::parse2(expand_tool(args, function.clone()).unwrap()).unwrap();
        let expected: ItemFn = parse_quote! {
            pub fn example(db: Arc<Db>, tenant: String) -> runtime::Tool {}
        };
        assert_eq!(expanded.vis, expected.vis);
        assert_eq!(expanded.sig, expected.sig);
        let [
            Stmt::Item(Item::Struct(schema_args)),
            Stmt::Item(Item::Fn(inner)),
            ..,
        ] = expanded.block.stmts.as_slice()
        else {
            panic!("expected an argument struct and an implementation function");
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
        assert_eq!(inner.sig.asyncness, function.sig.asyncness);
        assert_eq!(inner.sig.inputs.len(), function.sig.inputs.len());
        for input in &inner.sig.inputs {
            let FnArg::Typed(input) = input else {
                panic!("expected a typed parameter");
            };
            assert!(input.attrs.is_empty());
        }
    }
}
