//! Procedural macros for defining typed Siumai tools.
//!
//! `#[tool]` is a thin syntax layer that desugars an `async fn` into a zero-argument
//! constructor returning `siumai_runtime::Tool` backed by `Tool::typed` /
//! `Tool::typed_with_context` and `schemars::JsonSchema`.

#![deny(unsafe_code)]

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Expr, ExprLit, FnArg, Ident, ItemFn, Lit, Meta, Pat, Path, ReturnType, Token, Type,
    parse_macro_input,
};

#[derive(Default)]
struct ToolAttrArgs {
    name: Option<String>,
    description: Option<String>,
    read_only: bool,
    parallel_safe: bool,
    needs_approval: bool,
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
                    } else {
                        return Err(syn::Error::new_spanned(
                            path,
                            "unsupported #[tool] flag; expected `read_only`, `parallel_safe`, or `needs_approval`",
                        ));
                    }
                }
                Meta::NameValue(nv) => {
                    if nv.path.is_ident("name") {
                        args.name = Some(expect_string_lit(&nv.value)?);
                    } else if nv.path.is_ident("description") {
                        args.description = Some(expect_string_lit(&nv.value)?);
                    } else if nv.path.is_ident("crate") {
                        let raw = expect_string_lit(&nv.value)?;
                        args.runtime_crate = Some(syn::parse_str::<Path>(&raw)?);
                    } else {
                        return Err(syn::Error::new_spanned(
                            nv.path,
                            "unsupported #[tool] argument; expected `name`, `description`, or `crate`",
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
            FoundCrate::Itself => {
                let is_lib_itself = std::env::var("CARGO_CRATE_NAME").as_deref() == Ok("siumai")
                    && std::env::var_os("CARGO_BIN_NAME").is_none();
                if is_lib_itself {
                    (
                        quote!(crate::__private::siumai_runtime),
                        "crate::__private::siumai_runtime".to_string(),
                    )
                } else {
                    (
                        quote!(::siumai::__private::siumai_runtime),
                        "::siumai::__private::siumai_runtime".to_string(),
                    )
                }
            }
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
                    && std::env::var_os("CARGO_BIN_NAME").is_none();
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

/// Transform an `async fn` into a zero-argument constructor returning a typed Siumai `Tool`.
///
/// The generated function preserves visibility and name, so callers can register it with
/// either `.tool(get_weather)` or `.tool(get_weather())`.
///
/// # Attributes
/// - `description = "..."` — tool description (defaults to the function's `///` doc comments)
/// - `name = "..."` — wire tool name (defaults to the Rust function name)
/// - `read_only` — marks the tool as read-only and parallel-safe
/// - `parallel_safe` — allows concurrent execution across tool calls
/// - `needs_approval` — requires explicit host approval before execution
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

fn expand_tool(args: ToolAttrArgs, func: ItemFn) -> syn::Result<TokenStream2> {
    if func.sig.asyncness.is_none() {
        return Err(syn::Error::new_spanned(
            func.sig.fn_token,
            "#[tool] functions must be `async fn`",
        ));
    }
    if !func.sig.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &func.sig.generics,
            "#[tool] does not support generic parameters; use Tool::typed directly",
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
    let mut arg_idents = Vec::new();
    let mut ctx_param: Option<(Ident, Type)> = None;

    for input in &func.sig.inputs {
        let FnArg::Typed(pat_type) = input else {
            return Err(syn::Error::new_spanned(
                input,
                "#[tool] cannot be used on methods with `self`; wrap state in Arc with Tool::typed",
            ));
        };
        let Pat::Ident(pat_ident) = pat_type.pat.as_ref() else {
            return Err(syn::Error::new_spanned(
                &pat_type.pat,
                "#[tool] parameters must be simple identifiers",
            ));
        };
        let ident = pat_ident.ident.clone();
        let ty = (*pat_type.ty).clone();

        if is_tool_context_type(&ty) {
            if ctx_param.is_some() {
                return Err(syn::Error::new_spanned(
                    pat_type,
                    "#[tool] accepts at most one ToolContext parameter",
                ));
            }
            ctx_param = Some((ident, ty));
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
            arg_idents.push(ident);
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

    let inner_params: Vec<TokenStream2> = func.sig.inputs.iter().map(|arg| quote!(#arg)).collect();

    let call_args: Vec<TokenStream2> = func
        .sig
        .inputs
        .iter()
        .map(|input| {
            let FnArg::Typed(pat_type) = input else {
                unreachable!();
            };
            let Pat::Ident(pat_ident) = pat_type.pat.as_ref() else {
                unreachable!();
            };
            let ident = &pat_ident.ident;
            if is_tool_context_type(&pat_type.ty) {
                quote!(__ctx)
            } else {
                quote!(__args.#ident)
            }
        })
        .collect();

    let is_result_return = matches!(
        return_type,
        ReturnType::Type(_, ty) if matches_result_type(ty)
    );

    let invoke_expr = if is_result_return {
        quote! { #inner_fn_ident(#(#call_args),*).await }
    } else {
        quote! { ::std::result::Result::<_, ::std::convert::Infallible>::Ok(#inner_fn_ident(#(#call_args),*).await) }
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

    let constructor_expr = if ctx_param.is_some() {
        quote! {
            #rt_path::Tool::typed_with_context(
                #tool_name,
                #description,
                |__args: #args_struct_ident, __ctx: #rt_path::ToolContext| async move {
                    #invoke_expr
                },
            )
            #modifiers
        }
    } else {
        quote! {
            #rt_path::Tool::typed(
                #tool_name,
                #description,
                |__args: #args_struct_ident| async move {
                    #invoke_expr
                },
            )
            #modifiers
        }
    };

    // Suppress unused struct warning when there are zero parameters.
    let _ = &arg_idents;

    Ok(quote! {
        #(#doc_attrs)*
        #[allow(non_snake_case)]
        #vis fn #fn_ident() -> #rt_path::Tool {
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

            async fn #inner_fn_ident(#(#inner_params),*) #return_type #block

            #constructor_expr
        }
    })
}

fn matches_result_type(ty: &Type) -> bool {
    if let Type::Path(tp) = ty
        && let Some(last) = tp.path.segments.last()
    {
        return last.ident == "Result";
    }
    false
}
