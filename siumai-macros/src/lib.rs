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
    Attribute, Expr, ExprLit, FnArg, Ident, ItemFn, Lit, Meta, Pat, Path, Token, Type,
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

/// Transform a safe `async fn` into a zero-argument constructor returning a typed Siumai `Tool`.
///
/// The generated function preserves visibility and name, so callers can register it with
/// either `.tool(get_weather)` or `.tool(get_weather())`.
/// The function may return a serializable value, `ToolOutput`, or `Result` with either
/// success type. Return type aliases are resolved by the compiler.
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
    if let Some(unsafety) = func.sig.unsafety {
        return Err(syn::Error::new_spanned(
            unsafety,
            "#[tool] does not support unsafe functions",
        ));
    }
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
    let mut call_args = Vec::new();
    let mut has_context = false;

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
        let ident = &pat_ident.ident;
        let ty = &pat_type.ty;

        if is_tool_context_type(ty) {
            if has_context {
                return Err(syn::Error::new_spanned(
                    pat_type,
                    "#[tool] accepts at most one ToolContext parameter",
                ));
            }
            has_context = true;
            call_args.push(quote!(__ctx));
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
            call_args.push(quote!(__args.#ident));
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

    let invoke_expr = quote! {
        use #rt_path::__private::IntoToolResult as _;

        let __tool_return = #inner_fn_ident(#(#call_args),*).await;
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

    let constructor_expr = if has_context {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsafe_async_functions() {
        let function = syn::parse_quote! {
            async unsafe fn unsafe_tool() {}
        };
        let error = expand_tool(ToolAttrArgs::default(), function)
            .expect_err("unsafe tools must be rejected");

        assert_eq!(
            error.to_string(),
            "#[tool] does not support unsafe functions"
        );
    }
}
