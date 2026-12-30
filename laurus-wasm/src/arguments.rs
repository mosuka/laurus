//! Optional arguments of a class of this package that stay usable in
//! JavaScript (Issue #2115).
//!
//! wasm-bindgen hands an `Option<T>` of an exported class over to Rust. What
//! is left in JavaScript is empty, and in a release build it reads as
//! `undefined` when it is passed again, so that the argument counts as
//! omitted, without an error. A `&T` stays with JavaScript, but wasm-bindgen
//! has no `Option<&T>` for an exported function. So such an argument is taken
//! as the JavaScript object that it is, and copied.

use wasm_bindgen::convert::TryFromJsValue;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    /// A [`crate::schema::WasmSchema`] of the caller.
    #[wasm_bindgen(typescript_type = "Schema")]
    pub type SchemaArgument;

    /// A [`crate::wal::WasmWalSyncPolicy`] of the caller.
    #[wasm_bindgen(typescript_type = "WalSyncPolicy")]
    pub type WalSyncPolicyArgument;

    /// A [`crate::commit::WasmCommitPolicy`] of the caller.
    #[wasm_bindgen(typescript_type = "CommitPolicy")]
    pub type CommitPolicyArgument;

    /// A [`crate::cache_limits::WasmQueryCacheLimits`] of the caller.
    #[wasm_bindgen(typescript_type = "QueryCacheLimits")]
    pub type QueryCacheLimitsArgument;

    /// Any of the above.
    type Argument;

    /// The copy that each of these classes makes of itself. Fails for an
    /// object that was freed, and for a value of no such class.
    #[wasm_bindgen(method, catch, js_name = "__copy")]
    fn copy(this: &Argument) -> Result<JsValue, JsValue>;
}

/// Copy an optional argument, and leave the caller's object as it is.
///
/// Call this before the function returns its promise: the caller may change
/// or free the object right after the call.
///
/// # Arguments
///
/// * `context` - The method, such as `Index.create`, which starts the error
///   message.
/// * `name` - The parameter's name, such as `walSyncPolicy`.
/// * `class` - The JavaScript name of the class `T`.
/// * `value` - The argument, `None` when it is omitted, `undefined` or `null`.
///
/// # Errors
///
/// Returns an error string such as
/// `Index.create: schema must be a Schema that has not been freed` for any
/// other value.
pub fn copy_argument<T: TryFromJsValue>(
    context: &str,
    name: &str,
    class: &str,
    value: Option<impl AsRef<JsValue>>,
) -> Result<Option<T>, JsValue> {
    let Some(value) = value else {
        return Ok(None);
    };
    let argument: &Argument = value.as_ref().unchecked_ref();
    argument
        .copy()
        .ok()
        .and_then(|copy| T::try_from_js_value(copy).ok())
        .map(Some)
        .ok_or_else(|| {
            JsValue::from_str(&format!(
                "{context}: {name} must be a {class} that has not been freed"
            ))
        })
}

#[cfg(test)]
mod tests {
    use js_sys::{Array, Function, Promise, Reflect};
    use wasm_bindgen::convert::TryFromJsValue;
    use wasm_bindgen::{JsCast, JsValue};
    use wasm_bindgen_futures::JsFuture;
    use wasm_bindgen_test::wasm_bindgen_test;

    use crate::cache_limits::WasmQueryCacheLimits;
    use crate::commit::WasmCommitPolicy;
    use crate::index::WasmIndex;
    use crate::schema::WasmSchema;
    use crate::wal::WasmWalSyncPolicy;

    const NONE: JsValue = JsValue::UNDEFINED;

    /// The `Index` class, as JavaScript sees it: the arguments go through the
    /// code that wasm-bindgen generates, which the Rust functions skip.
    async fn index_class() -> JsValue {
        let index = WasmIndex::create(None, None, None, None).await.unwrap();
        Reflect::get(&index.into(), &"constructor".into()).unwrap()
    }

    /// Call `Index.<method>`, without waiting for the index.
    fn start(class: &JsValue, method: &str, arguments: &[&JsValue]) -> Result<Promise, JsValue> {
        let function: Function = Reflect::get(class, &method.into())?.unchecked_into();
        let list = Array::new();
        for argument in arguments {
            list.push(argument);
        }
        Ok(function.apply(class, &list)?.unchecked_into())
    }

    /// Call `Index.create`.
    async fn create(class: &JsValue, arguments: &[&JsValue]) -> Result<WasmIndex, JsValue> {
        finish(start(class, "create", arguments)?).await
    }

    async fn finish(creating: Promise) -> Result<WasmIndex, JsValue> {
        WasmIndex::try_from_js_value(JsFuture::from(creating).await?)
    }

    /// Call the method `name` of a JavaScript object, without arguments.
    fn call(object: &JsValue, name: &str) -> Result<JsValue, JsValue> {
        let method: Function = Reflect::get(object, &name.into())?.unchecked_into();
        method.call0(object)
    }

    fn document(json: &str) -> JsValue {
        js_sys::JSON::parse(json).unwrap()
    }

    /// A schema with `n`, neither stored nor indexed. An index without it adds
    /// `n` as a dynamic field, which is both.
    fn schema() -> JsValue {
        let mut schema = WasmSchema::new();
        schema
            .add_integer_field("n".into(), Some(false), Some(false), None, None)
            .unwrap();
        schema.into()
    }

    /// Whether `index` stores the field `n` of a document.
    async fn stores_n(index: &WasmIndex) -> bool {
        let put = index.put_document("a".into(), document(r#"{"n": 5}"#));
        put.await.unwrap();
        let documents = index.get_documents("a".into()).await.unwrap();
        let json = String::from(js_sys::JSON::stringify(&documents).unwrap());
        json.contains(r#""n":5"#)
    }

    /// Whether `index` commits after two documents by itself.
    async fn commits_two(index: &WasmIndex) -> bool {
        for id in ["a", "b"] {
            let put = index.put_document(id.into(), document(r#"{"t": "x"}"#));
            put.await.unwrap();
        }
        // A search sees only what is committed.
        let found = index.search_term("t".into(), "x".into(), None, None, None);
        let results = Reflect::get(&found.await.unwrap(), &"results".into()).unwrap();
        Array::from(&results).length() == 2
    }

    /// Issue #2115: the second call follows the same objects as the first.
    #[wasm_bindgen_test]
    async fn the_same_objects_can_be_passed_again() {
        let class = index_class().await;
        let schema = schema();
        let wal = JsValue::from(WasmWalSyncPolicy::per_record());
        let commit = JsValue::from(WasmCommitPolicy::every_docs(2.0).unwrap());
        let limits = JsValue::from(WasmQueryCacheLimits::new(Some(1024.0), Some(2048.0)).unwrap());
        for time in 1..=3 {
            let arguments = [&schema, &wal, &commit, &limits];
            let index = create(&class, &arguments).await.unwrap();
            assert!(!stores_n(&index).await, "the schema, time {time}");
            let index = create(&class, &[&NONE, &wal, &commit, &limits]).await;
            assert!(
                commits_two(&index.unwrap()).await,
                "the policy, time {time}"
            );
        }
        let limit = Reflect::get(&limits, &"maxCacheMemory".into()).unwrap();
        assert_eq!(limit.as_f64(), Some(1024.0));
    }

    /// A call that fails leaves the objects as they are too.
    #[wasm_bindgen_test]
    async fn the_objects_of_a_failed_call_can_be_passed_again() {
        let class = index_class().await;
        let schema = schema();
        let commit = JsValue::from(WasmCommitPolicy::every_docs(2.0).unwrap());
        // The last argument is wrong, after the others have been read.
        let failed = create(&class, &[&schema, &NONE, &commit, &schema]).await;
        assert!(failed.is_err());
        let index = create(&class, &[&schema]).await.unwrap();
        assert!(!stores_n(&index).await);
        let index = create(&class, &[&NONE, &NONE, &commit]).await.unwrap();
        assert!(commits_two(&index).await);
    }

    /// The function runs only after the caller has got its promise. By then,
    /// the caller may have changed the object or freed it.
    #[wasm_bindgen_test]
    async fn the_objects_are_copied_when_the_function_is_called() {
        let class = index_class().await;
        let other = JsValue::from(WasmSchema::new());
        let creating = start(&class, "create", &[&other]).unwrap();
        let add: Function = Reflect::get(&other, &"addIntegerField".into())
            .unwrap()
            .unchecked_into();
        let no = JsValue::FALSE;
        add.call3(&other, &"n".into(), &no, &no).unwrap();
        assert!(stores_n(&finish(creating).await.unwrap()).await);
        assert!(!stores_n(&create(&class, &[&other]).await.unwrap()).await);

        let schema = schema();
        let creating = start(&class, "create", &[&schema]).unwrap();
        call(&schema, "free").unwrap();
        assert!(!stores_n(&finish(creating).await.unwrap()).await);
    }

    #[wasm_bindgen_test]
    async fn undefined_and_null_count_as_omitted() {
        let class = index_class().await;
        for nothing in [JsValue::UNDEFINED, JsValue::NULL] {
            let index = create(&class, &[&nothing; 4]).await.unwrap();
            assert!(stores_n(&index).await);
            let index = create(&class, &[&nothing; 4]).await.unwrap();
            assert!(!commits_two(&index).await);
        }
    }

    /// Every other value is refused, with the name of the parameter: one of
    /// another class, one that is no object, and one that was freed.
    #[wasm_bindgen_test]
    async fn other_values_are_refused() {
        let class = index_class().await;
        let omitted = JsValue::UNDEFINED;
        let limits = || JsValue::from(WasmQueryCacheLimits::new(None, None).unwrap());
        let parameters = [
            ("schema", "Schema", schema()),
            (
                "walSyncPolicy",
                "WalSyncPolicy",
                WasmWalSyncPolicy::per_record().into(),
            ),
            (
                "commitPolicy",
                "CommitPolicy",
                WasmCommitPolicy::manual().into(),
            ),
            ("queryCacheLimits", "QueryCacheLimits", limits()),
        ];
        for (position, (name, expected, freed)) in parameters.iter().enumerate() {
            call(freed, "free").unwrap();
            let another = if position == 3 { schema() } else { limits() };
            let others = [another, document("{}"), 5.into(), "x".into()];
            for value in others.iter().chain([freed]) {
                for (method, before) in [("create", 0), ("open", 1)] {
                    let mut arguments = [&omitted; 5];
                    let index_name = JsValue::from("refused");
                    if before == 1 {
                        arguments[0] = &index_name;
                    }
                    arguments[before + position] = value;
                    let calling = start(&class, method, &arguments).unwrap();
                    let error = JsFuture::from(calling).await.unwrap_err();
                    assert_eq!(
                        error.as_string().unwrap(),
                        format!(
                            "Index.{method}: {name} must be a {expected} \
                             that has not been freed"
                        )
                    );
                }
            }
        }
    }
}
