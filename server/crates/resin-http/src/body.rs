//! A request's JSON body for both protocols: a field sent as null counts as left out, and what cannot be read is a 400
//! that says why in the protocol's own error form.

use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::RequestResult;
use crate::openai::invalid_request;

pub(crate) fn read<T: DeserializeOwned>(bytes: &[u8]) -> RequestResult<T> {
    let why = match serde_json::from_slice(bytes) {
        Ok(body) => return Ok(body),
        Err(why) => why,
    };
    let Ok(Value::Object(mut fields)) = serde_json::from_slice::<Value>(bytes) else {
        return Err(invalid_request(format!("the request body is not a JSON object: {why}")));
    };
    fields.retain(|_, value| !value.is_null());
    // axum's reader names the field that is wrong.
    let read = axum::Json::from_bytes(Value::Object(fields).to_string().as_bytes());
    read.map(|axum::Json(body)| body).map_err(|why| invalid_request(why.body_text()))
}

/// The fields no type names, without those sent as null.
pub(crate) fn drop_nulls(extra: &mut BTreeMap<String, Value>) {
    extra.retain(|_, value| !value.is_null());
}
