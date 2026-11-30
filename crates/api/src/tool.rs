//! Tools a request offers the model, and the calls of earlier turns.

use serde::{Deserialize, Serialize};

use crate::Json;

/// A tool a request offers the model. The chat template shows it as the
/// OpenAI API writes one (`{"type": "function", "function": {"name",
/// "description", "parameters"}}`), which is what llama.cpp gives templates:
/// these three members are all a template sees of a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    /// The name the model calls it by; not empty.
    pub name: String,
    /// What it does, for the model; empty when the request says nothing.
    #[serde(default)]
    pub description: String,
    /// The JSON schema of its arguments: an object, `{}` for a tool whose
    /// request gives none.
    pub parameters: Json,
}

impl Tool {
    /// A tool with a name, no description and no schema.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), description: String::new(), parameters: Json::Object(Vec::new()) }
    }
}

/// A call of a tool that the assistant made in an earlier turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// The id the result of the call refers back to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The name of the tool.
    pub name: String,
    /// The arguments: a JSON object. The OpenAI API sends them as JSON text,
    /// which the front end reads before they get here.
    pub arguments: Json,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_survives_serialization() {
        let text = r#"{"id":"call_1","name":"f","arguments":{"z":1,"a":[18446744073709551615]}}"#;
        let call: ToolCall = serde_json::from_str(text).unwrap();
        assert_eq!(call.arguments.get("a"), Some(&Json::Array(vec![Json::Uint(u64::MAX)])));
        assert_eq!(serde_json::to_string(&call).unwrap(), text);
        let bare: ToolCall = serde_json::from_str(r#"{"name":"g","arguments":{}}"#).unwrap();
        assert_eq!(bare.id, None);
    }

    #[test]
    fn a_tool_without_a_description_or_schema_has_empty_ones() {
        let tool: Tool = serde_json::from_str(r#"{"name":"f","parameters":{}}"#).unwrap();
        assert_eq!(tool, Tool::new("f"));
    }
}
