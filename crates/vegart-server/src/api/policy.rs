//! Shared chat policy. No prompt-based inference of task or reasoning mode.
use std::sync::Arc;
use serde::Deserialize;
use serde_json::Value;
use vegart_core::{Result, VegaError};
use crate::chat_template::NormalizedMessage;
use crate::output_parser::ToolSchemaIndex;
use crate::router::AppState;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SamplingProfile {
    Classification,
    Extraction,
    Tools,
    Coding,
    Prose,
}

impl SamplingProfile {
    pub(crate) fn temperature(self) -> f32 {
        match self {
            Self::Classification => 0.0,
            Self::Extraction => 0.1,
            Self::Tools => 0.3,
            Self::Coding => 0.5,
            Self::Prose => 1.0,
        }
    }
}

fn tool_name(tool: &Value) -> &str {
    tool.get("function").unwrap_or(tool)["name"].as_str().unwrap_or_default()
}

pub(crate) struct ToolPlan {
    pub(crate) tools: Option<Vec<Value>>,
    pub(crate) policy: Arc<ToolSchemaIndex>,
    pub(crate) required: bool,
}

impl ToolPlan {
    pub(crate) fn prepare(
        state: &AppState,
        mut tools: Option<Vec<Value>>,
        choice: Option<&Value>,
        stable_tools: bool,
        messages: &mut Vec<NormalizedMessage>,
    ) -> Result<Self> {
        let invalid = |s: &str| VegaError::InvalidRequest(s.into());
        if messages.is_empty() {
            return Err(invalid("messages array must not be empty"));
        }
        let kind = match choice {
            None => "auto",
            Some(c) => c.as_str().or_else(|| c.get("type")?.as_str())
                .ok_or_else(|| invalid("invalid tool_choice"))?,
        };
        let forced = match kind {
            "none" => {
                tools = None;
                None
            }
            "auto" | "any" | "required" => None,
            "function" | "tool" => {
                let name = choice.and_then(|c| c.get("function").unwrap_or(c).get("name"))
                    .and_then(Value::as_str).filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| invalid("tool_choice needs a name"))?;
                Some(name)
            }
            _ => return Err(invalid("unsupported tool_choice")),
        };
        let required = forced.is_some() || matches!(kind, "any" | "required");
        if let (Some(list), Some(name)) = (&mut tools, forced) {
            list.retain(|t| t.get("function").unwrap_or(t)["name"] == name);
        }
        // Opt-in: preserve ranks and prompt bytes on legacy requests.
        if stable_tools {
            if let Some(list) = &mut tools {
                for tool in &mut *list {
                    tool.sort_all_objects();
                }
                list.sort_by(|a,b| tool_name(a).cmp(tool_name(b)));
            }
        }
        let offered = tools.as_deref().unwrap_or_default();
        if required && offered.is_empty() {
            return Err(invalid("required tool is not available"));
        }
        let policy = ToolSchemaIndex::checked(offered, required,
            state.grammar_factory.clone(), state.tokenizer.clone())?;
        if required {
            // Keep the normal tool definitions and message history intact.
            let i = messages.iter().take_while(|m| matches!(m.role.as_str(), "system" | "developer")).count();
            let instruction = "You must call one of the offered functions in this turn. Return a complete tool call with all required arguments.";
            if i > 0 {
                messages[i-1].content.push_str("\n\n");
                messages[i-1].content.push_str(instruction);
            } else {
                messages.insert(0, NormalizedMessage {
                    role: "system".into(), content: instruction.into(),
                    tool_calls: None, tool_call_id: None, image_payloads: vec![],
                });
            }
        }
        Ok(Self { tools, policy: Arc::new(policy), required })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_temperature_wins() {
        let profile: SamplingProfile = serde_json::from_str("\"coding\"").unwrap();
        assert_eq!(profile.temperature(), 0.5);
        let explicit = Some(0.9f32);
        let requested = Some(profile);
        assert_eq!(explicit.or(requested.map(SamplingProfile::temperature)), Some(0.9));
        assert!(serde_json::from_str::<SamplingProfile>("\"other\"").is_err());
    }
}
