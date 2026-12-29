//! DeepSeek-V4.1-Flash's chat template: the turns of the study's section 6.2
//! as golden conversations, and the effort levels as `reasoning_effort`.
//!
//! The template is the one the real GGUF header carries
//! (`tests/golden/deepseek41_template.jinja`); with `ARES_TEST_DEEPSEEK41`
//! set, a test checks that the file's template is the same bytes.

use ares_api::{Json, Tool, ToolCall};
use ares_tokenizer::{ChatOptions, ChatTemplate, Message};

const TEMPLATE: &str = include_str!("golden/deepseek41_template.jinja");

const BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
const EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
const SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
const USER: &str = "<\u{ff5c}User\u{ff5c}>";
const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
const THINK_END: &str = "</think>";
const THINK: &str = "<think>";
const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
const EFFORT_75: &str = "Reasoning Effort: 75 (range 1-100, the higher the value, the more \
                         thorough the reasoning)\n\n";

fn template() -> ChatTemplate {
    ChatTemplate::new(TEMPLATE, "", "").expect("the DeepSeek-V4.1 template compiles")
}

fn user(text: &str) -> Message {
    Message::new("user", text)
}

fn json(text: &str) -> Json {
    serde_json::from_str(text).unwrap()
}

fn with_var(mut options: ChatOptions, name: &str, value: Json) -> ChatOptions {
    options.variables.push((name.to_owned(), value));
    options
}

fn render(messages: &[Message], tools: &[Tool], options: &ChatOptions) -> String {
    template().render(messages, tools, options).unwrap_or_else(|e| panic!("{e}"))
}

fn weather() -> Tool {
    Tool {
        name: "weather".into(),
        description: "Gets the weather.".into(),
        parameters: json(
            r#"{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "number"}, "metric": {"type": "boolean"}, "opts": {"type": "object", "properties": {"unit": {"type": "string"}}}}, "required": ["city"]}"#,
        ),
    }
}

fn ping() -> Tool {
    Tool {
        name: "ping".into(),
        description: String::new(),
        parameters: json(r#"{"type": "object", "properties": {}}"#),
    }
}

fn tools_header() -> String {
    format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You \
         can invoke tools by writing a \"<{DSML} calls>\" block like the following:\n\n<{DSML} \
         calls>\n<{DSML} invoke name=\"$TOOL_NAME\">\n<{DSML} parameter \
         name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML} \
         parameter>\n...\n</{DSML} invoke>\n<{DSML} invoke name=\"$TOOL_NAME2\">\n...\n</{DSML} \
         invoke>\n</{DSML} calls>\n\nString parameters should be specified as is and set \
         `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the \
         value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled \
         (triggered by <think>), you MUST output your complete reasoning inside \
         <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output \
         directly after </think> with tool calls or final response.\n\n### Available Tool \
         Schemas\n\n{}\n{}\n\nYou MUST strictly follow the above defined tool name and \
         parameter schemas to invoke tool calls.\n",
        r#"{"name": "weather", "description": "Gets the weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "number"}, "metric": {"type": "boolean"}, "opts": {"type": "object", "properties": {"unit": {"type": "string"}}}}, "required": ["city"]}}"#,
        r#"{"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}}}"#,
    )
}

fn calls_weather_koeln() -> String {
    format!(
        "\n\n<{DSML} calls>\n<{DSML} invoke name=\"weather\">\n<{DSML} parameter name=\"city\" \
         string=\"true\">Köln</{DSML} parameter>\n<{DSML} parameter name=\"days\" \
         string=\"false\">3</{DSML} parameter>\n<{DSML} parameter name=\"metric\" \
         string=\"false\">true</{DSML} parameter>\n<{DSML} parameter name=\"opts\" \
         string=\"false\">{{\"unit\": \"c\"}}</{DSML} parameter>\n</{DSML} invoke>\n<{DSML} \
         invoke name=\"ping\">\n\n</{DSML} invoke>\n</{DSML} calls>"
    )
}

fn calls_weather_a_ping() -> String {
    format!(
        "\n\n<{DSML} calls>\n<{DSML} invoke name=\"weather\">\n<{DSML} parameter name=\"city\" \
         string=\"true\">A</{DSML} parameter>\n</{DSML} invoke>\n<{DSML} invoke \
         name=\"ping\">\n\n</{DSML} invoke>\n</{DSML} calls>"
    )
}

#[test]
fn turns_and_the_effort_line_are_golden() {
    let system_user = [Message::new("system", "You are helpful."), user("Hello")];
    assert_eq!(
        render(&system_user, &[], &ChatOptions::default()),
        format!("{BOS}{SYSTEM}{EFFORT_75}You are helpful.{USER}Hello{ASSISTANT}{THINK}")
    );

    // Thinking off: no effort line, and the prompt closes the block.
    let off = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
    assert_eq!(
        render(&system_user, &[], &off),
        format!("{BOS}{SYSTEM}You are helpful.{USER}Hello{ASSISTANT}{THINK_END}")
    );
    // Without a system message, thinking off does not write one.
    assert_eq!(
        render(&[user("Hello")], &[], &off),
        format!("{BOS}{USER}Hello{ASSISTANT}{THINK_END}")
    );
    // Without a generation prompt, the prompt ends after the user turn.
    let no_prompt = ChatOptions { add_generation_prompt: false, ..ChatOptions::default() };
    assert_eq!(
        render(&system_user, &[], &no_prompt),
        format!("{BOS}{SYSTEM}{EFFORT_75}You are helpful.{USER}Hello")
    );

    // The effort level arrives as a number at the start of the prompt.
    let user_only = [user("Hello")];
    for (effort, budget) in [("low", 50), ("high", 75), ("max", 100)] {
        let options =
            with_var(ChatOptions::default(), "reasoning_effort", Json::String(effort.to_owned()));
        let line = format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough \
             the reasoning)\n\n"
        );
        assert_eq!(
            render(&user_only, &[], &options),
            format!("{BOS}{SYSTEM}{line}{USER}Hello{ASSISTANT}{THINK}"),
            "{effort}"
        );
    }
    let integer = with_var(ChatOptions::default(), "reasoning_effort", Json::Int(42));
    assert_eq!(
        render(&user_only, &[], &integer),
        format!(
            "{BOS}{SYSTEM}Reasoning Effort: 42 (range 1-100, the higher the value, the more \
             thorough the reasoning)\n\n{USER}Hello{ASSISTANT}{THINK}"
        )
    );
}

#[test]
fn reasoning_of_earlier_turns_is_dropped_without_tools_and_kept_with_them() {
    let mut assistant = Message::new("assistant", "Hello!");
    assistant.reasoning_content = "I greeted.".into();
    let messages = [Message::new("system", "Be brief."), user("Hi"), assistant, user("Again")];
    assert_eq!(
        render(&messages, &[], &ChatOptions::default()),
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}Be brief.{USER}Hi{ASSISTANT}{THINK_END}Hello!{EOS}{USER}\
             Again{ASSISTANT}{THINK}"
        )
    );

    let tools = [weather(), ping()];
    assert_eq!(
        render(&messages, &tools, &ChatOptions::default()),
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}Be brief.\n\n{}{USER}Hi{ASSISTANT}{THINK}I greeted.\
             {THINK_END}Hello!{EOS}{USER}Again{ASSISTANT}{THINK}",
            tools_header()
        )
    );
}

#[test]
fn tool_results_are_ordered_as_the_calls_and_written_as_dsml() {
    let mut call = Message::new("assistant", "I will look it up.");
    call.tool_calls = vec![
        ToolCall {
            id: Some("call_1".into()),
            name: "weather".into(),
            arguments: json(r#"{"city":"Köln","days":3,"metric":true,"opts":{"unit":"c"}}"#),
        },
        ToolCall { id: Some("call_2".into()), name: "ping".into(), arguments: json("{}") },
    ];
    let mut first = Message::new("tool", "12 degrees");
    first.name = "weather".into();
    first.tool_call_id = "call_1".into();
    let mut second = Message::new("tool", "ok");
    second.name = "ping".into();
    second.tool_call_id = "call_2".into();
    let messages =
        [Message::new("system", "Sys."), user("How is the weather?"), call, first, second];
    let prompt = render(&messages, &[weather(), ping()], &ChatOptions::default());
    assert_eq!(
        prompt,
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}Sys.\n\n{}{USER}How is the weather?{ASSISTANT}\
             {THINK}{THINK_END}I will look it up.{}{EOS}{USER}<tool_result>12 \
             degrees</tool_result>\n\n<tool_result>ok</tool_result>{ASSISTANT}{THINK}",
            tools_header(),
            calls_weather_koeln()
        )
    );

    // Results that arrive out of order are sorted by the order of the calls.
    let mut call = Message::new("assistant", "");
    call.tool_calls = vec![
        ToolCall {
            id: Some("call_a".into()),
            name: "weather".into(),
            arguments: json(r#"{"city":"A"}"#),
        },
        ToolCall { id: Some("call_b".into()), name: "ping".into(), arguments: json("{}") },
    ];
    let mut result_b = Message::new("tool", "RESULT_B");
    result_b.tool_call_id = "call_b".into();
    let mut result_a = Message::new("tool", "RESULT_A");
    result_a.tool_call_id = "call_a".into();
    let off = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
    assert_eq!(
        render(&[user("Question"), call, result_b, result_a], &[], &off),
        format!(
            "{BOS}{USER}Question{ASSISTANT}{THINK_END}{}{EOS}{USER}<tool_result>RESULT_A\
             </tool_result>\n\n<tool_result>RESULT_B</tool_result>{ASSISTANT}{THINK_END}",
            calls_weather_a_ping()
        )
    );
}

#[test]
fn system_messages_in_the_middle_get_their_marker() {
    let messages = [
        Message::new("system", "S1"),
        user("U1"),
        Message::new("assistant", "A1"),
        Message::new("system", "S2"),
        user("U2"),
    ];
    assert_eq!(
        render(&messages, &[], &ChatOptions::default()),
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}S1{USER}U1{ASSISTANT}{THINK_END}A1{EOS}{SYSTEM}S2{USER}U2\
             {ASSISTANT}{THINK}"
        )
    );
}

/// The template in `tests/golden` is the one the real model file carries.
#[test]
fn the_template_fixture_is_the_model_files() {
    let Some(path) = std::env::var_os("ARES_TEST_DEEPSEEK41") else {
        eprintln!("skipped: set ARES_TEST_DEEPSEEK41=<DeepSeek-V4.1 GGUF> to check the template");
        return;
    };
    let gguf = ares_gguf::Gguf::open_alone(&path).unwrap();
    assert_eq!(gguf.str("tokenizer.chat_template"), Some(TEMPLATE));
}

/// The template writes calls in the DSML form the splitter and the grammar
/// read.
#[test]
fn the_template_fixture_reads_as_dsml() {
    let format = template().tool_format().expect("the template writes calls in a form");
    assert_eq!(format.trigger(), format!("<{DSML} calls>"));
    let dsml = format.dsml.expect("the DSML form");
    assert_eq!(dsml.param_close, format!("</{DSML} parameter>"));
}
