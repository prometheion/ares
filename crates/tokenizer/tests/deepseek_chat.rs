//! DeepSeek-V4.1's chat template (Unsloth's DS41 template with DSML), its
//! thinking modes, and its tool-call format, against the real GGUF header.
//!
//! The test needs the model header named by `ARES_TEST_DEEPSEEK41`; the
//! metadata-only first part of the split file is enough, opened without the
//! other parts. Without it the model tests say so and pass:
//!
//! ```text
//! ARES_TEST_DEEPSEEK41=/path/to/DeepSeek-V4.1-Flash-...-00001-of-00005.gguf \
//!     cargo test -p ares-tokenizer --test deepseek_chat
//! ```

use ares_api::{Json, Tool, ToolCall};
use ares_gguf::Gguf;
use ares_tokenizer::{ChatError, ChatOptions, ChatTemplate, EncodeOptions, Message, Tokenizer};

const BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
const EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
const SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
const USER: &str = "<\u{ff5c}User\u{ff5c}>";
const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
const THINK: &str = "<think>";
const THINK_END: &str = "</think>";
const LATEST_REMINDER: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
const IMAGE: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
const EFFORT_75: &str = "Reasoning Effort: 75 (range 1-100, the higher the value, the more \
                         thorough the reasoning)\n\n";

const WEATHER_SCHEMA: &str = r#"{"name": "weather", "description": "Gets the weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "number"}, "metric": {"type": "boolean"}, "opts": {"type": "object", "properties": {"unit": {"type": "string"}}}}, "required": ["city"]}}"#;
const PING_SCHEMA: &str =
    r#"{"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}}}"#;

fn tools_prefix() -> String {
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
         Schemas\n\n"
    )
}

const TOOLS_SUFFIX: &str = "\n\nYou MUST strictly follow the above defined tool name and \
                            parameter schemas to invoke tool calls.\n";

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

fn calls_weather_a() -> String {
    format!(
        "\n\n<{DSML} calls>\n<{DSML} invoke name=\"weather\">\n<{DSML} parameter name=\"city\" \
         string=\"true\">A</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"
    )
}

fn model() -> Option<Tokenizer> {
    let Some(path) = std::env::var_os("ARES_TEST_DEEPSEEK41") else {
        eprintln!(
            "skipped: set ARES_TEST_DEEPSEEK41=<DeepSeek-V4.1 GGUF header> to test the chat \
             template and DSML tool calls"
        );
        return None;
    };
    let gguf = Gguf::open_alone(&path).unwrap();
    assert_eq!(gguf.str("general.architecture"), Some("deepseek41"));
    assert_eq!(gguf.str("tokenizer.ggml.pre"), Some("joyai-llm"));
    let source = gguf.str("tokenizer.chat_template").expect("tokenizer.chat_template");
    assert!(source.contains(&format!("<{DSML} calls>")), "the DS41 DSML template");
    Some(Tokenizer::from_gguf(&gguf).unwrap())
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

fn render(
    tokenizer: &Tokenizer,
    messages: &[Message],
    tools: &[Tool],
    options: &ChatOptions,
) -> String {
    tokenizer.render_chat(messages, tools, options).unwrap_or_else(|e| panic!("{e}"))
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
    format!("{}{WEATHER_SCHEMA}\n{PING_SCHEMA}{TOOLS_SUFFIX}", tools_prefix())
}

fn tool_prompt(tokenizer: &Tokenizer) -> String {
    let mut assistant = Message::new("assistant", "I will look it up.");
    assistant.tool_calls = vec![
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
        [Message::new("system", "Sys."), user("How is the weather?"), assistant, first, second];
    render(tokenizer, &messages, &[weather(), ping()], &ChatOptions::default())
}

#[test]
fn the_dialect_supports_integer_dict_and_length_of_an_iterable() {
    let template = |source: &str| ChatTemplate::new(source, "", "").unwrap();
    let render = |source: &str| {
        template(source)
            .render(
                &[user("x")],
                &[],
                &ChatOptions { add_generation_prompt: false, ..ChatOptions::default() },
            )
            .unwrap_or_else(|e| panic!("{source}: {e}"))
    };
    assert_eq!(
        render(
            "{{ 42 is integer }}{{ 42.0 is integer }}{{ true is integer }}{{ '42' is integer }}\
             {{ 42 is not boolean }}"
        ),
        "TrueFalseFalseFalseTrue"
    );
    assert_eq!(
        render("{% set b = {'a': 1, 'b': 2} %}{{ dict(b, b=3, c=4) | tojson }}"),
        r#"{"a": 1, "b": 3, "c": 4}"#
    );
    assert_eq!(
        render("{{ dict([['x', 1], ['y', 'z']], z=2) | tojson }}"),
        r#"{"x": 1, "y": "z", "z": 2}"#
    );
    assert_eq!(render("{{ dict(a=1, b='x') | tojson }}"), r#"{"a": 1, "b": "x"}"#);
    assert_eq!(render("{{ ([1, 2] + [3]) | length }}"), "3");
    let error = template("{{ dict(1, a=2) }}")
        .render(&[user("x")], &[], &ChatOptions::default())
        .unwrap_err();
    assert!(matches!(error, ChatError::Render(_)), "{error}");
}

#[test]
fn the_real_template_compiles_with_the_supported_dialect() {
    let Some(tokenizer) = model() else { return };
    assert!(tokenizer.has_chat_template());
    let source = tokenizer.chat_template_source().expect("the template compiled");
    assert!(source.contains(&format!("<{DSML} calls>")));
    tokenizer.compile_template(source).expect("the template compiles");
    assert!(!tokenizer.system_first());

    let format = tokenizer.thinking_format().expect("the template thinks");
    assert_eq!(format.start, THINK);
    assert_eq!(format.end, THINK_END);
    assert_eq!(format.prompt_on, THINK);
    assert_eq!(format.prompt_off, "");
    assert!(format.on_by_default && format.effort && format.switchable());
    assert!(format.refused_efforts.is_empty());

    let tools = tokenizer.tool_format().expect("the template writes DSML calls");
    assert_eq!(tools.trigger(), format!("<{DSML} calls>"));
    let dsml = tools.dsml.clone().expect("the DSML form");
    assert_eq!(dsml.before_calls, "\n\n");
    assert_eq!(dsml.calls_open, format!("<{DSML} calls>"));
    assert_eq!(dsml.calls_gap, "\n");
    assert_eq!(dsml.between_calls, "\n");
    assert_eq!(dsml.before_calls_close, "\n");
    assert_eq!(dsml.calls_close, format!("</{DSML} calls>"));
    assert_eq!(dsml.invoke_open, format!("<{DSML} invoke name=\""));
    assert_eq!(dsml.name_close, "\">");
    assert_eq!(dsml.invoke_gap, "\n");
    assert_eq!(dsml.invoke_close, format!("</{DSML} invoke>"));
    assert_eq!(dsml.param_open, format!("<{DSML} parameter name=\""));
    assert_eq!(dsml.key_close, "\" string=\"");
    assert_eq!(dsml.string_value, "true");
    assert_eq!(dsml.json_value, "false");
    assert_eq!(dsml.value_open, "\">");
    assert_eq!(dsml.param_close, format!("</{DSML} parameter>"));
    assert_eq!(dsml.between_params, "\n");
}

#[test]
fn renders_normal_chat_and_thinking_with_effort() {
    let Some(tokenizer) = model() else { return };
    let system_user = [Message::new("system", "You are helpful."), user("Hello")];

    assert_eq!(
        render(&tokenizer, &system_user, &[], &ChatOptions::default()),
        format!("{BOS}{SYSTEM}{EFFORT_75}You are helpful.{USER}Hello{ASSISTANT}{THINK}")
    );

    let off = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
    assert_eq!(
        render(&tokenizer, &system_user, &[], &off),
        format!("{BOS}{SYSTEM}You are helpful.{USER}Hello{ASSISTANT}{THINK_END}")
    );

    let user_only = [user("Hello")];
    for (effort, budget) in [("low", 50), ("high", 75), ("max", 100)] {
        let options =
            with_var(ChatOptions::default(), "reasoning_effort", Json::String(effort.to_owned()));
        let effort_line = format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough \
             the reasoning)\n\n"
        );
        assert_eq!(
            render(&tokenizer, &user_only, &[], &options),
            format!("{BOS}{SYSTEM}{effort_line}{USER}Hello{ASSISTANT}{THINK}"),
            "{effort}"
        );
    }
    let integer_effort = with_var(ChatOptions::default(), "reasoning_effort", Json::Int(42));
    assert_eq!(
        render(&tokenizer, &user_only, &[], &integer_effort),
        format!(
            "{BOS}{SYSTEM}Reasoning Effort: 42 (range 1-100, the higher the value, the more \
             thorough the reasoning)\n\n{USER}Hello{ASSISTANT}{THINK}"
        )
    );

    let chat_mode = with_var(ChatOptions::default(), "thinking_mode", Json::String("chat".into()));
    assert_eq!(
        render(&tokenizer, &user_only, &[], &chat_mode),
        format!("{BOS}{USER}Hello{ASSISTANT}{THINK_END}")
    );
    let thinking_mode = with_var(
        with_var(ChatOptions::default(), "thinking_mode", Json::String("thinking".into())),
        "reasoning_effort",
        Json::String("low".into()),
    );
    assert_eq!(
        render(&tokenizer, &user_only, &[], &thinking_mode),
        format!(
            "{BOS}{SYSTEM}Reasoning Effort: 50 (range 1-100, the higher the value, the more \
             thorough the reasoning)\n\n{USER}Hello{ASSISTANT}{THINK}"
        )
    );

    let no_prompt = ChatOptions { add_generation_prompt: false, ..ChatOptions::default() };
    assert_eq!(
        render(&tokenizer, &system_user, &[], &no_prompt),
        format!("{BOS}{SYSTEM}{EFFORT_75}You are helpful.{USER}Hello")
    );

    for (name, value, needle) in [
        ("thinking_mode", Json::String("weird".into()), "Invalid thinking_mode `weird`"),
        ("reasoning_effort", Json::String("ultra".into()), "Invalid reasoning effort: ultra"),
        ("reasoning_effort", Json::Bool(true), "Invalid reasoning effort: True"),
    ] {
        let options = with_var(ChatOptions::default(), name, value);
        let error = tokenizer.render_chat(&user_only, &[], &options).unwrap_err();
        assert!(
            matches!(&error, ChatError::Render(what) if what.contains(needle)),
            "{name}: {error}"
        );
    }
}

#[test]
fn renders_multi_turn_reasoning_and_message_merging() {
    let Some(tokenizer) = model() else { return };
    let mut assistant = Message::new("assistant", "Hello!");
    assistant.reasoning_content = "I greeted.".into();
    let messages = [Message::new("system", "Be brief."), user("Hi"), assistant, user("Again")];
    // Without tools, thinking mode drops the reasoning of an earlier turn.
    assert_eq!(
        render(&tokenizer, &messages, &[], &ChatOptions::default()),
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}Be brief.{USER}Hi{ASSISTANT}{THINK_END}Hello!{EOS}{USER}\
             Again{ASSISTANT}{THINK}"
        )
    );
    let preserve = with_var(ChatOptions::default(), "preserve_reasoning", Json::Bool(true));
    assert_eq!(
        render(&tokenizer, &messages, &[], &preserve),
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}Be brief.{USER}Hi{ASSISTANT}{THINK}I greeted.{THINK_END}\
             Hello!{EOS}{USER}Again{ASSISTANT}{THINK}"
        )
    );

    let no_prompt = ChatOptions { add_generation_prompt: false, ..ChatOptions::default() };
    assert_eq!(
        render(&tokenizer, &[user("one"), user("two")], &[], &no_prompt),
        format!("{BOS}{SYSTEM}{EFFORT_75}{USER}one\n\ntwo")
    );

    let mid_system = [
        Message::new("system", "S1"),
        user("U1"),
        Message::new("assistant", "A1"),
        Message::new("system", "S2"),
        user("U2"),
    ];
    assert_eq!(
        render(&tokenizer, &mid_system, &[], &ChatOptions::default()),
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}S1{USER}U1{ASSISTANT}{THINK_END}A1{EOS}{SYSTEM}S2{USER}U2\
             {ASSISTANT}{THINK}"
        )
    );

    assert_eq!(
        render(
            &tokenizer,
            &[user("Hi"), Message::new("latest_reminder", "remember")],
            &[],
            &ChatOptions::default()
        ),
        format!("{BOS}{SYSTEM}{EFFORT_75}{USER}Hi{ASSISTANT}{THINK}{LATEST_REMINDER}remember")
    );

    // `developer` is mapped to `system` for templates without gpt-oss channels.
    let off = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
    assert_eq!(
        render(
            &tokenizer,
            &[Message::new("developer", "You are helpful."), user("Hello")],
            &[],
            &off
        ),
        format!("{BOS}{SYSTEM}You are helpful.{USER}Hello{ASSISTANT}{THINK_END}")
    );
}

#[test]
fn writes_openai_tools_and_dsml_calls_with_dict_arguments() {
    let Some(tokenizer) = model() else { return };
    let header = tools_header();
    assert_eq!(
        render(
            &tokenizer,
            &[Message::new("system", "Sys."), user("Hi")],
            &[weather(), ping()],
            &ChatOptions::default()
        ),
        format!("{BOS}{SYSTEM}{EFFORT_75}Sys.\n\n{header}{USER}Hi{ASSISTANT}{THINK}")
    );

    let prompt = tool_prompt(&tokenizer);
    assert_eq!(
        prompt,
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}Sys.\n\n{header}{USER}How is the weather?{ASSISTANT}\
             {THINK}{THINK_END}I will look it up.{}{EOS}{USER}<tool_result>12 \
             degrees</tool_result>\n\n<tool_result>ok</tool_result>{ASSISTANT}{THINK}",
            calls_weather_koeln()
        )
    );
    let city = format!("<{DSML} parameter name=\"city\" string=\"true\">Köln</{DSML} parameter>");
    assert!(prompt.contains(&city));
    let metric =
        format!("<{DSML} parameter name=\"metric\" string=\"false\">true</{DSML} parameter>");
    assert!(prompt.contains(&metric));
    let opts = format!(
        "<{DSML} parameter name=\"opts\" string=\"false\">{{\"unit\": \"c\"}}</{DSML} parameter>"
    );
    assert!(prompt.contains(&opts));
    assert_eq!(
        prompt.matches(DSML).count(),
        header.matches(DSML).count() + calls_weather_koeln().matches(DSML).count(),
        "the DSML token opens every parameter, call and the calls block"
    );
}

#[test]
fn tool_call_arguments_as_a_json_string_are_refused() {
    let Some(tokenizer) = model() else { return };
    let call = |arguments: Json| {
        let mut assistant = Message::new("assistant", "");
        assistant.tool_calls =
            vec![ToolCall { id: Some("call_1".into()), name: "weather".into(), arguments }];
        assistant
    };
    for text in [r#"{"city":"Köln"}"#, "\"Köln\""] {
        let error = tokenizer
            .render_chat(
                &[user("Hi"), call(Json::String(text.into()))],
                &[],
                &ChatOptions::default(),
            )
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ChatError::Render(what) if what.contains(
                    "Tool call arguments must be a dict, not a JSON string"
                )
            ),
            "{text:?}: {error}"
        );
    }
    // A string that does not look like JSON is wrapped under the key `arguments`.
    let off = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
    let rendered = render(&tokenizer, &[user("Hi"), call(Json::String("plain".into()))], &[], &off);
    let plain =
        format!("<{DSML} parameter name=\"arguments\" string=\"true\">plain</{DSML} parameter>");
    assert!(rendered.contains(&plain));

    let error = tokenizer
        .render_chat(&[Message::new("weird", "x")], &[], &ChatOptions::default())
        .unwrap_err();
    assert!(
        matches!(&error, ChatError::Render(what) if what.contains("Unknown role: weird")),
        "{error}"
    );
}

#[test]
fn merges_and_reorders_tool_results_and_consecutive_users() {
    let Some(tokenizer) = model() else { return };
    let calls = || {
        let mut assistant = Message::new("assistant", "");
        assistant.tool_calls = vec![
            ToolCall {
                id: Some("call_a".into()),
                name: "weather".into(),
                arguments: json(r#"{"city":"A"}"#),
            },
            ToolCall { id: Some("call_b".into()), name: "ping".into(), arguments: json("{}") },
        ];
        assistant
    };
    let mut result_b = Message::new("tool", "RESULT_B");
    result_b.tool_call_id = "call_b".into();
    let mut result_a = Message::new("tool", "RESULT_A");
    result_a.tool_call_id = "call_a".into();
    let off = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
    assert_eq!(
        render(
            &tokenizer,
            &[user("Question"), calls(), result_b.clone(), result_a.clone()],
            &[],
            &off
        ),
        format!(
            "{BOS}{USER}Question{ASSISTANT}{THINK_END}{}{EOS}{USER}<tool_result>RESULT_A\
             </tool_result>\n\n<tool_result>RESULT_B</tool_result>{ASSISTANT}{THINK_END}",
            calls_weather_a_ping()
        )
    );

    // Results that do not match a call id keep their place at order 0.
    let mut result_x = Message::new("tool", "X");
    result_x.tool_call_id = "call_b".into();
    let mut result_y = Message::new("tool", "Y");
    result_y.tool_call_id = "nope".into();
    let mut result_z = Message::new("tool", "Z");
    result_z.tool_call_id = "call_a".into();
    assert_eq!(
        render(&tokenizer, &[user("Question"), calls(), result_x, result_y, result_z], &[], &off),
        format!(
            "{BOS}{USER}Question{ASSISTANT}{THINK_END}{}{EOS}{USER}<tool_result>Y</tool_result>\n\
             \n<tool_result>Z</tool_result>\n\n<tool_result>X</tool_result>{ASSISTANT}\
             {THINK_END}",
            calls_weather_a_ping()
        )
    );

    let mut one_call = Message::new("assistant", "");
    one_call.tool_calls = vec![ToolCall {
        id: Some("call_a".into()),
        name: "weather".into(),
        arguments: json(r#"{"city":"A"}"#),
    }];
    let mut result_one = Message::new("tool", "RESULT_A");
    result_one.tool_call_id = "call_a".into();
    let no_prompt = ChatOptions { add_generation_prompt: false, ..ChatOptions::default() };
    assert_eq!(
        render(
            &tokenizer,
            &[user("Question"), one_call, result_one, user("Follow up")],
            &[],
            &no_prompt
        ),
        format!(
            "{BOS}{SYSTEM}{EFFORT_75}{USER}Question{ASSISTANT}{THINK_END}{}{EOS}{USER}\
             <tool_result>RESULT_A</tool_result>\n\nFollow up",
            calls_weather_a()
        )
    );
}

#[test]
fn control_and_dsml_tokens_encode_coherently_with_the_rendered_prompt() {
    let Some(tokenizer) = model() else { return };
    assert_eq!(tokenizer.n_tokens(), 129_280);
    assert_eq!(tokenizer.special_tokens().bos, Some(0));
    assert_eq!(tokenizer.special_tokens().eos, Some(1));
    assert!(!tokenizer.adds_bos() && !tokenizer.adds_eos());

    let encode = |text: &str, parse_special: bool| {
        tokenizer.encode(text, EncodeOptions { add_special: false, parse_special })
    };
    let control = [
        (BOS, 0u32),
        (EOS, 1),
        (SYSTEM, 128_799),
        (USER, 128_803),
        (ASSISTANT, 128_804),
        (LATEST_REMINDER, 128_828),
        (IMAGE, 129_264),
    ];
    for (text, id) in control {
        assert_eq!(tokenizer.special_token_id(text), Some(id), "{text}");
        assert_eq!(encode(text, true), [id], "{text}");
        assert!(!encode(text, false).contains(&id), "{text} without parse_special");
    }
    for (text, id) in [(THINK, 128_821u32), (THINK_END, 128_822), (DSML, 128_825)] {
        assert_eq!(tokenizer.special_token_id(text), Some(id), "{text}");
        assert_eq!(encode(text, true), [id], "{text}");
        assert_eq!(encode(text, false), [id], "{text} is user-defined in the vocabulary");
    }

    let messages = [Message::new("system", "You are helpful."), user("Hello")];
    let prompt = render(&tokenizer, &messages, &[], &ChatOptions::default());
    let special = encode(&prompt, true);
    assert_eq!(special.first(), Some(&0), "the prompt opens with the beginning-of-sentence token");
    assert_eq!(
        tokenizer.encode(&prompt, EncodeOptions { add_special: true, parse_special: true }),
        special,
        "the model adds neither BOS nor EOS on its own"
    );
    for id in [0, 128_799, 128_803, 128_804, 128_821] {
        assert!(special.contains(&id), "the tokenized prompt holds {id}");
    }
    assert!(!special.contains(&128_822), "thinking on leaves the reasoning block open");
    assert_eq!(tokenizer.decode(&special, true).unwrap(), prompt.as_bytes());
    let plain = encode(&prompt, false);
    assert!(!plain.contains(&0) && !plain.contains(&128_799));
    assert!(!plain.contains(&128_803) && !plain.contains(&128_804));
    assert!(plain.contains(&128_821), "the user-defined <think> token is parsed without the flag");
    assert_eq!(tokenizer.decode(&plain, true).unwrap(), prompt.as_bytes());

    let tools_prompt = tool_prompt(&tokenizer);
    let dsml_count = tools_prompt.matches(DSML).count();
    let special = encode(&tools_prompt, true);
    assert_eq!(
        special.iter().filter(|&&id| id == 128_825).count(),
        dsml_count,
        "every DSML token in the prompt is its id"
    );
    assert_eq!(
        encode(&tools_prompt, false).iter().filter(|&&id| id == 128_825).count(),
        dsml_count
    );
    assert!(special.contains(&128_803) && special.contains(&128_804));
    assert_eq!(tokenizer.decode(&special, true).unwrap(), tools_prompt.as_bytes());
}
