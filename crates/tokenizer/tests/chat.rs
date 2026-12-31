//! Chat templates, with templates written for the tests.

mod common;

use ares_api::{Json, Tool, ToolCall};
use ares_tokenizer::{ChatError, ChatOptions, ChatTemplate, Message};
use common::*;

/// A template in the shape of ChatML: turns introduced by `<|im_start|>role` and ended by
/// `<|im_end|>`, tools in the first turn, calls written as `<call>`.
const CHATML: &str = r#"
{%- macro text(content) -%}
    {%- if content is string -%}{{ content }}
    {%- else -%}{%- for part in content -%}{{ part.text }}{%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{%- if tools -%}
<|im_start|>system
{% for tool in tools %}{{ tool | tojson }}
{% endfor %}<|im_end|>
{% endif -%}
{%- for message in messages -%}
<|im_start|>{{ message.role }}
{{ text(message.content) | trim }}
{%- for call in message.tool_calls or [] %}
<call name="{{ call.function.name }}">{{ call.function.arguments | tojson }}</call>
{%- endfor %}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{% if enable_thinking is false %}<think></think>
{% endif -%}
{%- endif -%}
"#;

fn chatml() -> ChatTemplate {
    ChatTemplate::new(CHATML, "", "").unwrap()
}

fn render(
    template: &str,
    messages: &[Message],
    options: &ChatOptions,
) -> Result<String, ChatError> {
    ChatTemplate::new(template, "<bos>", "<eos>")?.render(messages, &[], options)
}

fn user(text: &str) -> Message {
    Message::new("user", text)
}

fn no_prompt() -> ChatOptions {
    ChatOptions { add_generation_prompt: false, ..ChatOptions::default() }
}

fn json(text: &str) -> Json {
    serde_json::from_str(text).unwrap()
}

#[test]
fn renders_a_conversation_with_the_start_of_the_answer() {
    let messages = [
        Message::new("system", "Be brief."),
        user("Hi"),
        Message::new("assistant", "Hello!"),
        user("Bye"),
    ];
    assert_eq!(
        chatml().render(&messages, &[], &ChatOptions::default()).unwrap(),
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
         <|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        chatml().render(&messages[1..2], &[], &no_prompt()).unwrap(),
        "<|im_start|>user\nHi<|im_end|>\n"
    );
}

#[test]
fn passes_the_thinking_switch_to_the_template() {
    let off = ChatOptions { enable_thinking: false, ..ChatOptions::default() };
    assert_eq!(
        chatml().render(&[user("Hi")], &[], &off).unwrap(),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
    );
    // On is the default, and a template that does not look at it does not care.
    assert!(
        !chatml().render(&[user("Hi")], &[], &ChatOptions::default()).unwrap().contains("<think>")
    );
}

#[test]
fn treats_the_role_developer_as_system() {
    let template = "{% for m in messages %}[{{ m.role }}]{% endfor %}";
    let messages = [Message::new("developer", "x"), user("y")];
    assert_eq!(render(template, &messages, &no_prompt()).unwrap(), "[system][user]");
    // Unless the template deals with the channels of gpt-oss itself.
    let channels = "{# <|channel|> #}{% for m in messages %}[{{ m.role }}]{% endfor %}";
    assert_eq!(render(channels, &messages, &no_prompt()).unwrap(), "[developer][user]");
}

#[test]
fn gives_the_optional_fields_only_when_they_are_there() {
    let template = "{% for m in messages %}{{ m.reasoning_content is defined }}{{ m.name is defined }}{{ m.tool_call_id is defined }}{{ m.tool_calls is defined }};{% endfor %}";
    let full = Message {
        role: "tool".into(),
        content: "r".into(),
        reasoning_content: "why".into(),
        name: "get".into(),
        tool_call_id: "c1".into(),
        tool_calls: vec![ToolCall { id: None, name: "f".into(), arguments: json("{}") }],
    };
    assert_eq!(
        render(template, &[user("x"), full], &no_prompt()).unwrap(),
        "FalseFalseFalseFalse;TrueTrueTrueTrue;"
    );
}

#[test]
fn turns_the_arguments_of_a_call_into_an_object_and_keeps_the_order_of_keys() {
    let call = ToolCall {
        id: Some("c1".into()),
        name: "search".into(),
        arguments: json(
            r#"{"zeta": 1, "alpha": {"y": [1, 2.5, "x", null, true], "b": "ä\n"}, "n": 12345678901234567890}"#,
        ),
    };
    let message =
        Message { role: "assistant".into(), tool_calls: vec![call], ..Message::default() };
    assert_eq!(
        chatml().render(&[message], &[], &no_prompt()).unwrap(),
        "<|im_start|>assistant\n<call name=\"search\">{\"zeta\": 1, \"alpha\": {\"y\": [1, 2.5, \"x\", null, true], \
         \"b\": \"ä\\n\"}, \"n\": 12345678901234567890}</call><|im_end|>\n"
    );
    let ids =
        "{% for m in messages %}{{ m.tool_calls[0].id }}|{{ m.tool_calls[0].type }};{% endfor %}";
    let with_id = Message {
        role: "assistant".into(),
        tool_calls: vec![ToolCall {
            id: Some("c9".into()),
            name: "f".into(),
            arguments: json("{}"),
        }],
        ..Message::default()
    };
    let without_id = Message {
        role: "assistant".into(),
        tool_calls: vec![ToolCall { id: None, name: "f".into(), arguments: json("{}") }],
        ..Message::default()
    };
    assert_eq!(
        render(ids, &[with_id, without_id], &no_prompt()).unwrap(),
        "c9|function;|function;"
    );
}

#[test]
fn shows_the_tools_as_the_api_describes_them() {
    let tools = [
        Tool {
            name: "weather".into(),
            description: "Gets the \"weather\"".into(),
            parameters: json(
                r#"{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "default": 0.5}}, "required": ["city"]}"#,
            ),
        },
        Tool { name: "ping".into(), description: String::new(), parameters: json("{}") },
    ];
    assert_eq!(
        chatml().render(&[user("x")], &tools, &no_prompt()).unwrap(),
        "<|im_start|>system\n\
         {\"type\": \"function\", \"function\": {\"name\": \"weather\", \"description\": \"Gets the \\\"weather\\\"\", \
         \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \
         \"days\": {\"type\": \"integer\", \"default\": 0.5}}, \"required\": [\"city\"]}}}\n\
         {\"type\": \"function\", \"function\": {\"name\": \"ping\", \"description\": \"\", \"parameters\": {}}}\n\
         <|im_end|>\n<|im_start|>user\nx<|im_end|>\n"
    );
    // No tools, no `tools` for the template.
    assert_eq!(render("{{ tools is defined }}", &[user("x")], &no_prompt()).unwrap(), "False");
}

#[test]
fn writes_values_into_the_prompt_as_llama_cpp_does() {
    let r = |t: &str| render(t, &[user("x")], &no_prompt()).unwrap();
    assert_eq!(
        r("{{ true }}|{{ false }}|{{ none }}|{{ undefined_name }}|{{ 7 }}|{{ -3 }}"),
        "True|False|||7|-3"
    );
    assert_eq!(r("{{ 1.5 }}|{{ 2.0 }}|{{ 0.25 }}"), "1.5|2.0|0.25");
    // A list writes its items one after the other, a mapping nothing.
    assert_eq!(r("{{ [1, 'a', true] }}|{{ x }}"), "1aTrue|");
    // `string` writes Python's str().
    assert_eq!(
        r(
            "{{ true|string }}|{{ none|string }}|{{ 1.0|string }}|{{ 1e-5|string }}|{{ 'x'|string }}"
        ),
        "True|None|1.0|1e-05|x"
    );
    assert_eq!(r("{{ 'a' ~ 1 ~ 'b' }}|{{ 'a' + 'b' }}"), "a1b|ab");
}

#[test]
fn trims_white_space_and_counts_characters_as_python_does() {
    // Python's str.isspace: space, \t \n \v \f \r, and U+00A0, U+2003, U+0085 as well; not
    // U+200B (a zero width space is no white space to Python).
    let padded = Message::new("user", " \t\n\u{b}\u{c}\r\u{a0}é\u{2003}\u{200b}\u{85} \n");
    let template = "{% for m in messages %}[{{ m.content | trim }}]{{ m.content | trim | length }};{% endfor %}";
    assert_eq!(render(template, &[padded], &no_prompt()).unwrap(), "[é\u{2003}\u{200b}]3;");
    // A text cut by a length: what a slice cuts at is what the length counts.
    let cut = "{% set t = 'Größe: <mark>' %}{{ t[:t.split('<')[0] | length] }}|{{ t[(t | length) - 6:] }}";
    assert_eq!(render(cut, &[user("x")], &no_prompt()).unwrap(), "Größe: |<mark>");
    let unicode = "{{ 'äxä'.strip('ä') }}|{{ '\u{3000}a\u{3000}'.strip() }}";
    assert_eq!(render(unicode, &[user("x")], &no_prompt()).unwrap(), "x|a");
    let strips = "{{ ' ab '.strip() }}|{{ 'xxabxx'.strip('x') }}|{{ 'xxabxx'.lstrip('x') }}|{{ 'xxabxx'.rstrip('x') }}|{{ '\n a \n'.rstrip('\n') }}";
    assert_eq!(render(strips, &[user("x")], &no_prompt()).unwrap(), "ab|ab|abxx|xxab|\n a ");
}

/// A length reads a text and makes none: a template that measures every message for each message
/// has the steps for it, a thousand messages of a thousand characters.
#[test]
fn measures_every_message_for_each_message() {
    let messages = vec![user(&"ä".repeat(1000)); 1000];
    let template = "{% for m in messages %}{% for n in messages %}{% if n.content | length != 1000 %}x{% endif %}{% endfor %}{% endfor %}ok";
    assert_eq!(render(template, &messages, &no_prompt()).unwrap(), "ok");
}

#[test]
fn runs_what_the_template_of_qwen4_uses() {
    // A dictionary literal keeps the order of its keys, as Python and llama.cpp do.
    let dict = "{{ {'type': 'function', 'b': [1, 2]} | tojson }}";
    assert_eq!(
        render(dict, &[user("x")], &no_prompt()).unwrap(),
        r#"{"type": "function", "b": [1, 2]}"#
    );
    // Sorting by an attribute keeps the order of equal keys; numbers by value, strings by bytes.
    let sorted = "{% for i in [{'p': 2, 'n': 'a'}, {'p': 1, 'n': 'b'}, {'p': 2, 'n': 'c'}] | \
                  sort(attribute='p') %}{{ i.n }}{% endfor %}|{{ ['b', 'B', 'a'] | sort }}|\
                  {{ [3, 1, 2] | sort(reverse=true) }}";
    assert_eq!(render(sorted, &[user("x")], &no_prompt()).unwrap(), "bac|Bab|321");
    let mixed = "{{ [1, 'a'] | sort }}";
    assert!(render(mixed, &[user("x")], &no_prompt()).is_err());
    // The boolean test, and generation blocks that write what is in them.
    let boolean = "{{ true is boolean }}{{ none is boolean }}{{ 1 is boolean }}";
    assert_eq!(render(boolean, &[user("x")], &no_prompt()).unwrap(), "TrueFalseFalse");
    let generation = "a\n{%- generation -%}\n b {{- 'c' -}}\n{%- endgeneration %}\nd";
    assert_eq!(render(generation, &[user("x")], &no_prompt()).unwrap(), "abcd");
    let marks = "x {% generation %} y {%+ endgeneration -%} z";
    assert_eq!(render(marks, &[user("x")], &no_prompt()).unwrap(), "x  y z");
}

#[test]
fn writes_json_the_way_python_does() {
    let template = "{{ v | tojson }}";
    let with = |v: &str| {
        let options = ChatOptions {
            add_generation_prompt: false,
            variables: vec![("v".into(), json(v))],
            ..ChatOptions::default()
        };
        render(template, &[user("x")], &options).unwrap()
    };
    assert_eq!(with(r#"{"b": [1, 2], "a": {}, "c": []}"#), r#"{"b": [1, 2], "a": {}, "c": []}"#);
    assert_eq!(
        with(r#""ä€😀 \" \\ \n \t \u0001 </script> & '""#),
        "\"ä€😀 \\\" \\\\ \\n \\t \\u0001 </script> & '\""
    );
    assert_eq!(
        with("[0.5, 1.0, 100.0, 1e-5, 1e16, 1e22, -0.0, 3.14159, 123456789.125]"),
        "[0.5, 1.0, 100.0, 1e-05, 1e+16, 1e+22, -0.0, 3.14159, 123456789.125]"
    );
    assert_eq!(
        with("[0, -7, 9223372036854775807, 9223372036854775808, 18446744073709551615]"),
        "[0, -7, 9223372036854775807, 9223372036854775808, 18446744073709551615]"
    );
    assert_eq!(with("[true, false, null]"), "[true, false, null]");
}

#[test]
fn turns_raise_exception_into_an_error_with_its_message() {
    let template = "{% if messages|length > 1 %}{{ raise_exception('too many: ' ~ messages|length) }}{% endif %}ok";
    assert_eq!(render(template, &[user("x")], &no_prompt()).unwrap(), "ok");
    let error = render(template, &[user("x"), user("y")], &no_prompt()).unwrap_err();
    assert!(
        matches!(&error, ChatError::Render(what) if what.contains("too many: 2") && what.contains("line 1")),
        "{error}"
    );
}

#[test]
fn refuses_templates_that_use_what_is_not_supported_and_says_what_and_where() {
    let cases = [
        ("{{ x | wordwrap }}", "the filter 'wordwrap'"),
        ("{{ x is callable }}", "the test 'callable'"),
        ("a\n{{ x.append(1) }}", "the method '.append()'"),
        ("{{ lipsum() }}", "the function 'lipsum'"),
        ("{{ date_string }}", "'date_string'"),
        ("{{ a ** b }}", "the operator **"),
        ("{{ a < b in c }}", "'in' in a chain of comparisons"),
        ("{{ x.items }}", "'.items' without calling it"),
        ("{{ schema.keys }}", "'.keys' without calling it"),
        ("{% with a = 1 %}{{ a }}{% endwith %}", "a with block"),
        ("{% do x.append(1) %}", "a do statement"),
        (
            "{% for i in x %}{% set y %}{% break %}{% endset %}{% endfor %}",
            "a break or continue that is not directly in a loop",
        ),
        ("{{ f(*args) }}", "an argument list with * or **"),
        ("{{ x | map('wordwrap') }}", "the filter 'wordwrap'"),
        ("{{ x | map(f) }}", "a filter it does not spell out"),
        ("{{ x | selectattr('a', 'callable') }}", "the test 'callable'"),
    ];
    for (template, what) in cases {
        match ChatTemplate::new(template, "", "") {
            Err(ChatError::Unsupported { what: found, line }) => {
                assert!(found.contains(what), "{template:?}: {found}");
                assert_eq!(line, if template.starts_with("a\n") { 2 } else { 1 }, "{template:?}");
            }
            other => panic!("{template:?}: {other:?}"),
        }
    }
    // Statements MiniJinja has no switch for here are syntax errors.
    for template in [
        "{% include 'x' %}",
        "{% extends 'x' %}",
        "{% import 'x' as y %}",
        "{% call m() %}x{% endcall %}",
    ] {
        let error = ChatTemplate::new(template, "", "").unwrap_err();
        assert!(
            matches!(error, ChatError::Syntax(_) | ChatError::Unsupported { .. }),
            "{template:?}: {error}"
        );
    }
}

#[test]
fn reports_a_template_that_is_not_jinja() {
    for template in [
        "{% if %}",
        "{{ ",
        "{% for x in %}{% endfor %}",
        "{% endif %}",
        "{{ 'a }}",
        "{% for a.b in x %}{% endfor %}",
        "{%}",
        "{%",
        "{%-}",
        "{%+}",
        "{%--%}",
    ] {
        let error = ChatTemplate::new(template, "", "").unwrap_err();
        assert!(matches!(error, ChatError::Syntax(_)), "{template:?}: {error}");
    }
}

#[test]
fn reads_a_list_backwards_without_failing_on_an_empty_one() {
    let template = "[{% for m in messages[::-1] %}{{ m.role }},{% endfor %}][{% for t in tools[::-1] %}{{ t }}{% endfor %}][{{ messages[::-1] | length }}]";
    assert_eq!(render(template, &[], &no_prompt()).unwrap(), "[][][0]");
    assert_eq!(
        render(
            template,
            &[user("a"), Message::new("assistant", "b"), Message::new("tool", "c")],
            &no_prompt()
        )
        .unwrap(),
        "[tool,assistant,user,][][3]"
    );
}

#[test]
fn slices_one_sided_bounds_as_lists_and_strings() {
    let r = |t: &str| render(t, &[user("x")], &no_prompt()).unwrap();
    assert_eq!(
        r("{% set xs = [1, 2, 3, 4] %}{{ xs[1:] | length }}{{ xs[1:] is sequence }}{{ \
             xs[:-1] | tojson }}{{ xs[1:][0] }}|{{ 'abcd'[:-1] }}|{{ 'abcd'[2:] }}"),
        "3True[1, 2, 3]2|abc|cd"
    );
    assert_eq!(
        r("{% set xs = [1, 2, 3] %}{{ xs[-2:] | tojson }}{{ xs[1:] | tojson }}"),
        "[2, 3][2, 3]"
    );
}

/// The slice cuts what a chain of lookups, calls and slices gives, whatever the chain's spans
/// are: MiniJinja's span of every step after the first begins at the step before it.
#[test]
fn slices_what_a_chain_of_lookups_gives() {
    let r = |t: &str| render(t, &[user("axbxc")], &no_prompt());
    let set = "{% set m = {'a': [1, 2, 3], 'b': {'c': [4, 5, 6]}, 'l': [{'c': 'wxyz'}]} %}\
               {% set ns = namespace(a=[1, 2, 3]) %}{% set xs = [1, 2, 3, 4] %}";
    let case = |expression: &str| {
        r(&format!("{set}{{{{ {expression} | tojson }}}}"))
            .unwrap_or_else(|e| panic!("{expression}: {e}"))
    };
    assert_eq!(case("ns.a[1:]"), "[2, 3]");
    assert_eq!(case("m.a[1:]"), "[2, 3]");
    assert_eq!(case("m.b.c[1:]"), "[5, 6]");
    assert_eq!(case("m.b.c[::-1]"), "[6, 5, 4]");
    assert_eq!(case("m.b.c[:-1]"), "[4, 5]");
    assert_eq!(case("m['b'].c[1:]"), "[5, 6]");
    assert_eq!(case("m.l[0].c[1:]"), "\"xyz\"");
    assert_eq!(case("m.l[0].c[:-1]"), "\"wxy\"");
    assert_eq!(case("messages[0].content[1:]"), "\"xbxc\"");
    assert_eq!(case("messages[0].content.split('x')[1:]"), "[\"b\", \"c\"]");
    assert_eq!(case("'a\\nb'.split('\\n')[1:]"), "[\"b\"]");
    assert_eq!(case("xs[1:][::-1]"), "[4, 3, 2]");
    assert_eq!(case("xs[1:][1:]"), "[3, 4]");
    assert_eq!(case("xs[:-1][1:][:-1]"), "[2]");
    assert_eq!(case("m.b.c[1:][1:]"), "[6]");
    assert_eq!(case("(xs + [5])[1:]"), "[2, 3, 4, 5]");
    assert_eq!(case("(m.b.c)[::-1][1:]"), "[5, 4]");
    assert_eq!(case("(xs | sort)[1:]"), "[2, 3, 4]");
    assert_eq!(case("(xs[1:] | length + m.a[1:] | length)"), "5");
    assert_eq!(case("[xs[1:], m.b.c[:-1]]"), "[[2, 3, 4], [4, 5]]");
    assert_eq!(
        r(&format!("{set}{{{{ xs[1:] is sequence }}}}{{{{ m.b.c[1:] | length }}}}")).unwrap(),
        "True2"
    );
}

#[test]
fn unique_keeps_values_of_different_types_apart_and_join_defaults_empty() {
    let r = |t: &str| render(t, &[user("x")], &no_prompt()).unwrap();
    assert_eq!(
        r("{{ ['1', 1, 'true', true, '1', 1] | unique | tojson }}"),
        r#"["1", 1, "true", true]"#
    );
    assert_eq!(r("{{ ['a', 'b', 'c'] | join }}|{{ ['a', 'b'] | join('-') }}"), "abc|a-b");
}

/// `strftime_now` is not defined, so a template that asks first leaves the clock out, as it did
/// before the function was there. One that calls it without asking gets the date.
#[test]
fn a_template_that_asks_for_the_clock_goes_without() {
    let output = render(
        "{% if strftime_now is defined %}{{ strftime_now('%Y') }}{% else %}no clock{% endif %}\
         |{{ strftime_now('%Y') if strftime_now is defined else 'none' }}\
         |{% if date_string is not defined %}{% set date_string = '26 Jul 2024' %}{% endif %}\
         {{ date_string }}",
        &[user("x")],
        &no_prompt(),
    )
    .unwrap();
    assert_eq!(output, "no clock|none|26 Jul 2024");
    // A format that is not known matters only where the call runs.
    for call in ["strftime_now(date_format)", "strftime_now('%c')"] {
        let asked = format!("{{% if strftime_now is defined %}}{{{{ {call} }}}}{{% endif %}}ok");
        assert_eq!(render(&asked, &[user("x")], &no_prompt()).unwrap(), "ok");
    }
    let error = render("{{ strftime_now('%c') }}", &[user("x")], &no_prompt()).unwrap_err();
    assert!(error.to_string().contains("'%c' in the format of 'strftime_now'"), "{error}");
    let date = render("{{ strftime_now('%Y-%m-%d') }}", &[user("x")], &no_prompt()).unwrap();
    let year: u32 = date.split('-').next().unwrap().parse().unwrap();
    assert!(date.len() == 10 && year >= 2026, "{date}");
}

#[test]
fn lets_the_caller_set_variables_but_not_the_tokens_of_the_model() {
    // enable_thinking, preserve_thinking, clear_thinking, drop_thinking, reasoning_effort,
    // reasoning_strength, bos_token, eos_token, extra
    let template = "{{ enable_thinking }}|{{ preserve_thinking }}|{{ clear_thinking }}|{{ drop_thinking }}|{{ reasoning_effort }}|{{ reasoning_strength }}|{{ bos_token }}|{{ eos_token }}|{{ extra }}";
    let r = |variables: Vec<(&str, Json)>, thinking: bool| {
        let options = ChatOptions {
            add_generation_prompt: false,
            enable_thinking: thinking,
            variables: variables.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
            template: None,
        };
        render(template, &[user("x")], &options)
            .unwrap()
            .split('|')
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let fields = |f: [&str; 9]| f.map(str::to_owned).to_vec();
    assert_eq!(r(vec![], true), fields(["True", "", "", "", "", "", "<bos>", "<eos>", ""]));
    assert_eq!(r(vec![], false), fields(["False", "", "", "", "", "", "<bos>", "<eos>", ""]));
    // The key of the API sets four names that templates use for it.
    assert_eq!(
        r(vec![("preserve_reasoning", Json::Bool(true))], true),
        fields(["True", "True", "False", "False", "", "", "<bos>", "<eos>", ""])
    );
    // A variable of the caller wins over what is derived.
    assert_eq!(
        r(
            vec![("preserve_reasoning", Json::Bool(true)), ("clear_thinking", Json::Bool(true))],
            true
        ),
        fields(["True", "True", "True", "False", "", "", "<bos>", "<eos>", ""])
    );
    // The effort is also given under a second name, unless it is empty.
    assert_eq!(
        r(vec![("reasoning_effort", Json::String("low".into()))], true),
        fields(["True", "", "", "", "low", "low", "<bos>", "<eos>", ""])
    );
    assert_eq!(
        r(vec![("reasoning_effort", Json::String(String::new()))], true),
        fields(["True", "", "", "", "", "", "<bos>", "<eos>", ""])
    );
    assert_eq!(
        r(vec![("enable_thinking", Json::Bool(false))], true),
        fields(["False", "", "", "", "", "", "<bos>", "<eos>", ""])
    );
    // The tokens of the model cannot be replaced by the caller.
    assert_eq!(
        r(vec![("extra", Json::Int(5)), ("bos_token", Json::String("X".into()))], true),
        fields(["True", "", "", "", "", "", "<bos>", "<eos>", "5"])
    );
}

#[test]
fn offers_loop_variables_and_namespaces() {
    let template = "{% set ns = namespace(sum=0, last='') %}{% for m in messages %}{{ loop.index }}/{{ loop.index0 }}/{{ loop.length }}/{{ loop.revindex }}/{{ loop.first }}/{{ loop.last }}/{{ loop.previtem.role }}/{{ loop.nextitem.role }};{% set ns.sum = ns.sum + loop.index %}{% set ns.last = m.role %}{% endfor %}{{ ns.sum }}{{ ns.last }}";
    assert_eq!(
        render(template, &[user("a"), Message::new("assistant", "b")], &no_prompt()).unwrap(),
        "1/0/2/2/True/False//assistant;2/1/2/1/False/True/user/;3assistant"
    );
}

#[test]
fn defines_macros_with_default_arguments() {
    // A default is read from the template, not from the arguments before it.
    let template = "{% set d = 'D' %}{% macro m(a, b='B', c=d) %}{{ a }}{{ b }}{{ c }}{% endmacro %}{{ m('x') }}{{ m('x', 'y') }}{{ m('x', 'y', 'z') }}";
    assert_eq!(render(template, &[user("x")], &no_prompt()).unwrap(), "xBDxyDxyz");
}

#[test]
fn reads_the_conditions_of_a_template_like_llama_cpp() {
    let r = |t: &str| render(t, &[user("x")], &no_prompt()).unwrap();
    // `iterable` and `sequence` are true for strings, lists, mappings and undefined values.
    assert_eq!(
        r(
            "{{ 'a' is iterable }}{{ [] is iterable }}{{ messages[0] is iterable }}{{ nope is iterable }}{{ 1 is iterable }}{{ none is iterable }}"
        ),
        "TrueTrueTrueTrueFalseFalse"
    );
    assert_eq!(
        r(
            "{{ 'a' is sequence }}{{ nope is sequence }}{{ messages[0] is mapping }}{{ [] is mapping }}"
        ),
        "TrueTrueTrueFalse"
    );
    assert_eq!(
        r(
            "{{ true is true }}{{ 1 is true }}{{ false is false }}{{ none is false }}{{ none is none }}{{ nope is undefined }}{{ nope is defined }}"
        ),
        "TrueFalseTrueFalseTrueTrueFalse"
    );
    // `default` replaces undefined and none, and with `boolean` anything false.
    assert_eq!(
        r(
            "{{ nope | default('d') }}{{ none | default('d') }}{{ '' | default('d') }}{{ '' | default('d', true) }}{{ 0 | default('d', boolean=true) }}"
        ),
        "dddd"
    );
    // Out of range and unknown attributes are undefined, and undefined has attributes.
    assert_eq!(r("[{{ messages[5] }}][{{ messages[0].nope.deeper }}][{{ nope.a.b }}]"), "[][][]");
    assert_eq!(
        r(
            "{{ 'a,b,,c'.split(',') | length }}{{ 'a b'.split()[1] }}{{ 'a,b,c'.split(',', 1)[1] }}{{ 'a,b,c'.rsplit(',', 1)[0] }}"
        ),
        "4bb,ca,b"
    );
    assert_eq!(
        r("{{ 'abc'.startswith('ab') }}{{ 'abc'.endswith('bc') }}{{ 'abc'.endswith('x') }}"),
        "TrueTrueFalse"
    );
    assert_eq!(
        r(
            "{% for k, v in messages[0].items() %}{{ k }}={{ v }};{% endfor %}{{ messages[0].keys() }}{{ messages[0].get('role') }}{{ messages[0].get('x', 'd') }}"
        ),
        "role=user;content=x;rolecontentuserd"
    );
    assert_eq!(r("{% for k, v in messages[0] | items %}{{ k }};{% endfor %}"), "role;content;");
}

#[test]
fn takes_the_templates_of_the_model_file() {
    let template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<a>{% endif %}";
    let t = tiny().str("tokenizer.chat_template", template).load("chat").unwrap();
    assert!(t.has_chat_template());
    assert_eq!(t.render_chat(&[user("hi")], &[], &ChatOptions::default()).unwrap(), "<user>hi<a>");
    // The text still has the control tokens as text; encoding it with parse_special makes them tokens.
    let prompt = t.render_chat(&[user("hi")], &[], &no_prompt()).unwrap();
    assert_eq!(prompt, "<user>hi");

    let none = tiny_tokenizer("nochat");
    assert!(!none.has_chat_template());
    assert!(matches!(
        none.render_chat(&[user("hi")], &[], &ChatOptions::default()),
        Err(ChatError::NoTemplate)
    ));
}

#[test]
fn uses_the_template_for_tools_when_there_are_tools() {
    let t = tiny()
        .str("tokenizer.chat_template", "default")
        .str("tokenizer.chat_template.tool_use", "tools")
        .load("tooluse")
        .unwrap();
    let tool = Tool { name: "f".into(), description: String::new(), parameters: json("{}") };
    assert_eq!(t.render_chat(&[user("x")], &[], &ChatOptions::default()).unwrap(), "default");
    assert_eq!(
        t.render_chat(&[user("x")], std::slice::from_ref(&tool), &ChatOptions::default()).unwrap(),
        "tools"
    );
    let only_tools =
        tiny().str("tokenizer.chat_template.tool_use", "tools").load("onlytools").unwrap();
    assert_eq!(
        only_tools.render_chat(&[user("x")], &[], &ChatOptions::default()).unwrap(),
        "tools"
    );
}

#[test]
fn loads_a_model_whose_template_is_not_supported_and_fails_when_it_is_used() {
    let t = tiny().str("tokenizer.chat_template", "{{ x | wordwrap }}").load("badchat").unwrap();
    assert!(t.has_chat_template());
    let error = t.render_chat(&[user("x")], &[], &ChatOptions::default()).unwrap_err();
    assert!(
        matches!(&error, ChatError::Unsupported { what, .. } if what.contains("wordwrap")),
        "{error}"
    );
    // Text still works.
    assert_eq!(t.encode("hello", Default::default()), [HELLO]);
}

#[test]
fn gives_the_template_the_tokens_of_the_model_and_removes_them_where_the_tokenizer_adds_them() {
    let template =
        "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}{{ eos_token }}";
    let t = tiny()
        .u32("tokenizer.ggml.bos_token_id", IM_START)
        .str("tokenizer.chat_template", template)
        .load("tokens")
        .unwrap();
    // The tokenizer adds neither, so the text keeps both.
    assert_eq!(t.render_chat(&[user("x")], &[], &no_prompt()).unwrap(), "<|im_start|>x<|im_end|>");
    let t = tiny()
        .u32("tokenizer.ggml.bos_token_id", IM_START)
        .bool("tokenizer.ggml.add_bos_token", true)
        .bool("tokenizer.ggml.add_eos_token", true)
        .str("tokenizer.chat_template", template)
        .load("tokens2")
        .unwrap();
    // Encoding adds them, so the text must not have them as well.
    assert_eq!(t.render_chat(&[user("x")], &[], &no_prompt()).unwrap(), "x");
    // A model without a bos token gives the template an empty one.
    let t = tiny().str("tokenizer.chat_template", "[{{ bos_token }}]").load("nobos").unwrap();
    assert_eq!(t.render_chat(&[user("x")], &[], &no_prompt()).unwrap(), "[]");
}

/// What a template may use beyond what the templates of the first models did. The results are
/// llama.cpp's and Python's, which agree on all of these.
#[test]
fn runs_the_wider_dialect_as_llama_cpp_and_python_do() {
    let r = |t: &str| {
        render(t, &[user("x")], &no_prompt()).unwrap_or_else(|error| panic!("{t}: {error}"))
    };
    for (template, text) in [
        // Slices with any bounds and steps.
        (
            "{% set x = [1, 2, 3, 4, 5] %}{% set n = 1 %}{{ x[n:n + 2] }}|{{ x[::2] }}|{{ x[-2:] }}|\
             {{ x[3:0:-1] }}|{{ x[10:] }}|{{ x[:-10] }}|{{ x[-1:-3:-1] }}|{{ x[::-2] }}|{{ x[2::-1] }}|\
             {{ x[:2:-1] }}|{{ x[-9::-1] }}",
            "23|135|45|432|||54|531|321|54|",
        ),
        (
            "{{ 'abcdef'[1:4] }}|{{ 'abcdef'[::-1] }}|{{ 'äöü'[1:] }}|{{ 'äöü'[:-1] }}",
            "bcd|fedcba|öü|äö",
        ),
        // Operators.
        (
            "{{ 7 // 2 }}|{{ -7 // 2 }}|{{ 7 / 2 }}|{{ -7 % 3 }}|{{ 7 % -3 }}|{{ 7.5 % 2 }}",
            "3|-4|3.5|2|-2|1.5",
        ),
        ("{{ 1 < 2 < 3 }}{{ 3 > 2 > 5 }}{{ 1 == 1 == 2 }}", "TrueFalseFalse"),
        (
            "{% set a, b = 1, 2 %}{{ a < b }}{{ a > b }}{{ a <= a }}{{ b >= a }}{{ a != b }}{{ a == b }}\
             {{ a < b <= b != a }}{{ [a, 2] < [a, 3] }}{{ 'b' > 'a' ~ a }}",
            "TrueFalseTrueTrueTrueFalseTrueTrueTrue",
        ),
        (
            "{% set i = 1 %}{% set k = 'b' %}{% set m = {'a': 1, k: [2], 3: 4, 'a': 5} %}\
             {{ m[k][0] }}{{ m[3] }}{{ m[nope] }}{{ m | length }}{{ 'äöü'[i] }}{{ 'äöü'[-1] }}{{ 'a'[9] }}\
             {{ [i, 7][-i] }}{{ nope[i] }}{{ m | tojson if false else m | list }}{{ [1] in m }}{{ 3 in m }}",
            "243öü7ab3FalseTrue",
        ),
        ("{{ 'ab' * 2 }}|{{ 2 * 'ab' }}|{{ 'ab' * -1 }}|{{ [1] + [2, 3] }}", "abab|abab||123"),
        (
            "{{ 'a' ~ 1 ~ 2.5 ~ true }}|{{ 0.123456789 }}|{{ 'x' ~ [1, 'a'] }}",
            "a12.5True|0.123456789|x[1, 'a']",
        ),
        ("[{{ 'a' if false }}]", "[]"),
        // Blocks and loops.
        (
            "{% set x %}a{{ 1 }}{% endset %}[{{ x }}]{% set ns = namespace() %}{% set ns.y %}b{% endset %}{{ ns.y }}",
            "[a1]b",
        ),
        (
            "{% set x | upper | replace('A', 'c') %}ab{% endset %}{{ x }}\
             {% set ns = namespace() %}{% set ns.y | upper %}b{% endset %}{{ ns.y }}",
            "cBB",
        ),
        ("{% filter upper %}a{{ 'b' }}{% endfilter %}", "AB"),
        (
            "{% for i in range(5) %}{% if i == 1 %}{% continue %}{% endif %}\
             {% if i == 3 %}{% break %}{% endif %}{{ i }}{% endfor %}",
            "02",
        ),
        (
            "{% macro m(a, b=1) %}{{ a }}-{{ b }};{% endmacro %}{{ m(1, b=7) }}{{ m(a=1) }}{{ m(b=2, a=1) }}",
            "1-7;1-1;1-2;",
        ),
        // Functions.
        (
            "{{ range(3) | list }}|{{ range(1, 4) | list }}|{{ range(5, 0, -2) | list }}|{{ range(3, 1) | list }}",
            "012|123|531|",
        ),
        (
            "{{ range(-9000000000000000000, 9000000000000000000, 8000000000000000000) | join(' ') }}",
            "-9000000000000000000 -1000000000000000000 7000000000000000000",
        ),
        ("{{ dict(a=1, b=2) | tojson }}", r#"{"a": 1, "b": 2}"#),
        (
            "{{ ('{\"b\": [1, null], \"a\": 2}' | from_json) | tojson }}",
            r#"{"b": [1, null], "a": 2}"#,
        ),
        (
            "[{% for k, v in nope.items() %}{{ k }}{% endfor %}]{% for c in 'aäb' %}{{ loop.index }}/{{ loop.length }}{{ c }}{% endfor %}",
            "[]1/3a2/3ä3/3b",
        ),
        // Filters of lists.
        (
            "{{ [1, 2, 3] | map('string') | join('+') }}|{{ [{'a': 1}, {}] | map(attribute='a', default=7) | list }}",
            "1+2+3|17",
        ),
        (
            "{{ [1, 2, 3, 4] | select('odd') | list }}|{{ [1, 2, 3, 4] | reject('in', [1, 2]) | list }}|\
             {{ [{'r': 'u'}, {'r': 's'}] | selectattr('r', 'equalto', 's') | list | tojson }}|\
             {{ [{'r': 'u'}, {'r': none}] | rejectattr('r') | list | tojson }}",
            r#"13|34|[{"r": "s"}]|[{"r": null}]"#,
        ),
        (
            "{{ [3, 1, 2] | min }}{{ [3, 1] | max }}{{ [1, 2] | sum }}{{ [1, 2.5] | sum }}{{ [4, 5] | first }}{{ [4, 5] | last }}[{{ [] | first }}]",
            "1333.545[]",
        ),
        (
            "{% for k, v in {'b': 1, 'a': 2} | dictsort %}{{ k }}{{ v }}{% endfor %}|{{ [1, 2] | reverse | list }}",
            "a2b1|21",
        ),
        // Filters and methods of texts and numbers.
        (
            "{{ '12' | int }}{{ 'x' | int }}{{ 'x' | int(5) }}{{ '1.9' | int }}{{ 2.9 | int }}{{ '1.5' | float }}{{ true | int }}{{ 3 | float }}{{ -3 | abs }}",
            "1205121.513.03",
        ),
        (
            "{{ 'a b' | upper }}{{ 'ab cd' | title }}{{ 'aB C' | capitalize }}{{ 'ab'.upper() }}{{ 'a-b'.replace('-', '+') }}",
            "A BAb CdAb cABa+b",
        ),
        ("{{ '{} and {}'.format('a', 1.0) }}", "a and 1.0"),
        (
            "{{ 'a\nb\n\nc\n' | indent(2) }}|{{ 'a\nb' | indent(2, true) }}",
            "a\n  b\n\n  c\n|  a\n  b",
        ),
        (
            "{{ [1, 'a', \"b'\", none, true, 1.0, {'x': 1}] | string }}",
            r#"[1, 'a', "b'", None, True, 1.0, {'x': 1}]"#,
        ),
        (
            "{{ {'a': [1, {'b': 2}], 'c': {}, 'd': []} | tojson(indent=2) }}",
            "{\n  \"a\": [\n    1,\n    {\n      \"b\": 2\n    }\n  ],\n  \"c\": {},\n  \"d\": []\n}",
        ),
        (
            "{{ {'b': 'ä😀', 'a': 1} | tojson(ensure_ascii=true, sort_keys=true, separators=(',', ':')) }}",
            r#"{"a":1,"b":"\u00e4\ud83d\ude00"}"#,
        ),
        ("{{ 'ä\u{e000}\u{f8fc}' | tojson(ensure_ascii=true) }}", "\"\\u00e4\u{e000}\u{f8fc}\""),
        // Keys that are only methods of other values, and tests.
        (
            "{{ {'x': {'default': 3}}.x.default }}{{ {'format': 4}.format }}{{ {'first': 5}.first }}",
            "345",
        ),
        (
            "{{ 1 is integer }}{{ 1.0 is float }}{{ 2 is even }}{{ 9 is divisibleby 3 }}{{ 1 is number }}{{ 'a' is in ['a'] }}{{ 1 is eq 2 }}",
            "TrueTrueTrueTrueTrueTrueFalse",
        ),
    ] {
        assert_eq!(r(template), text, "{template}");
    }
}

#[test]
fn writes_a_float_with_all_its_digits_as_python_does() {
    let r = |t: &str| render(t, &[user("x")], &no_prompt()).unwrap();
    assert_eq!(
        r("{{ 1e-5 }}|{{ 0.0000001 }}|{{ 1e16 }}|{{ 0.1 + 0.2 }}"),
        "1e-05|1e-07|1e+16|0.30000000000000004"
    );
    // A number in an earlier tool call's arguments, as a template writes it.
    let call = ToolCall { id: None, name: "f".into(), arguments: json(r#"{"e": 1e-07}"#) };
    let message =
        Message { role: "assistant".into(), tool_calls: vec![call], ..Message::default() };
    let template = "{{ messages[0].tool_calls[0].function.arguments.e }}";
    assert_eq!(render(template, &[message], &no_prompt()).unwrap(), "1e-07");
}
