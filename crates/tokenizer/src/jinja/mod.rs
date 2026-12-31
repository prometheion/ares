//! The Jinja dialect of chat templates: what is supported, and how.
//!
//! Chat templates are written for Python's Jinja and run by llama.cpp's own
//! interpreter, which differs from both Python and MiniJinja in many small
//! ways: `{{ none }}` prints nothing, strings sort by their bytes. A prompt
//! that differs in one character is a different model input, so this module
//! does not run templates with the defaults of MiniJinja. MiniJinja parses and
//! runs them, in an environment that has only the filters, tests, functions and
//! methods named below, each written after llama.cpp's. Between the two,
//! [`translate`](mod@translate) refuses a template that uses anything else, and gives the operators
//! and the slices llama.cpp's meaning.
//!
//! What the dialect covers is what the chat templates of current models use: `if`,
//! `for` (with `break` and `continue`), `set` (also on a `namespace`, and as a block),
//! `macro`, `filter` blocks, the operators but `**`, slices, conditional expressions,
//! literals of lists and dictionaries, the `generation` blocks of Hugging Face's
//! templates (which mark an assistant's text and write nothing of their own, as
//! llama.cpp ignores them), and the names in [`FILTERS`], [`TESTS`], [`METHODS`] and
//! [`FUNCTIONS`]. llama.cpp's collection of templates is the test (`tests/collection.rs`).
//!
//! A template is not trusted: [`budget`] bounds what a rendering may cost.

mod budget;
mod clock;
mod functions;
mod list;
mod translate;
mod write;

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use minijinja::machinery::{CodeGenerator, Instructions, Token, Vm, make_string_output};
use minijinja::{AutoEscape, Environment, Error, UndefinedBehavior, Value};
use self_cell::self_cell;

pub(crate) use functions::is_space;
pub(crate) use list::{given_list, given_mapping};

thread_local! {
    static BREAK_CHAR: Cell<Option<char>> = const { Cell::new(None) };
}

/// Sets the break character for the duration of `f`: `startswith` and `endswith`
/// read text without it, while the text itself keeps it.
pub(crate) fn with_break_char<T>(ch: Option<char>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<char>);
    impl Drop for Restore {
        fn drop(&mut self) {
            BREAK_CHAR.with(|cell| cell.set(self.0));
        }
    }
    let previous = BREAK_CHAR.with(|cell| cell.replace(ch));
    let _restore = Restore(previous);
    f()
}

fn text_without_breaks(text: &str) -> Cow<'_, str> {
    match BREAK_CHAR.with(|cell| cell.get()) {
        Some(ch) if text.contains(ch) => Cow::Owned(text.chars().filter(|c| *c != ch).collect()),
        _ => Cow::Borrowed(text),
    }
}

/// The filters a template may use.
const FILTERS: &[&str] = &[
    "abs",
    "capitalize",
    "count",
    "default",
    "d",
    "dictsort",
    "first",
    "float",
    "from_json",
    "indent",
    "int",
    "items",
    "join",
    "last",
    "length",
    "list",
    "lower",
    "map",
    "max",
    "min",
    "reject",
    "rejectattr",
    "replace",
    "reverse",
    "safe",
    "select",
    "selectattr",
    "sort",
    "string",
    "sum",
    "title",
    "tojson",
    "trim",
    "unique",
    "upper",
];
/// The tests a template may use.
const TESTS: &[&str] = &[
    "boolean",
    "defined",
    "divisibleby",
    "eq",
    "equalto",
    "even",
    "false",
    "float",
    "in",
    "integer",
    "iterable",
    "mapping",
    "ne",
    "none",
    "number",
    "odd",
    "sameas",
    "sequence",
    "string",
    "true",
    "undefined",
];
/// The methods a template may call on a string or a mapping.
const METHODS: &[&str] = &[
    "capitalize",
    "endswith",
    "format",
    "get",
    "items",
    "keys",
    "lower",
    "lstrip",
    "replace",
    "rsplit",
    "rstrip",
    "split",
    "startswith",
    // Of a date, which no message has: a template may ask, and calling it fails.
    "strftime",
    "strip",
    "title",
    "upper",
    "values",
];
/// The functions a template may call besides its own macros.
const FUNCTIONS: &[&str] = &["dict", "namespace", "raise_exception", "range", "strftime_now"];

/// The parts of the grammar one tag may have. A chain of operators is as deep a tree as it is
/// long, and a tree is walked and dropped by calls inside calls.
const TOKENS_IN_A_TAG: usize = 4096;
/// The `elif` one template may have. Each is an `if` inside the one before it, and MiniJinja's
/// parser calls itself for each without a limit of its own.
const ELIFS: usize = 500;

/// The macros one template may have.
const MACROS: usize = 500;

/// Something in a template that this dialect does not support.
#[derive(Debug)]
pub(crate) struct Unsupported {
    pub(crate) what: String,
    pub(crate) line: u32,
}

/// Why a template was not compiled.
#[derive(Debug)]
pub(crate) enum Refused {
    /// It is not valid Jinja.
    Syntax(Error),
    /// The first thing in it that is outside the dialect.
    Unsupported(Unsupported),
}

self_cell!(
    /// A compiled template: its instructions, and the text they point into.
    pub(crate) struct Program {
        owner: String,
        #[covariant]
        dependent: Instructions,
    }
);

impl Program {
    /// Compiles a template.
    pub(crate) fn compile(source: &str) -> Result<Self, Refused> {
        let source = without_generation_blocks(source);
        Self::try_new(source, |source| {
            check_length(source)?;
            let tree = minijinja::machinery::parse(source, NAME, Default::default(), WHITESPACE)
                .map_err(Refused::Syntax)?;
            let tree = translate::translate(&tree).map_err(|problems| {
                Refused::Unsupported(problems.into_iter().next().expect("at least one problem"))
            })?;
            let mut generator = CodeGenerator::new(NAME, source);
            generator.compile_stmt(&tree);
            // The dialect has no blocks, which are the second thing this gives.
            Ok(generator.finish().0)
        })
    }

    /// Runs the template with the variables `root`.
    pub(crate) fn render(&self, root: Value) -> Result<String, Error> {
        self.render_within(budget::CONVERSATION, root)
    }

    fn render_within(&self, budget: budget::Budget, root: Value) -> Result<String, Error> {
        budget::start(budget);
        let mut text = String::new();
        let blocks = BTreeMap::new();
        Vm::new(&ENVIRONMENT).eval(
            self.borrow_dependent(),
            root,
            &blocks,
            &mut make_string_output(&mut text),
            AutoEscape::None,
        )?;
        Ok(text)
    }
}

/// The name errors give the template.
const NAME: &str = "chat";
const WHITESPACE: minijinja::machinery::WhitespaceConfig = minijinja::machinery::WhitespaceConfig {
    keep_trailing_newline: false,
    lstrip_blocks: true,
    trim_blocks: true,
};

/// Refuses a template that is too deep to parse: one with a tag of more than
/// [`TOKENS_IN_A_TAG`] parts, or with more than [`ELIFS`], and one with more than [`MACROS`]. What is not valid Jinja passes: the
/// parser says why.
fn check_length(source: &str) -> Result<(), Refused> {
    let (mut parts, mut elifs, mut macros) = (0, 0, 0);
    for token in minijinja::machinery::tokenize(source, false, Default::default(), WHITESPACE) {
        let Ok((token, span)) = token else { break };
        match token {
            Token::BlockStart | Token::VariableStart => parts = 0,
            Token::Ident("elif") => elifs += 1,
            Token::Ident("macro") => macros += 1,
            _ => parts += 1,
        }
        let what = if parts > TOKENS_IN_A_TAG {
            format!("a tag of more than {TOKENS_IN_A_TAG} parts")
        } else if elifs > ELIFS {
            format!("more than {ELIFS} branches with elif")
        } else if macros > MACROS {
            format!("more than {MACROS} macros")
        } else {
            continue;
        };
        return Err(Refused::Unsupported(Unsupported { what, line: u32::from(span.start_line) }));
    }
    Ok(())
}

/// The template with every `{% generation %}` and `{% endgeneration %}` of Hugging Face's
/// templates (which mark the text of an assistant for training, and which MiniJinja does not
/// know) turned into `{% if true %}` and `{% endif %}` with the same marks of white space
/// control: what is between them is written as it is, as llama.cpp's interpreter does.
fn without_generation_blocks(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("{%") {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        // A closing tag cannot overlap the opening one: `{%}` has none.
        let Some(end) = rest[2..].find("%}").map(|at| at + 2) else { break };
        let inner = &rest[2..end];
        let (left, body) = match inner.strip_prefix(['-', '+']) {
            Some(body) => (&inner[..1], body),
            None => ("", inner),
        };
        let (body, right) = match body.strip_suffix(['-', '+']) {
            Some(body) => (body, &inner[inner.len() - 1..]),
            None => (body, ""),
        };
        let statement = match body.trim() {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match statement {
            Some(statement) => {
                let _ = write!(out, "{{%{left} {statement} {right}%}}");
            }
            None => out.push_str(&rest[..end + 2]),
        }
        rest = &rest[end + 2..];
    }
    out.push_str(rest);
    out
}

/// The environment templates run in, the same for all of them.
static ENVIRONMENT: LazyLock<Environment<'static>> = LazyLock::new(|| {
    let mut env = Environment::empty();
    // llama.cpp lets an attribute of an undefined value be undefined again.
    env.set_undefined_behavior(UndefinedBehavior::Chainable);
    functions::register(&mut env);
    env
});

#[cfg(test)]
mod tests {
    use super::*;

    /// Renders with a fiftieth of the budget a conversation has, in a thread with the stack that
    /// one has, and gives the error.
    fn refused(source: String) -> String {
        let run = move || {
            let program = match Program::compile(&source) {
                Ok(program) => program,
                Err(Refused::Syntax(error)) => return error.to_string(),
                Err(Refused::Unsupported(found)) => return found.what,
            };
            let conversation = budget::CONVERSATION;
            let budget =
                budget::Budget { bytes: conversation.bytes / 50, steps: conversation.steps / 50 };
            match program.render_within(budget, Value::UNDEFINED) {
                Ok(text) => format!("rendered {} bytes", text.len()),
                Err(error) => error.to_string(),
            }
        };
        std::thread::Builder::new().stack_size(2 << 20).spawn(run).unwrap().join().unwrap()
    }

    /// A template comes with a model file, which nobody vouches for: whatever it does, a
    /// rendering ends soon and without taking the memory of the machine.
    #[test]
    fn a_hostile_template_ends_with_an_error() {
        let doubled = |statement: &str| statement.repeat(60);
        let text = "makes more text than one prompt may";
        let steps = "takes more steps than one prompt may";
        let either = "than one prompt may";
        let deep = "nested more than 200 levels deep";
        let inside = "a namespace inside a namespace";
        let key = "as the key of a mapping";
        // Two lists that are the same and hold a number 2^60 times, and two texts of 1 MiB that
        // differ at the end only.
        let lists = format!(
            "{{% set s = [1] %}}{{% set t = [1] %}}{}",
            doubled("{% set s = [s, s] %}{% set t = [t, t] %}")
        );
        let texts = "{% set s = '1' * 1048576 %}{% set t = s ~ '2' %}{% set s = s ~ '1' %}";
        // What a template does 3000 times 3000 times.
        let often = |body: &str| {
            format!(
                "{texts}{{% set r = range(3000) %}}{{% for a in r %}}{{% for b in r %}}{body}\
                 {{% endfor %}}{{% endfor %}}"
            )
        };
        let grown = |value: &str| {
            format!(
                "{{% set ns = namespace(x=1) %}}{{% for i in range(100000) %}}\
                 {{% set ns.x = {value} %}}{{% endfor %}}"
            )
        };
        let mut wrong = Vec::new();
        for (template, why) in [
            // Texts and lists that double.
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s = s ~ s %}")), text),
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s = s + s %}")), text),
            (format!("{{% set s = [1] %}}{}", doubled("{% set s = s + s %}")), text),
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s %}{{ s }}{{ s }}{% endset %}")), text),
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s = s.replace('a', s) %}")), text),
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s = [s, s] | join(s) %}")), text),
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s = '{}{}'.format(s, s) %}")), text),
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s = [s, s] | string %}")), text),
            (format!("{{% set s = 'ab' %}}{}", doubled("{% set s = [s, s] | tojson %}")), text),
            ("{{ 'ab' * 9999999999 }}".into(), text),
            ("{{ [1] * 9999999999 }}".into(), text),
            ("{{ 'a' | indent(9999999999) }}".into(), text),
            ("{{ [1] | tojson(indent=9999999999) }}".into(), text),
            ("{{ range(9999999999) }}".into(), text),
            ("{{ range(-9223372036854775807, 9223372036854775807) }}".into(), text),
            // A list that is itself twice, many levels deep: small, but endless to write.
            (format!("{{% set s = [1] %}}{}{{{{ s | tojson }}}}", doubled("{% set s = [s, s] %}")), steps),
            (format!("{{% set s = [1] %}}{}{{{{ s }}}}", doubled("{% set s = [s, s] %}")), steps),
            (format!("{{% set s = [1] %}}{}{{{{ s == s + [] }}}}", doubled("{% set s = [s, s] %}")), steps),
            (format!("{lists}{{{{ s == t }}}}"), steps),
            (format!("{lists}{{{{ s != t }}}}"), steps),
            (format!("{lists}{{{{ s < t }}}}"), steps),
            (format!("{lists}{{{{ s >= t }}}}"), steps),
            (format!("{lists}{{{{ s == t == true }}}}"), steps),
            (format!("{lists}{{{{ 1 < 2 < s < t }}}}"), steps),
            (format!("{lists}{{{{ s in [t] }}}}"), steps),
            (format!("{lists}{{{{ s is eq t }}}}"), steps),
            (format!("{lists}{{{{ {{'a': s}} == {{'a': t}} }}}}"), steps),
            (format!("{lists}{{{{ {{s: 1}} }}}}"), key),
            (format!("{lists}{{{{ dict([[s, 1]]) }}}}"), key),
            ("{{ {[1]: 1} }}".into(), key),
            ("{% set x = 1e308 * 10 %}{{ {x - x: 1} }}".into(), key),
            ("{{ dict([[100000000000000000000000000000, 1]]) }}".into(), key),
            // Long texts that are read again and again.
            (often("{% set x = s < t %}"), steps),
            (often("{% set x = s == t %}"), steps),
            (often("{% set x = s[1000000] %}"), steps),
            (often("{% set x = s[-1] %}"), steps),
            (often("{% set x = s | int %}"), steps),
            (often("{% set x = s | float %}"), steps),
            (often("{% set x = {'a': 1}[s] %}"), steps),
            (often("{% set x = {'a': 1}.get(s) %}"), steps),
            (often("{% set x = s in {'a': 1} %}"), steps),
            (often("{% set x = [{}] | map(attribute=s) %}"), steps),
            (often("{% set x = [s, t] | max %}"), steps),
            (often("{% set x = [s, t] | sort %}"), steps),
            (format!("{texts}{{{{ ([s, t] * 10000) | sort | length }}}}"), steps),
            (format!("{texts}{{{{ s.strip(s) }}}}"), steps),
            // Text that a loop writes, and loops in loops.
            (format!("{{% for i in range(1000000) %}}{}{{% endfor %}}", "raw text ".repeat(1000)), text),
            (
                "{% set r = range(100000) %}{% for a in r %}{% for b in r %}{% endfor %}{% endfor %}".into(),
                steps,
            ),
            (
                "{% set r = range(100000) %}{% for a in r %}{% for b in r if b < 0 %}{% endfor %}{% endfor %}".into(),
                either,
            ),
            // Macros that call themselves: twice each, and without end.
            (
                "{% macro m(n) %}{% if n > 0 %}{{ m(n - 1) }}{{ m(n - 1) }}{% endif %}{% endmacro %}{{ m(60) }}".into(),
                steps,
            ),
            ("{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}".into(), "recursion limit"),
            // A macro that pays for the defaults of its arguments, and macros without end.
            (
                format!(
                    "{{% macro m(a=[x{}]) %}}{{% endmacro %}}{{% set r = range(30000) %}}\
                     {{% for a in r %}}{{% for b in r %}}{{{{ m() }}}}{{% endfor %}}{{% endfor %}}",
                    ", x".repeat(1999)
                ),
                either,
            ),
            (
                "{% for i in range(2000) %}{% macro m() %}{{ i }}{% endmacro %}{% endfor %}".into(),
                text,
            ),
            ("{% macro m() %}{% endmacro %}".repeat(501), "more than 500 macros"),
            // Mappings and lists that stand in the template, made again and again.
            (
                format!(
                    "{{% set ns = namespace(l=[]) %}}{{% for i in range(1000) %}}\
                     {{% set ns.l = ns.l + [{{{}}}] %}}{{% endfor %}}",
                    (0..1000).map(|i| format!("'k{i}': i, ")).collect::<String>()
                ),
                text,
            ),
            (
                format!(
                    "{{% set ns = namespace(l=[]) %}}{{% for i in range(1000) %}}\
                     {{% set ns.l = ns.l + [[i{}]] %}}{{% endfor %}}",
                    ", i".repeat(1000)
                ),
                text,
            ),
            // Values that grow into each other, by every way there is to put one into another.
            (format!("{{% set s = 1 %}}{}", "{% set s = [s] %}".repeat(100_000)), deep),
            (format!("{{% set s = 1 %}}{}", "{% set s = {'a': s} %}".repeat(100_000)), deep),
            (grown("[ns.x]"), deep),
            (grown("{'x': ns.x}"), deep),
            (grown("[] + [ns.x]"), deep),
            (grown("dict(x=ns.x)"), deep),
            (grown("dict([['x', ns.x]])"), deep),
            (grown("[none] | map('default', ns.x) | list"), deep),
            (grown("[{}] | map(attribute='x', default=ns.x)"), deep),
            (grown("{'x': ns.x} | items"), deep),
            (grown("{'x': ns.x} | dictsort"), deep),
            (
                format!(
                    "{{% macro m(s) %}}{{{{ m({}s{}) }}}}{{% endmacro %}}{{{{ m(1) }}}}",
                    "[".repeat(40),
                    "]".repeat(40)
                ),
                deep,
            ),
            ("{% set ns = namespace() %}{% set ns.x = ns %}".into(), inside),
            ("{% set ns = namespace() %}{% set ns.x = [ns] %}".into(), inside),
            ("{% set ns = namespace() %}{% set a = namespace(x=ns) %}".into(), inside),
            (
                "{% set ns = namespace(x=1) %}{% for i in range(100000) %}\
                 {% set ns.x | default([ns.x], true) %}{% endset %}{% endfor %}"
                    .into(),
                deep,
            ),
            (
                "{% set ns = namespace() %}{% set ns.x | default(ns, true) %}{% endset %}".into(),
                inside,
            ),
            ("{% for i in [1] %}{% set x = [loop] %}{% endfor %}".into(), "'loop' inside a list"),
            (
                "{% set ns = namespace() %}{% for i in [ns] %}{% set ns.x = loop %}{% endfor %}"
                    .into(),
                "'loop' inside a list",
            ),
            // Expressions that are deep, or long enough to be, and branches.
            (
                format!("{{% if x %}}{}{{% endif %}}", "{% elif x %}".repeat(500)),
                "expressions nested more than",
            ),
            (format!("{{{{ 1{} }}}}", " - 1".repeat(1500)), "expressions nested more than"),
            (format!("{{{{ 1{} }}}}", " ~ 1".repeat(1_000_000)), "a tag of more than 4096 parts"),
            (format!("{{{{ {}1 }}}}", "not ".repeat(1_000_000)), "a tag of more than 4096 parts"),
            (format!("{{{{ x{} }}}}", ".a".repeat(1_000_000)), "a tag of more than 4096 parts"),
            (format!("{{{{ {}1{} }}}}", "[".repeat(2000), "]".repeat(2000)), "recursion"),
            (format!("{}{}", "{% if x %}".repeat(100_000), "{% endif %}".repeat(100_000)), "recursion"),
            (
                format!("{{% if x %}}{}{{% endif %}}", "{% elif x %}".repeat(100_000)),
                "more than 500 branches with elif",
            ),
        ] {
            let shown: String = template.chars().take(400).collect();
            let error = refused(template);
            if !error.contains(why) {
                wrong.push(format!("{shown}: {error}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
