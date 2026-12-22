//! The Jinja dialect of chat templates: what is supported, and how.
//!
//! Chat templates are written for Python's Jinja and run by llama.cpp's own
//! interpreter, which differs from both Python and MiniJinja in many small
//! ways: `{{ true }}` prints `True`, `{{ none }}` prints nothing, `|length` of a
//! string counts bytes. A prompt
//! that differs in one character is a different model input, so this module
//! does not run templates with the defaults of MiniJinja. It runs them in an
//! environment that has only the filters, tests, functions and methods defined
//! below, each written after llama.cpp's, and it refuses a template at load
//! time that uses anything else in a way that would run.
//!
//! What the supported dialect covers is what the chat templates of the Qwen3.5
//! family and of Qwen4 use: `if`, `for`, `set` (also on a `namespace`), `macro`,
//! string concatenation, comparisons, `and` `or` `not`, `in`, slices,
//! conditional expressions, dictionary literals, the `generation` blocks of
//! Hugging Face's templates (which mark an assistant's text and write nothing of
//! their own, as llama.cpp ignores them), and the names in [`FILTERS`],
//! [`TESTS`] and [`METHODS`].

use std::collections::HashSet;
use std::fmt::Write as _;

use minijinja::machinery::ast::{BinOpKind, CallArg, Expr, Stmt};
use minijinja::value::{Kwargs, Rest, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State, UndefinedBehavior, Value};

use crate::json::{float_json, float_repr, write_string};

/// The filters a template may use.
const FILTERS: &[&str] = &[
    "default", "items", "join", "length", "lower", "replace", "safe", "sort", "string", "tojson",
    "trim", "unique",
];
/// The tests a template may use.
const TESTS: &[&str] = &[
    "boolean",
    "defined",
    "false",
    "integer",
    "iterable",
    "mapping",
    "none",
    "sameas",
    "sequence",
    "string",
    "true",
    "undefined",
];
/// The methods a template may call on a string or a mapping.
const METHODS: &[&str] = &[
    "endswith",
    "get",
    "items",
    "keys",
    "lstrip",
    "rsplit",
    "rstrip",
    "split",
    "startswith",
    "strftime",
    "strip",
    "values",
];
/// The functions a template may call besides its own macros.
const FUNCTIONS: &[&str] = &["dict", "namespace", "raise_exception", "strftime_now"];
/// Names that llama.cpp resolves to a method of the value, so that
/// `schema.items` is the method and not the key `items`. A template that reads
/// one of them as a plain attribute would mean something else here.
const METHOD_NAMES_AS_ATTRIBUTES: &[&str] = &[
    "append",
    "capitalize",
    "default",
    "dictsort",
    "endswith",
    "first",
    "float",
    "format",
    "get",
    "indent",
    "int",
    "items",
    "join",
    "keys",
    "last",
    "length",
    "list",
    "lower",
    "lstrip",
    "map",
    "max",
    "min",
    "pop",
    "reject",
    "rejectattr",
    "replace",
    "reverse",
    "rsplit",
    "rstrip",
    "sameas",
    "safe",
    "select",
    "selectattr",
    "slice",
    "sort",
    "split",
    "startswith",
    "string",
    "strip",
    "title",
    "tojson",
    "unique",
    "upper",
    "values",
    "abs",
];
/// Variables that llama.cpp sets from the clock, which a template of ours does not get.
const CLOCK_VARIABLES: &[&str] = &["datetime", "date_string"];

/// Something in a template that this dialect does not support.
#[derive(Debug)]
pub(crate) struct Unsupported {
    pub(crate) what: String,
    pub(crate) line: u32,
}

/// Looks through the template for constructs outside the dialect and returns
/// the text to compile: the template with its `list[::-1]` rewritten to
/// `(list|reverse)`.
///
/// MiniJinja panics on a backwards slice of an empty list or string, and a panic
/// in the server's step loop is not an answer to a request. The `reverse` filter
/// below has the same result and no such case.
pub(crate) fn prepare(source: &str) -> Result<String, Vec<Unsupported>> {
    let source = &without_generation_blocks(source);
    let syntax = Default::default();
    let whitespace = minijinja::machinery::WhitespaceConfig {
        keep_trailing_newline: false,
        lstrip_blocks: true,
        trim_blocks: true,
    };
    let ast = match minijinja::machinery::parse(source, "template", syntax, whitespace) {
        Ok(ast) => ast,
        // A syntax error is found again, with a better message, when the
        // environment compiles the template.
        Err(_) => return Ok(source.to_owned()),
    };
    let mut check = Check {
        source,
        problems: Vec::new(),
        macros: HashSet::new(),
        namespaces: HashSet::new(),
        strftime_guarded: false,
        edits: Vec::new(),
    };
    check.collect_names(&ast);
    check.stmt(&ast);
    if !check.problems.is_empty() {
        return Err(check.problems);
    }
    let mut rewritten = source.to_owned();
    let mut edits = check.edits;
    edits.sort_by_key(|edit| std::cmp::Reverse((edit.start, edit.end)));
    for edit in edits {
        rewritten.replace_range(edit.start..edit.end, &edit.text);
    }
    Ok(rewritten)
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

/// A change to the text of a template.
struct Edit {
    start: usize,
    end: usize,
    text: String,
}

struct Check<'a> {
    source: &'a str,
    problems: Vec<Unsupported>,
    macros: HashSet<String>,
    /// Variables that hold a `namespace`, whose attributes are the ones assigned.
    namespaces: HashSet<String>,
    /// Inside the branch of `if strftime_now is defined`.
    strftime_guarded: bool,
    edits: Vec<Edit>,
}

/// Where the text of a chain of lookups (`a.b[0].c(d)[1:]`) begins. MiniJinja gives the first
/// step of a chain the span of the whole expression it starts from (a parenthesized one with
/// its `(`), and each later step a span that begins at the one step before it, so only the
/// innermost step of the chain knows where the chain starts.
fn chain_start(expr: &Expr) -> usize {
    let mut start = expr.span().start_offset as usize;
    let mut at = expr;
    loop {
        at = match at {
            Expr::GetAttr(step) => &step.expr,
            Expr::GetItem(step) => &step.expr,
            Expr::Slice(step) => &step.expr,
            Expr::Call(step) => &step.expr,
            _ => return start,
        };
        match at {
            Expr::GetAttr(step) => start = step.span().start_offset as usize,
            Expr::GetItem(step) => start = step.span().start_offset as usize,
            Expr::Slice(step) => start = step.span().start_offset as usize,
            Expr::Call(step) => start = step.span().start_offset as usize,
            _ => {}
        }
    }
}

/// Whether `expr` is the test `strftime_now is defined`.
fn is_strftime_defined(expr: &Expr) -> bool {
    match expr {
        Expr::Test(test) if test.name == "defined" => {
            matches!(&test.expr, Expr::Var(var) if var.id == "strftime_now")
        }
        _ => false,
    }
}

impl Check<'_> {
    fn flag(&mut self, what: impl Into<String>, span: minijinja::machinery::Span) {
        self.problems.push(Unsupported { what: what.into(), line: u32::from(span.start_line) });
    }

    /// The names the template defines as macros and as namespaces, wherever they are.
    fn collect_names(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Template(t) => t.children.iter().for_each(|s| self.collect_names(s)),
            Stmt::Macro(m) => {
                self.macros.insert(m.name.to_string());
                m.body.iter().for_each(|s| self.collect_names(s));
            }
            Stmt::ForLoop(f) => {
                f.body.iter().chain(&f.else_body).for_each(|s| self.collect_names(s))
            }
            Stmt::IfCond(i) => {
                i.true_body.iter().chain(&i.false_body).for_each(|s| self.collect_names(s))
            }
            Stmt::Set(set) => {
                if let (Expr::Var(var), Expr::Call(call)) = (&set.target, &set.expr)
                    && matches!(&call.expr, Expr::Var(f) if f.id == "namespace")
                {
                    self.namespaces.insert(var.id.to_string());
                }
            }
            _ => {}
        }
    }

    fn body(&mut self, body: &[Stmt]) {
        for stmt in body {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Template(t) => self.body(&t.children),
            Stmt::EmitRaw(_) => {}
            Stmt::EmitExpr(e) => self.expr(&e.expr),
            Stmt::ForLoop(f) => {
                if f.recursive {
                    self.flag("a recursive for loop", f.iter.span());
                }
                self.target(&f.target);
                self.expr(&f.iter);
                if let Some(filter) = &f.filter_expr {
                    self.expr(filter);
                }
                self.body(&f.body);
                self.body(&f.else_body);
            }
            Stmt::IfCond(i) => {
                let guard = is_strftime_defined(&i.expr);
                let saved = self.strftime_guarded;
                self.expr(&i.expr);
                self.strftime_guarded = saved || guard;
                self.body(&i.true_body);
                self.strftime_guarded = saved;
                self.body(&i.false_body);
                self.strftime_guarded = saved;
            }
            Stmt::Set(s) => {
                match &s.target {
                    Expr::GetAttr(attr) if matches!(attr.expr, Expr::Var(_)) => {}
                    target => self.target(target),
                }
                self.expr(&s.expr);
            }
            Stmt::Macro(m) => {
                for default in &m.defaults {
                    self.expr(default);
                }
                self.body(&m.body);
            }
            Stmt::SetBlock(s) => self.flag("a set block ({% set x %}...{% endset %})", s.span()),
            Stmt::WithBlock(w) => self.flag("a with block", w.span()),
            Stmt::AutoEscape(a) => self.flag("an autoescape block", a.span()),
            Stmt::FilterBlock(f) => self.flag("a filter block", f.span()),
            Stmt::CallBlock(c) => self.flag("a call block", c.span()),
            Stmt::Do(d) => self.flag("a do statement", d.span()),
            // Imports, includes, inheritance and loop controls exist only when
            // MiniJinja is built with the features for them; this crate does not.
            #[allow(unreachable_patterns)]
            _ => self.flag(
                "a statement of a kind that is not supported",
                minijinja::machinery::Span::default(),
            ),
        }
    }

    /// The target of a `for` or a `set`: a name, or names to unpack into.
    fn target(&mut self, target: &Expr) {
        match target {
            Expr::Var(_) => {}
            Expr::List(list) if list.items.iter().all(|i| matches!(i, Expr::Var(_))) => {}
            other => self.flag("an assignment to something other than names", other.span()),
        }
    }

    fn args(&mut self, args: &[CallArg]) {
        for arg in args {
            match arg {
                CallArg::Pos(e) | CallArg::Kwarg(_, e) => self.expr(e),
                CallArg::PosSplat(e) | CallArg::KwargSplat(e) => {
                    self.flag("an argument list with * or **", e.span())
                }
            }
        }
    }

    fn expr(&mut self, expr: &Expr) {
        let span = expr.span();
        match expr {
            Expr::Var(var) => {
                if CLOCK_VARIABLES.contains(&var.id) {
                    self.flag(format!("'{}', which depends on the clock", var.id), span);
                }
            }
            Expr::Const(_) => {}
            Expr::Slice(s) => {
                self.expr(&s.expr);
                let reversed = s.start.is_none()
                    && s.stop.is_none()
                    && s.step.as_ref().and_then(Expr::as_const) == Some(Value::from(-1));
                // Two edits that nest: a `(` where the expression the slice cuts begins, and
                // the slice's brackets turned into a filter and the closing `)`. Nested slices
                // (`xs[1:][::-1]`) put their `(` at the same place and their filters one after
                // the other.
                let call = if reversed {
                    Some("|reverse".to_owned())
                } else if s.step.is_none() && s.start.is_some() != s.stop.is_some() {
                    // A prefix or suffix (`list[1:]`, `text[:-1]`): a filter that collects the
                    // result into a list (or slices a string), since MiniJinja's slice is an
                    // iterable object that `is sequence`, `|length` and `tojson` do not take.
                    let bound = |e: Option<&Expr>| -> Option<i64> { e?.as_const()?.as_i64() };
                    let call = if let Some(start) = s.start.as_ref() {
                        bound(Some(start)).map(|n| format!("|slice_from({n})"))
                    } else {
                        bound(s.stop.as_ref()).map(|n| format!("|slice_to({n})"))
                    };
                    if call.is_none() {
                        self.flag(
                            "a slice other than list[1:], list[:-1] or list[::-1] with whole bounds",
                            span,
                        );
                    }
                    call
                } else {
                    self.flag("a slice other than list[1:], list[:-1] or list[::-1]", span);
                    None
                };
                if let Some(call) = call {
                    let start = chain_start(expr);
                    let end = span.end_offset as usize;
                    let open =
                        self.source.get(..end).and_then(|text| text.rfind('[')).unwrap_or(end);
                    self.edits.push(Edit { start, end: start, text: "(".to_owned() });
                    self.edits.push(Edit { start: open, end, text: format!("{call})") });
                }
            }
            Expr::UnaryOp(u) => self.expr(&u.expr),
            Expr::BinOp(b) => {
                if matches!(
                    b.op,
                    BinOpKind::Div | BinOpKind::FloorDiv | BinOpKind::Rem | BinOpKind::Pow
                ) {
                    self.flag("an arithmetic operator other than + - *", span);
                }
                self.expr(&b.left);
                self.expr(&b.right);
            }
            Expr::Compare(c) => {
                if c.ops.len() > 1 {
                    self.flag("a chained comparison (a < b < c)", span);
                }
                self.expr(&c.expr);
                for op in &c.ops {
                    self.expr(&op.expr);
                }
            }
            Expr::IfExpr(i) => {
                let guard = is_strftime_defined(&i.test_expr);
                let saved = self.strftime_guarded;
                self.expr(&i.test_expr);
                self.strftime_guarded = saved || guard;
                self.expr(&i.true_expr);
                self.strftime_guarded = saved;
                match &i.false_expr {
                    Some(e) => self.expr(e),
                    None => self.flag("a conditional expression without else", span),
                }
                self.strftime_guarded = saved;
            }
            Expr::Filter(f) => {
                if !FILTERS.contains(&f.name) {
                    self.flag(format!("the filter '{}'", f.name), span);
                }
                if let Some(e) = &f.expr {
                    self.expr(e);
                }
                self.args(&f.args);
            }
            Expr::Test(t) => {
                if !TESTS.contains(&t.name) {
                    self.flag(format!("the test '{}'", t.name), span);
                }
                self.expr(&t.expr);
                self.args(&t.args);
            }
            Expr::GetAttr(a) => {
                // The `loop` object and a namespace have no methods in llama.cpp, so
                // `loop.first` and `ns.last` are the attributes.
                let plain = matches!(&a.expr, Expr::Var(v) if v.id == "loop" || self.namespaces.contains(v.id));
                if !plain && METHOD_NAMES_AS_ATTRIBUTES.contains(&a.name) {
                    self.flag(
                        format!(
                            "reading '.{}' without calling it, which llama.cpp reads as a method",
                            a.name
                        ),
                        span,
                    );
                }
                self.expr(&a.expr);
            }
            Expr::GetItem(g) => {
                self.expr(&g.expr);
                self.expr(&g.subscript_expr);
            }
            Expr::Call(c) => {
                match &c.expr {
                    Expr::Var(f) => {
                        if !FUNCTIONS.contains(&f.id) && !self.macros.contains(f.id) {
                            self.flag(format!("the function '{}'", f.id), span);
                        }
                        // llama.cpp binds the arguments of a call by name and by
                        // place in a way of its own when both are mixed.
                        if self.macros.contains(f.id)
                            && c.args.iter().any(|a| matches!(a, CallArg::Kwarg(..)))
                        {
                            self.flag(
                                format!("keyword arguments in a call of the macro '{}'", f.id),
                                span,
                            );
                        }
                        if CLOCK_VARIABLES.contains(&f.id) {
                            self.flag(format!("'{}', which depends on the clock", f.id), span);
                        }
                        if f.id == "strftime_now" && !self.strftime_guarded {
                            self.flag(
                                "the function 'strftime_now' without an `if strftime_now is \
                                 defined` guard",
                                span,
                            );
                        }
                    }
                    Expr::GetAttr(method) => {
                        if !METHODS.contains(&method.name) {
                            self.flag(format!("the method '.{}()'", method.name), span);
                        }
                        self.expr(&method.expr);
                    }
                    other => self
                        .flag("a call of something other than a function or method", other.span()),
                }
                self.args(&c.args);
            }
            Expr::List(l) => l.items.iter().for_each(|i| self.expr(i)),
            Expr::Map(m) => m.keys.iter().chain(&m.values).for_each(|e| self.expr(e)),
        }
    }
}

/// The environment templates run in.
pub(crate) fn environment() -> Environment<'static> {
    let mut env = Environment::empty();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_keep_trailing_newline(false);
    // llama.cpp lets an attribute of an undefined value be undefined again.
    env.set_undefined_behavior(UndefinedBehavior::Chainable);
    env.set_formatter(format_value);
    env.set_unknown_method_callback(call_method);

    env.add_function("dict", make_dict);
    env.add_function("namespace", minijinja::functions::namespace);
    env.add_function("raise_exception", raise_exception);

    env.add_filter("default", default);
    env.add_filter("items", items);
    env.add_filter("length", length);
    env.add_filter("reverse", reverse);
    env.add_filter("slice_from", slice_from);
    env.add_filter("slice_to", slice_to);
    env.add_filter("safe", safe);
    env.add_filter("sort", sort);
    env.add_filter("string", string);
    env.add_filter("tojson", tojson);
    env.add_filter("trim", |value: Value| trim(&value));
    env.add_filter("replace", replace);
    env.add_filter("unique", unique);
    env.add_filter("join", join);
    env.add_filter("lower", lower);

    env.add_test("defined", |v: Value| !v.is_undefined());
    env.add_test("undefined", |v: Value| v.is_undefined());
    env.add_test("none", |v: Value| v.is_none());
    env.add_test("string", |v: Value| v.kind() == ValueKind::String);
    env.add_test("mapping", |v: Value| v.kind() == ValueKind::Map);
    // llama.cpp calls undefined values and mappings iterable and sequences too.
    env.add_test("iterable", is_sequence_like);
    env.add_test("sequence", is_sequence_like);
    env.add_test("boolean", |v: Value| v.kind() == ValueKind::Bool);
    env.add_test("integer", |v: Value| v.kind() == ValueKind::Number && v.is_integer());
    env.add_test("true", |v: Value| v.kind() == ValueKind::Bool && v.is_true());
    env.add_test("false", |v: Value| v.kind() == ValueKind::Bool && !v.is_true());
    // Primitives are copied by value in MiniJinja; sameas compares them by kind and value.
    env.add_test("sameas", |a: Value, b: Value| a.kind() == b.kind() && a == b);
    env
}

fn is_sequence_like(v: Value) -> bool {
    matches!(v.kind(), ValueKind::Map | ValueKind::Seq | ValueKind::String | ValueKind::Undefined)
}

/// `dict(mapping_or_pairs, key=value, ...)`: a mapping copied from the first argument
/// with the keyword arguments inserted, as llama.cpp's `dict` does.
fn make_dict(args: Rest<Value>) -> Result<Value, Error> {
    let mut positional: Vec<Value> = Vec::new();
    let mut pairs: Vec<(Value, Value)> = Vec::new();
    let mut kwargs: Vec<(String, Value)> = Vec::new();
    for arg in args.iter() {
        if arg.is_kwargs() {
            let kwargs_value = Kwargs::try_from(arg.clone())
                .map_err(|_| unsupported("dict with invalid keyword arguments".into()))?;
            for key in kwargs_value.args() {
                let value: Value = kwargs_value.peek(key)?;
                kwargs.push((key.to_owned(), value));
            }
        } else {
            positional.push(arg.clone());
        }
    }
    if positional.len() > 1 {
        return Err(unsupported("dict with more than one positional argument".into()));
    }
    if let Some(first) = positional.first() {
        match first.kind() {
            ValueKind::Map => {
                for key in first.try_iter()? {
                    let value = first.get_item(&key)?;
                    pairs.push((key, value));
                }
            }
            ValueKind::Seq => {
                for item in first.try_iter()? {
                    let pair: Vec<Value> = match item.kind() {
                        ValueKind::Seq => item.try_iter()?.collect(),
                        kind => {
                            return Err(unsupported(format!(
                                "dict with an iterable of tuples, not a {kind}"
                            )));
                        }
                    };
                    if pair.len() != 2 {
                        return Err(unsupported(
                            "dict with an iterable of tuples of two items".into(),
                        ));
                    }
                    pairs.push((pair[0].clone(), pair[1].clone()));
                }
            }
            ValueKind::Undefined => {}
            kind => {
                return Err(unsupported(format!("dict with a {kind} as its first argument")));
            }
        }
    }
    for (key, value) in kwargs {
        let key = Value::from(key);
        if let Some(existing) = pairs.iter_mut().find(|(k, _)| *k == key) {
            existing.1 = value;
        } else {
            pairs.push((key, value));
        }
    }
    Ok(Value::from_iter(pairs))
}

/// The error for something the dialect leaves out, found while the template runs.
fn unsupported(what: String) -> Error {
    Error::new(ErrorKind::InvalidOperation, format!("{what} is not supported"))
}

fn raise_exception(message: Value) -> Result<Value, Error> {
    match message.as_str() {
        Some(message) => {
            Err(Error::new(ErrorKind::InvalidOperation, format!("Jinja Exception: {message}")))
        }
        None => Err(unsupported("raise_exception with something other than a string".into())),
    }
}

/// How an expression `{{ ... }}` is written into the prompt: strings and
/// numbers as they are, booleans as Python writes them, a list as its items one
/// after the other; none, undefined and mappings write nothing.
fn format_value(out: &mut minijinja::Output, _state: &State, value: &Value) -> Result<(), Error> {
    fn write(out: &mut String, value: &Value) -> Result<(), Error> {
        match value.kind() {
            ValueKind::Undefined | ValueKind::None | ValueKind::Map => {}
            ValueKind::Bool => out.push_str(if value.is_true() { "True" } else { "False" }),
            ValueKind::Number => out.push_str(&number_text(value)?),
            ValueKind::String => out.push_str(value.as_str().unwrap_or_default()),
            ValueKind::Seq => {
                for item in value.try_iter()? {
                    write(out, &item)?;
                }
            }
            _ => return Err(unsupported(format!("writing a {} into the prompt", value.kind()))),
        }
        Ok(())
    }
    let mut text = String::new();
    write(&mut text, value)?;
    std::fmt::Write::write_str(out, &text).map_err(|_| Error::from(ErrorKind::WriteFailure))
}

/// A number as llama.cpp's `{{ n }}` writes it. Integers in decimal; floats with
/// six decimals and the trailing zeros cut, keeping one.
fn number_text(value: &Value) -> Result<String, Error> {
    if value.is_integer() {
        return Ok(value.to_string());
    }
    let f =
        f64::try_from(value.clone()).map_err(|_| unsupported("a number out of range".into()))?;
    let mut text = format!("{f:.6}");
    while text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.push('0');
    }
    Ok(text)
}

/// White space as Python's `str.isspace()` has it, which is what `strip` and `|trim` cut
/// (llama.cpp since 2026-11, ggml-org/llama.cpp `common/jinja/string.cpp`; before, it cut C's
/// `isspace` in the C locale, the ASCII white space only).
fn is_space(c: char) -> bool {
    matches!(
        u32::from(c),
        0x09..=0x0D
            | 0x1C..=0x20
            | 0x85
            | 0xA0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

fn strip_bytes(text: &str, left: bool, right: bool, chars: Option<&str>) -> Result<String, Error> {
    let matches = |c: char| match chars {
        Some(chars) => chars.contains(c),
        None => is_space(c),
    };
    let mut cut = text;
    if left {
        cut = cut.trim_start_matches(matches);
    }
    if right {
        cut = cut.trim_end_matches(matches);
    }
    Ok(cut.to_owned())
}

/// `|trim`. Other values than strings are turned into text first, the way
/// llama.cpp writes them in a template (a float with six decimals, cut).
fn trim(value: &Value) -> Result<Value, Error> {
    let text = match value.kind() {
        ValueKind::String | ValueKind::Undefined | ValueKind::Bool | ValueKind::None => {
            python_string(value)?
        }
        ValueKind::Number => number_text(value)?,
        kind => return Err(unsupported(format!("the filter trim on a {kind}"))),
    };
    strip_bytes(&text, true, true, None).map(Value::from)
}

/// `|replace(old, new, count)`: Python's `str.replace`.
fn replace(value: Value, args: Rest<Value>) -> Result<Value, Error> {
    if args.len() < 2 || args.len() > 3 {
        return Err(unsupported("replace takes an old and a new string".into()));
    }
    let text = match value.kind() {
        ValueKind::String
        | ValueKind::Undefined
        | ValueKind::Bool
        | ValueKind::None
        | ValueKind::Number => {
            if value.kind() == ValueKind::Number {
                number_text(&value)?
            } else {
                python_string(&value)?
            }
        }
        kind => return Err(unsupported(format!("the filter replace on a {kind}"))),
    };
    let old =
        args[0].as_str().ok_or_else(|| unsupported("replace takes string arguments".into()))?;
    let new =
        args[1].as_str().ok_or_else(|| unsupported("replace takes string arguments".into()))?;
    let count = match args.get(2) {
        None => None,
        Some(v) => Some(
            v.as_i64()
                .filter(|n| *n >= 0)
                .ok_or_else(|| unsupported("replace takes a count of zero or more".into()))?
                as usize,
        ),
    };
    if old.is_empty() {
        return Err(unsupported("replace with an empty old string".into()));
    }
    let out = match count {
        None => text.replace(old, new),
        Some(n) => text.replacen(old, new, n),
    };
    Ok(Value::from(out))
}

/// `|unique(case_sensitive=false)`: the items of a list without repeats, keeping the first of
/// each, comparing strings by case when `case_sensitive` is false. Values of different types
/// stay apart, as Python keeps `1`, `'1'` and `true`.
fn unique(value: Value, kwargs: Kwargs) -> Result<Vec<Value>, Error> {
    #[derive(PartialEq, Eq, Hash)]
    enum Key {
        None,
        Bool(bool),
        Number(String),
        String(String),
    }
    let case_sensitive =
        kwargs.get::<Option<Value>>("case_sensitive")?.is_some_and(|v| v.is_true());
    kwargs.assert_all_used()?;
    let items: Vec<Value> = match value.kind() {
        ValueKind::Seq | ValueKind::Iterable => value.try_iter()?.collect(),
        ValueKind::Undefined => Vec::new(),
        kind => return Err(unsupported(format!("the filter unique on a {kind}"))),
    };
    let key = |item: &Value| -> Result<Key, Error> {
        match item.kind() {
            ValueKind::String => {
                let s = item.as_str().unwrap_or_default();
                Ok(Key::String(if case_sensitive { s.to_owned() } else { s.to_lowercase() }))
            }
            ValueKind::Number => Ok(Key::Number(item.to_string())),
            ValueKind::Bool => Ok(Key::Bool(item.is_true())),
            ValueKind::None => Ok(Key::None),
            kind => Err(unsupported(format!("the filter unique on items of {kind}"))),
        }
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(key(&item)?) {
            out.push(item);
        }
    }
    Ok(out)
}

/// Text of a filter value as a Python string; lists and mappings are refused.
fn value_text(value: &Value) -> Result<String, Error> {
    match value.kind() {
        ValueKind::String => Ok(value.as_str().unwrap_or_default().to_owned()),
        ValueKind::Undefined => Ok(String::new()),
        ValueKind::None => Ok("None".into()),
        ValueKind::Bool => Ok(if value.is_true() { "True" } else { "False" }.into()),
        ValueKind::Number => number_text(value),
        kind => Err(unsupported(format!("turning a {kind} into a string"))),
    }
}

/// `|join(separator='')`.
fn join(value: Value, separator: Rest<Value>) -> Result<String, Error> {
    let separator = match separator.len() {
        0 => "",
        1 => separator[0]
            .as_str()
            .ok_or_else(|| unsupported("join takes a string separator".into()))?,
        _ => return Err(unsupported("join takes one separator".into())),
    };
    let items: Vec<Value> = match value.kind() {
        ValueKind::Seq | ValueKind::Iterable => value.try_iter()?.collect(),
        ValueKind::Undefined => Vec::new(),
        kind => return Err(unsupported(format!("the filter join on a {kind}"))),
    };
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(separator);
        }
        out.push_str(&value_text(item)?);
    }
    Ok(out)
}

/// `|lower`.
fn lower(value: Value) -> Result<String, Error> {
    Ok(value_text(&value)?.to_lowercase())
}

/// `str(value)` for the values llama.cpp writes the way Python does.
fn python_string(value: &Value) -> Result<String, Error> {
    match value.kind() {
        ValueKind::String => Ok(value.as_str().unwrap_or_default().to_owned()),
        ValueKind::Undefined => Ok(String::new()),
        ValueKind::None => Ok("None".into()),
        ValueKind::Bool => Ok(if value.is_true() { "True" } else { "False" }.into()),
        ValueKind::Number => {
            if value.is_integer() {
                Ok(value.to_string())
            } else {
                Ok(float_repr(
                    f64::try_from(value.clone())
                        .map_err(|_| unsupported("a number out of range".into()))?,
                ))
            }
        }
        kind => Err(unsupported(format!("turning a {kind} into a string"))),
    }
}

fn string(value: Value) -> Result<Value, Error> {
    python_string(&value).map(Value::from)
}

fn safe(value: Value) -> Result<Value, Error> {
    match value.kind() {
        ValueKind::String => Ok(value),
        _ => string(value),
    }
}

/// `|default(fallback, boolean=false)`: the fallback replaces an undefined or
/// none value, or with `boolean` any false one. llama.cpp has no `default` for
/// mappings.
fn default(
    value: Value,
    fallback: Value,
    boolean: Option<Value>,
    kwargs: Kwargs,
) -> Result<Value, Error> {
    let boolean: Option<Value> = boolean.or(kwargs.get("boolean")?);
    kwargs.assert_all_used()?;
    if value.kind() == ValueKind::Map {
        return Err(unsupported("the filter default on a mapping".into()));
    }
    let missing = if boolean.is_some_and(|b| b.is_true()) {
        !value.is_true()
    } else {
        value.is_undefined() || value.is_none()
    };
    Ok(if missing { fallback } else { value })
}

fn length(value: Value) -> Result<usize, Error> {
    match value.kind() {
        ValueKind::Undefined => Ok(0),
        // llama.cpp counts the bytes of a string.
        ValueKind::String => Ok(value.as_str().unwrap_or_default().len()),
        ValueKind::Seq | ValueKind::Iterable | ValueKind::Map => Ok(value.len().unwrap_or(0)),
        kind => Err(unsupported(format!("the filter length on a {kind}"))),
    }
}

/// The items of a list from the last to the first. Templates write this as
/// `list[::-1]`, which [`prepare`] turns into `list|reverse`.
fn reverse(value: Value) -> Result<Vec<Value>, Error> {
    match value.kind() {
        ValueKind::Seq => {
            let mut items: Vec<Value> = value.try_iter()?.collect();
            items.reverse();
            Ok(items)
        }
        ValueKind::Undefined => Ok(Vec::new()),
        kind => Err(unsupported(format!("[::-1] on a {kind}"))),
    }
}

/// The bound of a slice as an index into a sequence of `len` items, clamped as Python does.
fn slice_bound(bound: i64, len: usize) -> usize {
    if bound >= 0 {
        usize::try_from(bound).unwrap_or(usize::MAX).min(len)
    } else {
        len.saturating_sub(usize::try_from(bound.unsigned_abs()).unwrap_or(usize::MAX))
    }
}

/// `value[start:]`, as [`prepare`] rewrites it: a list for a sequence and the characters from
/// `start` on for a string.
fn slice_from(value: Value, start: i64) -> Result<Value, Error> {
    match value.kind() {
        ValueKind::String => {
            let chars: Vec<char> = value.as_str().unwrap_or_default().chars().collect();
            let at = slice_bound(start, chars.len());
            Ok(Value::from(chars[at..].iter().copied().collect::<String>()))
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = value.try_iter()?.collect();
            let at = slice_bound(start, items.len());
            Ok(Value::from(items[at..].to_vec()))
        }
        ValueKind::Undefined => Ok(Value::from(Vec::<Value>::new())),
        kind => Err(unsupported(format!("[:] on a {kind}"))),
    }
}

/// `value[:stop]`, as [`prepare`] rewrites it.
fn slice_to(value: Value, stop: i64) -> Result<Value, Error> {
    match value.kind() {
        ValueKind::String => {
            let chars: Vec<char> = value.as_str().unwrap_or_default().chars().collect();
            let at = slice_bound(stop, chars.len());
            Ok(Value::from(chars[..at].iter().copied().collect::<String>()))
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = value.try_iter()?.collect();
            let at = slice_bound(stop, items.len());
            Ok(Value::from(items[..at].to_vec()))
        }
        ValueKind::Undefined => Ok(Value::from(Vec::<Value>::new())),
        kind => Err(unsupported(format!("[:] on a {kind}"))),
    }
}

/// `|sort`, `|sort(reverse=true)`, `|sort(attribute='name')`: the items of a list in the order
/// of their values (or of the attribute of each), numbers by their value and strings by their
/// bytes, as llama.cpp compares them; items with equal keys keep their order (llama.cpp's
/// order of such items is not defined).
fn sort(value: Value, reverse: Option<Value>, kwargs: Kwargs) -> Result<Vec<Value>, Error> {
    let reverse = reverse.or(kwargs.get("reverse")?).is_some_and(|r| r.is_true());
    let attribute: Option<Value> = kwargs.get("attribute")?;
    let _case_sensitive: Option<Value> = kwargs.get("case_sensitive")?;
    kwargs.assert_all_used()?;
    let mut items: Vec<Value> = match value.kind() {
        // A list, or what `+` of two lists gives, which MiniJinja keeps as an iterable.
        ValueKind::Seq | ValueKind::Iterable => value.try_iter()?.collect(),
        ValueKind::Undefined => Vec::new(),
        kind => return Err(unsupported(format!("the filter sort on a {kind}"))),
    };
    let key = |item: &Value| -> Result<Value, Error> {
        match &attribute {
            Some(name) => item.get_item(name),
            None => Ok(item.clone()),
        }
    };
    let mut keyed = Vec::with_capacity(items.len());
    for item in items.drain(..) {
        let k = key(&item)?;
        let comparable = matches!(k.kind(), ValueKind::Number | ValueKind::String);
        if !comparable
            || keyed.first().is_some_and(|(first, _): &(Value, Value)| first.kind() != k.kind())
        {
            return Err(unsupported(format!(
                "the filter sort on items whose keys are not all numbers or all strings ({})",
                k.kind()
            )));
        }
        keyed.push((k, item));
    }
    keyed.sort_by(|(a, _), (b, _)| {
        let order = a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        if reverse { order.reverse() } else { order }
    });
    Ok(keyed.into_iter().map(|(_, item)| item).collect())
}

fn items(value: Value) -> Result<Vec<Value>, Error> {
    match value.kind() {
        ValueKind::Undefined | ValueKind::None => Ok(Vec::new()),
        ValueKind::Map => value
            .try_iter()?
            .map(|key| {
                let item = value.get_item(&key)?;
                Ok(Value::from(vec![key, item]))
            })
            .collect(),
        kind => Err(unsupported(format!("the filter items on a {kind}"))),
    }
}

fn tojson(value: Value, rest: Rest<Value>) -> Result<String, Error> {
    if !rest.is_empty() {
        return Err(unsupported("tojson with arguments".into()));
    }
    if value.is_undefined() {
        return Err(unsupported("the filter tojson on an undefined value".into()));
    }
    let mut out = String::new();
    json_text(&mut out, &value)?;
    Ok(out)
}

/// The value as `json.dumps` writes it with its defaults: ", " between items,
/// ": " between a key and its value, non-ASCII text as it is.
pub(crate) fn json_text(out: &mut String, value: &Value) -> Result<(), Error> {
    match value.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if value.is_integer() {
                let _ = write!(out, "{value}");
            } else {
                out.push_str(&float_json(
                    f64::try_from(value.clone())
                        .map_err(|_| unsupported("a number out of range".into()))?,
                ));
            }
        }
        ValueKind::String => write_string(out, value.as_str().unwrap_or_default()),
        ValueKind::Seq => {
            out.push('[');
            for (i, item) in value.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                json_text(out, &item)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, key) in value.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let Some(name) = key.as_str() else {
                    return Err(unsupported(
                        "a mapping with keys that are not strings in tojson".into(),
                    ));
                };
                write_string(out, name);
                out.push_str(": ");
                json_text(out, &value.get_item(&key)?)?;
            }
            out.push('}');
        }
        kind => return Err(unsupported(format!("tojson of a {kind}"))),
    }
    Ok(())
}

/// The methods of strings and mappings.
fn call_method(_state: &State, value: &Value, name: &str, args: &[Value]) -> Result<Value, Error> {
    if !METHODS.contains(&name) {
        return Err(Error::from(ErrorKind::UnknownMethod));
    }
    let kwargs = args.last().and_then(|v| Kwargs::try_from(v.clone()).ok());
    if kwargs.is_some() {
        return Err(unsupported(format!("keyword arguments to .{name}()")));
    }
    let text_arg = |i: usize| -> Result<Option<String>, Error> {
        match args.get(i) {
            None => Ok(None),
            Some(v) => v
                .as_str()
                .map(|s| Some(s.to_owned()))
                .ok_or_else(|| unsupported(format!(".{name}() takes strings"))),
        }
    };
    match (value.kind(), name) {
        (ValueKind::String, "strftime") => Err(unsupported("the method .strftime()".into())),
        (ValueKind::String, "startswith" | "endswith") => {
            let (Some(text), Some(affix), 1) = (value.as_str(), text_arg(0)?, args.len()) else {
                return Err(unsupported(format!(".{name}() takes one string")));
            };
            Ok(Value::from(if name == "startswith" {
                text.starts_with(&affix)
            } else {
                text.ends_with(&affix)
            }))
        }
        (ValueKind::String, "strip" | "lstrip" | "rstrip") => {
            if args.len() > 1 {
                return Err(unsupported(format!(".{name}() takes at most one argument")));
            }
            let text = value.as_str().unwrap_or_default();
            let chars = text_arg(0)?;
            strip_bytes(text, name != "rstrip", name != "lstrip", chars.as_deref()).map(Value::from)
        }
        (ValueKind::String, "split" | "rsplit") => {
            split(value.as_str().unwrap_or_default(), name == "rsplit", args)
        }
        (ValueKind::Map, "items") if args.is_empty() => items(value.clone()).map(Value::from),
        (ValueKind::Map, "keys") if args.is_empty() => {
            Ok(Value::from(value.try_iter()?.collect::<Vec<_>>()))
        }
        (ValueKind::Map, "values") if args.is_empty() => {
            let values: Result<Vec<_>, _> = value.try_iter()?.map(|k| value.get_item(&k)).collect();
            Ok(Value::from(values?))
        }
        (ValueKind::Map, "get") if (1..=2).contains(&args.len()) => {
            if args[0].kind() != ValueKind::String {
                return Err(unsupported(".get() takes a string key".into()));
            }
            let found = value.get_item(&args[0])?;
            Ok(if found.is_undefined() {
                args.get(1).cloned().unwrap_or(Value::from(()))
            } else {
                found
            })
        }
        _ => Err(unsupported(format!(
            "the method .{name}() on a {} or with these arguments",
            value.kind()
        ))),
    }
}

/// `str.split(delimiter, maxsplit)` as llama.cpp does it: the delimiter is a
/// string, a space by default, never a run of white space.
fn split(text: &str, from_right: bool, args: &[Value]) -> Result<Value, Error> {
    if args.len() > 2 {
        return Err(unsupported("split takes a delimiter and a limit".into()));
    }
    let delimiter = match args.first() {
        None => " ".to_owned(),
        Some(d) => d.as_str().ok_or_else(|| unsupported("split takes a string".into()))?.to_owned(),
    };
    if delimiter.is_empty() {
        return Err(unsupported("empty separator".into()));
    }
    let mut limit = match args.get(1) {
        None => -1,
        Some(n) => n.as_i64().ok_or_else(|| unsupported("split takes a number as limit".into()))?,
    };
    let mut parts = Vec::new();
    let mut rest = text;
    if from_right {
        while limit != 0 {
            let Some(at) = rest.rfind(&delimiter) else { break };
            parts.push(Value::from(rest[at + delimiter.len()..].to_owned()));
            rest = &rest[..at];
            limit -= 1;
        }
        parts.push(Value::from(rest.to_owned()));
        parts.reverse();
    } else {
        while limit != 0 {
            let Some(at) = rest.find(&delimiter) else { break };
            parts.push(Value::from(rest[..at].to_owned()));
            rest = &rest[at + delimiter.len()..];
            limit -= 1;
        }
        parts.push(Value::from(rest.to_owned()));
    }
    Ok(Value::from(parts))
}
