//! From the syntax tree of a template to the one that runs.
//!
//! One walk over the tree does two things. It refuses what is outside the dialect, by name and
//! line. And it builds the tree MiniJinja compiles, in which the operations whose meaning or
//! whose cost is not MiniJinja's are filters of this crate: `a * b` is `a|*(b)`, `xs[1:]` is
//! `xs|[:](1, none, none)`. A template cannot write these names itself.
//!
//! | In the template | In the tree that runs |
//! | --- | --- |
//! | `a + b + c`, `a ~ b ~ c` | one filter with every operand |
//! | `* / // %`, `in`, slices | a filter of the same name |
//! | `a < b` and its like, neither side written out | the filter `<` |
//! | `a < b < c` | `a\|a<b<c("<", b, "<", c)` |
//! | `[a, b]`, `{k: v}` | `a\|[,](b)`, `k\|{:}(v)`; one of constants is a constant |
//! | `a[b]`, `b` no text written out | `a\|[.](b)` |
//! | `for x in xs` | `for x in xs\|each(cost)`, which pays for the loop ([`super::budget`]) |
//! | a macro, and a long branch of an `if` inside a loop | with `cost\|pay` in front of its body |
//! | `set ns.x = v` | `set ns.x = v\|kept`, which keeps a namespace out of itself |
//! | `strftime_now(...)` | the function `strftime now` |

use std::collections::HashSet;

use minijinja::Value;
use minijinja::machinery::Span;
use minijinja::machinery::ast::{
    self, BinOpKind, CallArg, CompareOpKind, Expr, Spanned, Stmt, UnaryOpKind,
};

use super::list::{given_list, given_mapping};
use super::{FILTERS, FUNCTIONS, METHODS, TESTS, Unsupported, budget};

/// The names that llama.cpp resolves to a method of a mapping, so that `schema.items` is the
/// method and not the key `items`. A template that reads one of them as a plain attribute would
/// mean something else here.
const METHODS_OF_MAPPINGS: &[&str] =
    &["dictsort", "get", "items", "join", "keys", "length", "list", "string", "tojson", "values"];
/// Variables that some programs set from the clock and this one does not. A template may read
/// one if it looks first whether it is there, or sets it.
const CLOCK_VARIABLES: &[&str] = &["datetime", "date_string"];
/// The steps of the longest branch of an `if` that is paid for with the loop around it.
const LONG_BRANCH: usize = 24;
/// The steps of a pass of a loop, beside the body.
const PASS: usize = 4;
/// The steps of the call of a macro, beside the body.
const CALL: usize = 24;
/// The definition of a macro takes a place in a table that is copied where a macro defines
/// another, and what it takes along of the variables around it is kept until the rendering ends.
const DEFINITION: Cost = Cost { steps: 2000, bytes: 16 << 10 };
/// How deep expressions and statements may nest.
const NESTING: usize = 200;

/// The tree of a template, ready to compile, or everything in it that is outside the dialect.
pub(super) fn translate<'a>(tree: &Stmt<'a>) -> Result<Stmt<'a>, Vec<Unsupported>> {
    let mut translator = Translator::default();
    translator.collect_names(tree);
    let translated = translator.stmt(tree);
    if translator.problems.is_empty() { Ok(translated) } else { Err(translator.problems) }
}

#[derive(Default)]
struct Translator<'a> {
    problems: Vec<Unsupported>,
    macros: HashSet<&'a str>,
    /// Variables that hold a `namespace`, whose attributes are the ones assigned.
    namespaces: HashSet<&'a str>,
    /// The variables of [`CLOCK_VARIABLES`] that the template sets or tests.
    looked_for: HashSet<&'a str>,
    /// What was translated so far, which the cost of a loop's body is measured by.
    cost: Cost,
    /// How deep the walk is.
    depth: usize,
    /// Whether what is translated can run more than once.
    repeats: bool,
    /// Whether what is translated is the body of a loop that `break` can end: not inside the
    /// text a block inside of the loop collects.
    in_loop: bool,
}

/// An expression that is `value`.
fn constant<'a>(value: impl Into<Value>, span: Span) -> Expr<'a> {
    Expr::Const(Spanned::new(ast::Const { value: value.into() }, span))
}

/// `expr|name(args)`.
fn filter<'a>(name: &'a str, expr: Expr<'a>, args: Vec<Expr<'a>>, span: Span) -> Expr<'a> {
    let args = args.into_iter().map(CallArg::Pos).collect();
    Expr::Filter(Spanned::new(ast::Filter { name, expr: Some(expr), args }, span))
}

/// A list or a mapping written out: the filter `name` with its `parts`, or what `make` makes of
/// them where all are constants.
fn literal<'a>(
    name: &'a str,
    parts: Vec<Expr<'a>>,
    make: impl FnOnce(Vec<Value>) -> Value,
    span: Span,
) -> Expr<'a> {
    let constants = parts.iter().map(|part| match part {
        Expr::Const(c) => Some(c.value.clone()),
        _ => None,
    });
    if let Some(constants) = constants.collect() {
        return constant(make(constants), span);
    }
    let mut parts = parts.into_iter();
    let first = parts.next().unwrap_or_else(|| constant((), span));
    filter(name, first, parts.collect(), span)
}

/// Whether an expression gives a text, a number, a boolean or none, whatever it is made of.
fn is_simple(expr: &Expr) -> bool {
    match expr {
        Expr::Const(c) => c.value.as_object().is_none(),
        Expr::Test(_) | Expr::Compare(_) | Expr::UnaryOp(_) => true,
        Expr::Filter(f) => matches!(f.name, "in" | "==" | "~"),
        _ => false,
    }
}

/// What running a part of a template once takes at most, loops and calls of macros in it aside.
#[derive(Clone, Copy, Default)]
struct Cost {
    /// Its operations.
    steps: usize,
    /// The bytes it makes that no filter pays for: the text it writes that stands in the
    /// template, above all.
    bytes: usize,
}

impl Cost {
    fn since(self, before: Self) -> Self {
        Self { steps: self.steps - before.steps, bytes: self.bytes - before.bytes }
    }

    fn arguments<'a>(self, span: Span) -> Vec<Expr<'a>> {
        vec![constant(self.steps, span), constant(self.bytes, span)]
    }
}

/// The statement that pays for what is behind it.
fn pay<'a>(cost: Cost) -> Stmt<'a> {
    let span = Span::default();
    let expr = filter("pay", constant((), span), cost.arguments(span), span);
    Stmt::EmitExpr(Spanned::new(ast::EmitExpr { expr }, span))
}

impl<'a> Translator<'a> {
    fn flag(&mut self, what: impl Into<String>, span: Span) {
        self.problems.push(Unsupported { what: what.into(), line: u32::from(span.start_line) });
    }

    /// The names the template defines as macros and as namespaces, wherever they are.
    fn collect_names(&mut self, stmt: &Stmt<'a>) {
        // Statements nest no deeper than MiniJinja's parser lets them.
        let mut each = |body: &[Stmt<'a>]| body.iter().for_each(|s| self.collect_names(s));
        match stmt {
            Stmt::Template(t) => each(&t.children),
            Stmt::Macro(m) => {
                each(&m.body);
                self.macros.insert(m.name);
            }
            Stmt::ForLoop(f) => {
                each(&f.body);
                each(&f.else_body);
            }
            Stmt::IfCond(i) => {
                each(&i.true_body);
                each(&i.false_body);
                self.collect_tests(&i.expr);
            }
            Stmt::SetBlock(s) => {
                each(&s.body);
                self.collect_target(&s.target);
            }
            Stmt::FilterBlock(f) => each(&f.body),
            Stmt::Set(set) => {
                self.collect_target(&set.target);
                self.collect_tests(&set.expr);
                if let (Expr::Var(var), Expr::Call(call)) = (&set.target, &set.expr)
                    && matches!(&call.expr, Expr::Var(f) if f.id == "namespace")
                {
                    self.namespaces.insert(var.id);
                }
            }
            _ => {}
        }
    }

    fn collect_target(&mut self, target: &Expr<'a>) {
        if let Expr::Var(var) = target {
            self.looked_for.insert(var.id);
        }
    }

    /// The variables a condition asks `is defined` of.
    fn collect_tests(&mut self, expr: &Expr<'a>) {
        match expr {
            Expr::Test(test) if matches!(test.name, "defined" | "undefined") => {
                self.collect_target(&test.expr);
            }
            Expr::UnaryOp(u) => self.collect_tests(&u.expr),
            Expr::IfExpr(i) => self.collect_tests(&i.test_expr),
            Expr::BinOp(b) => {
                // The right side only: a long chain is deep on its left, and a condition that
                // is one needs no more.
                self.collect_tests(&b.right);
                if let Expr::Test(_) | Expr::UnaryOp(_) = &b.left {
                    self.collect_tests(&b.left);
                }
            }
            _ => {}
        }
    }

    /// Runs `walk` one level deeper, or gives `instead` where the template is nested too deeply.
    fn deeper<T>(&mut self, span: Span, instead: T, walk: impl FnOnce(&mut Self) -> T) -> T {
        if self.depth >= NESTING {
            // Once is enough: what is below is not looked at.
            self.flag(format!("expressions nested more than {NESTING} deep"), span);
            return instead;
        }
        self.depth += 1;
        let result = walk(self);
        self.depth -= 1;
        result
    }

    fn body(&mut self, body: &[Stmt<'a>]) -> Vec<Stmt<'a>> {
        body.iter().map(|stmt| self.stmt(stmt)).collect()
    }

    /// The body of a loop or a macro.
    fn repeated(&mut self, body: &[Stmt<'a>], in_loop: bool) -> Vec<Stmt<'a>> {
        let outside = (self.repeats, self.in_loop);
        (self.repeats, self.in_loop) = (true, in_loop);
        let body = self.body(body);
        (self.repeats, self.in_loop) = (outside.0, outside.1);
        body
    }

    /// A branch of an `if`. One that is long pays for itself where it runs, so that a loop is not
    /// charged for branches it does not take.
    fn branch(&mut self, body: &[Stmt<'a>]) -> Vec<Stmt<'a>> {
        let before = self.cost;
        let mut body = self.body(body);
        let cost = self.cost.since(before);
        if self.repeats && cost.steps + cost.bytes / 16 > LONG_BRANCH {
            body.insert(0, pay(cost));
            self.cost = before;
        }
        body
    }

    /// The body of a block whose text is collected.
    fn collected(&mut self, body: &[Stmt<'a>]) -> Vec<Stmt<'a>> {
        let outside = std::mem::replace(&mut self.in_loop, false);
        let body = self.body(body);
        self.in_loop = outside;
        body
    }

    fn stmt(&mut self, stmt: &Stmt<'a>) -> Stmt<'a> {
        let nothing = Stmt::EmitRaw(Spanned::new(ast::EmitRaw { raw: "" }, Span::default()));
        self.cost.steps += 1;
        self.deeper(span_of(stmt), nothing, |this| this.statement(stmt))
    }

    fn statement(&mut self, stmt: &Stmt<'a>) -> Stmt<'a> {
        let span = span_of(stmt);
        match stmt {
            Stmt::Template(t) => Stmt::Template(Spanned::new(
                ast::Template { children: self.body(&t.children) },
                span,
            )),
            Stmt::EmitRaw(raw) => {
                self.cost.bytes += raw.raw.len();
                Stmt::EmitRaw(Spanned::new(ast::EmitRaw { raw: raw.raw }, span))
            }
            Stmt::EmitExpr(e) => {
                Stmt::EmitExpr(Spanned::new(ast::EmitExpr { expr: self.expr(&e.expr) }, span))
            }
            Stmt::ForLoop(f) => {
                if f.recursive {
                    self.flag("a recursive for loop", f.iter.span());
                }
                let target = self.target(&f.target);
                let iter = self.expr(&f.iter);
                let before = self.cost;
                self.cost.steps += PASS;
                let filter_expr = f.filter_expr.as_ref().map(|filter| {
                    // MiniJinja collects the items that pass.
                    self.cost.bytes += 2 * budget::ITEM;
                    self.expr(filter)
                });
                let body = self.repeated(&f.body, true);
                let cost = self.cost.since(before).arguments(f.iter.span());
                Stmt::ForLoop(Spanned::new(
                    ast::ForLoop {
                        target,
                        iter: filter("each", iter, cost, f.iter.span()),
                        filter_expr,
                        recursive: false,
                        body,
                        else_body: self.body(&f.else_body),
                    },
                    span,
                ))
            }
            Stmt::IfCond(i) => Stmt::IfCond(Spanned::new(
                ast::IfCond {
                    expr: self.expr(&i.expr),
                    true_body: self.branch(&i.true_body),
                    false_body: self.branch(&i.false_body),
                },
                span,
            )),
            Stmt::Set(s) => {
                let expr = self.expr(&s.expr);
                let (target, expr) = match &s.target {
                    Expr::GetAttr(attr) if is_simple(&expr) => (self.namespace_target(attr), expr),
                    Expr::GetAttr(attr) => {
                        (self.namespace_target(attr), filter("kept", expr, vec![], s.expr.span()))
                    }
                    target => (self.target(target), expr),
                };
                Stmt::Set(Spanned::new(ast::Set { target, expr }, span))
            }
            Stmt::SetBlock(s) => {
                let target = match &s.target {
                    Expr::GetAttr(attr) => self.namespace_target(attr),
                    target => self.target(target),
                };
                let mut filters = s.filter.as_ref().map(|filter| self.expr(filter));
                if let (Expr::GetAttr(_), Some(last)) = (&target, filters.take()) {
                    filters = Some(filter("kept", last, vec![], span));
                }
                let body = self.collected(&s.body);
                Stmt::SetBlock(Spanned::new(ast::SetBlock { target, filter: filters, body }, span))
            }
            Stmt::FilterBlock(f) => {
                let filter = self.expr(&f.filter);
                let body = self.collected(&f.body);
                Stmt::FilterBlock(Spanned::new(ast::FilterBlock { filter, body }, span))
            }
            Stmt::Macro(m) => {
                self.cost.steps += DEFINITION.steps;
                self.cost.bytes += DEFINITION.bytes;
                let before = self.cost;
                let args = m.args.iter().map(|arg| self.target(arg)).collect();
                let defaults = m.defaults.iter().map(|default| self.expr(default)).collect();
                self.cost.steps += CALL;
                let mut body = self.repeated(&m.body, false);
                body.insert(0, pay(self.cost.since(before)));
                Stmt::Macro(Spanned::new(ast::Macro { name: m.name, args, defaults, body }, span))
            }
            Stmt::Break(_) if self.in_loop => Stmt::Break(Spanned::new(ast::Break, span)),
            Stmt::Continue(_) if self.in_loop => Stmt::Continue(Spanned::new(ast::Continue, span)),
            Stmt::Break(_) | Stmt::Continue(_) => {
                self.refuse("a break or continue that is not directly in a loop", span)
            }
            Stmt::WithBlock(_) => self.refuse("a with block", span),
            Stmt::AutoEscape(_) => self.refuse("an autoescape block", span),
            Stmt::CallBlock(_) => self.refuse("a call block", span),
            Stmt::Do(_) => self.refuse("a do statement", span),
            // Imports, includes and inheritance exist only when MiniJinja is built with the
            // features for them; this crate does not.
            #[allow(unreachable_patterns)]
            _ => self.refuse("a statement of a kind that is not supported", span),
        }
    }

    /// Flags a statement, and gives an empty one in its place.
    fn refuse(&mut self, what: &str, span: Span) -> Stmt<'a> {
        self.flag(what, span);
        Stmt::EmitRaw(Spanned::new(ast::EmitRaw { raw: "" }, span))
    }

    /// The target of a `for` or a `set`: a name, or names to unpack into.
    fn target(&mut self, target: &Expr<'a>) -> Expr<'a> {
        let name = |target: &Expr<'a>| match target {
            Expr::Var(var) => Some(Expr::Var(Spanned::new(ast::Var { id: var.id }, var.span()))),
            _ => None,
        };
        if let Some(name) = name(target) {
            return name;
        }
        if let Expr::List(list) = target
            && let Some(items) = list.items.iter().map(name).collect()
        {
            return Expr::List(Spanned::new(ast::List { items }, list.span()));
        }
        self.flag("an assignment to something other than names", target.span());
        constant((), target.span())
    }

    /// The target `ns.name`.
    fn namespace_target(&mut self, attr: &Spanned<ast::GetAttr<'a>>) -> Expr<'a> {
        let expr = self.target(&attr.expr);
        Expr::GetAttr(Spanned::new(ast::GetAttr { expr, name: attr.name }, attr.span()))
    }

    fn args(&mut self, args: &[CallArg<'a>]) -> Vec<CallArg<'a>> {
        args.iter()
            .map(|arg| match arg {
                CallArg::Pos(e) => CallArg::Pos(self.expr(e)),
                CallArg::Kwarg(name, e) => CallArg::Kwarg(name, self.expr(e)),
                CallArg::PosSplat(e) | CallArg::KwargSplat(e) => {
                    self.flag("an argument list with * or **", e.span());
                    CallArg::Pos(constant((), e.span()))
                }
            })
            .collect()
    }

    fn expr(&mut self, expr: &Expr<'a>) -> Expr<'a> {
        self.cost.steps += 1;
        self.deeper(expr.span(), constant((), expr.span()), |this| this.expression(expr))
    }

    fn expression(&mut self, expr: &Expr<'a>) -> Expr<'a> {
        let span = expr.span();
        match expr {
            Expr::Var(var) => {
                if CLOCK_VARIABLES.contains(&var.id) && !self.looked_for.contains(var.id) {
                    self.flag(format!("'{}', which depends on the clock", var.id), span);
                }
                Expr::Var(Spanned::new(ast::Var { id: var.id }, span))
            }
            Expr::Const(c) => constant(c.value.clone(), span),
            Expr::Slice(s) => {
                let bounds = [&s.start, &s.stop, &s.step]
                    .map(|bound| bound.as_ref().map_or(constant((), span), |b| self.expr(b)));
                let sliced = self.expr(&s.expr);
                filter("[:]", sliced, bounds.into(), span)
            }
            Expr::UnaryOp(u) => {
                let not = matches!(u.op, UnaryOpKind::Not);
                let op = if not { UnaryOpKind::Not } else { UnaryOpKind::Neg };
                Expr::UnaryOp(Spanned::new(ast::UnaryOp { op, expr: self.expr(&u.expr) }, span))
            }
            Expr::BinOp(b) if matches!(b.op, BinOpKind::Add | BinOpKind::Concat) => self.chain(b),
            Expr::BinOp(b) => {
                let (left, right) = (self.expr(&b.left), self.expr(&b.right));
                self.binary(b.op, left, right, span)
            }
            Expr::Compare(c) => self.compare(c),
            Expr::IfExpr(i) => Expr::IfExpr(Spanned::new(
                ast::IfExpr {
                    test_expr: self.expr(&i.test_expr),
                    true_expr: self.expr(&i.true_expr),
                    false_expr: i.false_expr.as_ref().map(|e| self.expr(e)),
                },
                span,
            )),
            Expr::Filter(f) => {
                if !FILTERS.contains(&f.name) {
                    self.flag(format!("the filter '{}'", f.name), span);
                }
                self.named_in_args(f.name, &f.args, span);
                let expr = f.expr.as_ref().map(|e| self.expr(e));
                let args = self.args(&f.args);
                Expr::Filter(Spanned::new(ast::Filter { name: f.name, expr, args }, span))
            }
            Expr::Test(t) => {
                if !TESTS.contains(&t.name) {
                    self.flag(format!("the test '{}'", t.name), span);
                }
                let expr = self.expr(&t.expr);
                let args = self.args(&t.args);
                Expr::Test(Spanned::new(ast::Test { name: t.name, expr, args }, span))
            }
            Expr::GetAttr(a) => {
                // The `loop` object and a namespace have no methods in llama.cpp, so
                // `loop.length` and `ns.items` are the attributes.
                let plain = matches!(&a.expr, Expr::Var(v) if v.id == "loop" || self.namespaces.contains(v.id));
                if !plain && METHODS_OF_MAPPINGS.contains(&a.name) {
                    self.flag(
                        format!(
                            "reading '.{}' without calling it, which llama.cpp reads as a method",
                            a.name
                        ),
                        span,
                    );
                }
                let expr = self.expr(&a.expr);
                Expr::GetAttr(Spanned::new(ast::GetAttr { expr, name: a.name }, span))
            }
            Expr::GetItem(g) => {
                let (expr, subscript_expr) = (self.expr(&g.expr), self.expr(&g.subscript_expr));
                if matches!(&subscript_expr, Expr::Const(c) if c.value.as_str().is_some()) {
                    Expr::GetItem(Spanned::new(ast::GetItem { expr, subscript_expr }, span))
                } else {
                    filter("[.]", expr, vec![subscript_expr], span)
                }
            }
            Expr::Call(c) => self.call(c),
            Expr::List(l) => {
                let items = l.items.iter().map(|item| self.expr(item)).collect();
                literal("[,]", items, given_list, span)
            }
            Expr::Map(m) => {
                let entries = m.keys.iter().zip(&m.values);
                let parts = entries.flat_map(|(k, v)| [self.expr(k), self.expr(v)]).collect();
                if m.keys.iter().any(|key| matches!(key, Expr::List(_) | Expr::Map(_))) {
                    self.flag("a list or a mapping as the key of a mapping", span);
                }
                let mapping = |parts: Vec<Value>| {
                    given_mapping(parts.as_chunks().0.iter().map(|[k, v]| (k.clone(), v.clone())))
                };
                literal("{:}", parts, mapping, span)
            }
        }
    }

    /// `a + b + c` or `a ~ b ~ c`, which is one filter with every operand: a prompt is put
    /// together from long chains of texts, and each is copied once.
    fn chain(&mut self, last: &Spanned<ast::BinOp<'a>>) -> Expr<'a> {
        let is_sum = |op| matches!(op, BinOpKind::Add);
        let name = if is_sum(last.op) { "+" } else { "~" };
        let (mut step, mut operands) = (last, vec![&last.right]);
        while let Expr::BinOp(before) = &step.left
            && matches!(before.op, BinOpKind::Add | BinOpKind::Concat)
            && is_sum(before.op) == is_sum(last.op)
        {
            operands.push(&before.right);
            step = before;
        }
        let first = self.expr(&step.left);
        let others = operands.into_iter().rev().map(|operand| self.expr(operand)).collect();
        filter(name, first, others, last.span())
    }

    /// The operators of two sides but `+` and `~`. Those that may have to look through long texts
    /// and lists are filters, which pay for it. A comparison with what the template spells out
    /// looks at no more than that.
    fn binary(&mut self, op: BinOpKind, left: Expr<'a>, right: Expr<'a>, span: Span) -> Expr<'a> {
        let short = matches!(left, Expr::Const(_)) || matches!(right, Expr::Const(_));
        let name = match op {
            BinOpKind::Mul => "*",
            BinOpKind::Div => "/",
            BinOpKind::FloorDiv => "//",
            BinOpKind::Rem => "%",
            BinOpKind::In => "in",
            BinOpKind::Eq if !short => "==",
            BinOpKind::Lt if !short => "<",
            BinOpKind::Lte if !short => "<=",
            BinOpKind::Gt if !short => ">",
            BinOpKind::Gte if !short => ">=",
            BinOpKind::Ne if !short => {
                let expr = filter("==", left, vec![right], span);
                let op = UnaryOpKind::Not;
                return Expr::UnaryOp(Spanned::new(ast::UnaryOp { op, expr }, span));
            }
            BinOpKind::Pow => {
                self.flag("the operator **", span);
                "*"
            }
            BinOpKind::ScAnd
            | BinOpKind::ScOr
            | BinOpKind::Add
            | BinOpKind::Concat
            | BinOpKind::Sub
            | BinOpKind::Eq
            | BinOpKind::Ne
            | BinOpKind::Lt
            | BinOpKind::Lte
            | BinOpKind::Gt
            | BinOpKind::Gte => {
                return Expr::BinOp(Spanned::new(ast::BinOp { op, left, right }, span));
            }
        };
        filter(name, left, vec![right], span)
    }

    /// `a < b == c`, more than one comparison. Unlike Python, it takes every value before it
    /// compares the first two, which shows only where one of them fails.
    fn compare(&mut self, compare: &Spanned<ast::Compare<'a>>) -> Expr<'a> {
        let span = compare.span();
        let first = self.expr(&compare.expr);
        let mut others = Vec::new();
        for step in &compare.ops {
            let operator = match step.op {
                CompareOpKind::Eq => "==",
                CompareOpKind::Ne => "!=",
                CompareOpKind::Lt => "<",
                CompareOpKind::Lte => "<=",
                CompareOpKind::Gt => ">",
                CompareOpKind::Gte => ">=",
                CompareOpKind::In | CompareOpKind::NotIn => {
                    self.flag("'in' in a chain of comparisons (a < b in c)", span);
                    "in"
                }
            };
            others.extend([constant(operator, span), self.expr(&step.expr)]);
        }
        filter("a<b<c", first, others, span)
    }

    /// The filter that `map` applies and the test that `select` and its like ask, which the
    /// template must name in place.
    fn named_in_args(&mut self, name: &str, args: &[CallArg<'a>], span: Span) {
        let (at, known, kind) = match name {
            "map" => (0, FILTERS, "filter"),
            "select" | "reject" => (0, TESTS, "test"),
            "selectattr" | "rejectattr" => (1, TESTS, "test"),
            _ => return,
        };
        if let Some(CallArg::Pos(arg)) = args.get(at) {
            match arg.as_const().as_ref().and_then(Value::as_str) {
                Some(given) if known.contains(&given) => {}
                Some(given) => self.flag(format!("the {kind} '{given}'"), span),
                None => {
                    self.flag(
                        format!("the filter '{name}' with a {kind} it does not spell out"),
                        span,
                    );
                }
            }
        }
    }

    fn call(&mut self, call: &Spanned<ast::Call<'a>>) -> Expr<'a> {
        let span = call.span();
        let args = self.args(&call.args);
        let called = |expr, args| Expr::Call(Spanned::new(ast::Call { expr, args }, span));
        match &call.expr {
            Expr::Var(f) => {
                if !FUNCTIONS.contains(&f.id) && !self.macros.contains(f.id) {
                    self.flag(format!("the function '{}'", f.id), span);
                }
                let mut id = f.id;
                if id == "strftime_now" && !self.macros.contains(id) {
                    id = "strftime now";
                }
                called(Expr::Var(Spanned::new(ast::Var { id }, f.span())), args)
            }
            Expr::GetAttr(method) => {
                if !METHODS.contains(&method.name) {
                    self.flag(format!("the method '.{}()'", method.name), span);
                }
                let expr = self.expr(&method.expr);
                let name = method.name;
                called(
                    Expr::GetAttr(Spanned::new(ast::GetAttr { expr, name }, method.span())),
                    args,
                )
            }
            other => {
                self.flag("a call of something other than a function or method", other.span());
                constant((), span)
            }
        }
    }
}

fn span_of(stmt: &Stmt) -> Span {
    match stmt {
        Stmt::Template(s) => s.span(),
        Stmt::EmitExpr(s) => s.span(),
        Stmt::EmitRaw(s) => s.span(),
        Stmt::ForLoop(s) => s.span(),
        Stmt::IfCond(s) => s.span(),
        Stmt::WithBlock(s) => s.span(),
        Stmt::Set(s) => s.span(),
        Stmt::SetBlock(s) => s.span(),
        Stmt::AutoEscape(s) => s.span(),
        Stmt::FilterBlock(s) => s.span(),
        Stmt::Macro(s) => s.span(),
        Stmt::CallBlock(s) => s.span(),
        Stmt::Continue(s) => s.span(),
        Stmt::Break(s) => s.span(),
        Stmt::Do(s) => s.span(),
        #[allow(unreachable_patterns)]
        _ => Span::default(),
    }
}
