//! Parses the text format back into a graph.

use super::attr::Attrs;
use super::cursor::{Cursor, ValueRef};
use super::error::{ParseError, ParseErrorKind, Position};
use super::lexer::{Token, tokenize};
use super::ops::decode;
use super::tensor_text::{parse_data, parse_type};
use crate::builder::GraphBuilder;
use crate::graph::Graph;
use crate::state::State;
use crate::tensor_type::{TensorType, types_match};
use crate::value::{GraphInputIndex, GraphOutputIndex, ValueId, ValueName};
use ptxc_core::HostTensor;
use std::collections::HashMap;

/// Parses graph IR text. Elided constants are taken from `elided`, matched
/// by type and content hash; pass an empty slice for text with none.
///
/// Every node goes through `GraphBuilder`, so its types are inferred and
/// must equal the types the text writes after `:`.
pub fn parse(text: &str, elided: &[HostTensor]) -> Result<Graph, ParseError> {
    let mut parser = Parser {
        cursor: Cursor::new(tokenize(text)?),
        builder: GraphBuilder::new(),
        values: HashMap::new(),
        elided,
    };
    parser.header()?;
    loop {
        if parser.cursor.eat_word("return") {
            return parser.finish();
        }
        parser.statement()?;
    }
}

/// An output as `return` writes it.
struct WrittenOutput {
    value: ValueId,
    /// The name it is given, if not its value's.
    rename: Option<ValueName>,
    /// The input it is kept as, and where the text says so.
    kept_in: Option<(GraphInputIndex, Position)>,
}

struct Parser<'a> {
    cursor: Cursor,
    builder: GraphBuilder,
    values: HashMap<ValueRef, ValueId>,
    elided: &'a [HostTensor],
}

impl Parser<'_> {
    /// `graph(%x: f32[2, 3], ...) {`
    fn header(&mut self) -> Result<(), ParseError> {
        if !self.cursor.eat_word("graph") {
            return Err(self.cursor.unexpected("`graph`"));
        }
        self.cursor.expect_punct('(', "`(`")?;
        if !self.cursor.eat_punct(')') {
            loop {
                let (reference, position) = self.cursor.value()?;
                self.cursor.expect_punct(':', "`:`")?;
                let input = self.builder.add_input(parse_type(&mut self.cursor)?);
                self.define(reference, position, input)?;
                if !self.cursor.eat_punct(',') {
                    break;
                }
            }
            self.cursor.expect_punct(')', "`,` or `)`")?;
        }
        self.cursor.expect_punct('{', "`{`")
    }

    /// `%a, %b = op<attrs> %x, %y : f32[2], f32[2]` or `%c = const f32[2] [1, 2]`.
    fn statement(&mut self) -> Result<(), ParseError> {
        let mut results = vec![self.cursor.value()?];
        while self.cursor.eat_punct(',') {
            results.push(self.cursor.value()?);
        }
        self.cursor.expect_punct('=', "`,` or `=`")?;
        let position = self.cursor.position();
        if self.cursor.eat_word("const") {
            return self.constant(results);
        }
        let name = self.cursor.word("an op name or `const`")?;
        let op = decode(&name, Attrs::parse(&mut self.cursor)?, position)?;
        let operands = self.operands()?;
        self.cursor.expect_punct(':', "`:` and the result types")?;
        let written = self.types()?;
        let outputs = self
            .builder
            .add_node(op, operands)
            .map_err(|error| ParseError::new(position, error.into()))?;
        self.lay_out_results(&outputs, written, position)?;
        for ((reference, at), output) in results.into_iter().zip(outputs) {
            self.define(reference, at, output)?;
        }
        Ok(())
    }

    fn constant(&mut self, results: Vec<(ValueRef, Position)>) -> Result<(), ParseError> {
        let [(reference, at)]: [_; 1] =
            results.try_into().map_err(|_| self.cursor.unexpected("one name for a constant"))?;
        let ty = parse_type(&mut self.cursor)?;
        let tensor = parse_data(&mut self.cursor, &ty, self.elided)?;
        let value = self.builder.add_constant(tensor);
        self.builder.set_layout(value, ty.layout());
        self.define(reference, at, value)
    }

    fn operands(&mut self) -> Result<Vec<ValueId>, ParseError> {
        let mut operands = Vec::new();
        if self.at_value() {
            loop {
                operands.push(self.lookup()?);
                if !self.cursor.eat_punct(',') {
                    break;
                }
            }
        }
        Ok(operands)
    }

    fn at_value(&self) -> bool {
        matches!(self.cursor.peek(), Some(Token::Value(_) | Token::QuotedValue(_)))
    }

    fn types(&mut self) -> Result<Vec<TensorType>, ParseError> {
        let mut types = vec![parse_type(&mut self.cursor)?];
        while self.cursor.eat_punct(',') {
            types.push(parse_type(&mut self.cursor)?);
        }
        Ok(types)
    }

    /// Checks each of a node's `outputs` has the element type and shape
    /// `written` gives it, and stores it in the layout written (D92).
    fn lay_out_results(
        &mut self,
        outputs: &[ValueId],
        written: Vec<TensorType>,
        position: Position,
    ) -> Result<(), ParseError> {
        let graph_types: Vec<TensorType> =
            outputs.iter().map(|&output| self.builder.value_type(output).clone()).collect();
        if types_match(&graph_types, &written) {
            for (&output, ty) in outputs.iter().zip(&written) {
                self.builder.set_layout(output, ty.layout());
            }
            Ok(())
        } else {
            Err(ParseError::new(
                position,
                ParseErrorKind::Results { inferred: graph_types, written },
            ))
        }
    }

    fn lookup(&mut self) -> Result<ValueId, ParseError> {
        let (reference, position) = self.cursor.value()?;
        self.values.get(&reference).copied().ok_or_else(|| {
            let (ValueRef::Named(name) | ValueRef::Unnamed(name)) = reference;
            ParseError::new(position, ParseErrorKind::UndefinedValue(name))
        })
    }

    fn define(
        &mut self,
        reference: ValueRef,
        position: Position,
        value: ValueId,
    ) -> Result<(), ParseError> {
        if let ValueRef::Named(name) = &reference {
            self.builder.set_name(value, ValueName::new(name.clone()));
        }
        if self.values.insert(reference.clone(), value).is_some() {
            let (ValueRef::Named(name) | ValueRef::Unnamed(name)) = reference;
            return Err(ParseError::new(position, ParseErrorKind::Redefined(name)));
        }
        Ok(())
    }

    /// `return %y, %z as %name, %c into %x }` and the end of the text.
    fn finish(mut self) -> Result<Graph, ParseError> {
        let position = self.cursor.position();
        let mut outputs = vec![self.output()?];
        while self.cursor.eat_punct(',') {
            outputs.push(self.output()?);
        }
        self.cursor.expect_punct('}', "`,` or `}`")?;
        if !self.cursor.at_end() {
            return Err(self.cursor.unexpected("the end of the text"));
        }
        let values = outputs.iter().map(|output| output.value).collect();
        let mut graph =
            self.builder.finish(values).map_err(|error| ParseError::new(position, error.into()))?;
        let indices: Vec<GraphOutputIndex> = graph.outputs.ids().collect();
        for (output, written) in indices.into_iter().zip(outputs) {
            if let Some(name) = written.rename {
                graph.output_names[output] = Some(name);
            }
            if let Some((input, at)) = written.kept_in {
                let kept = graph.keep(State { input, output });
                kept.map_err(|error| ParseError::new(at, error.into()))?;
            }
        }
        Ok(graph)
    }

    /// An output, `%y`, then ` as %name` if its name is not its value's,
    /// then ` into %x` if it is kept as input `%x`'s tensor.
    fn output(&mut self) -> Result<WrittenOutput, ParseError> {
        let value = self.lookup()?;
        let rename = if self.cursor.eat_word("as") { Some(self.new_name()?) } else { None };
        let kept_in = if self.cursor.eat_word("into") { Some(self.kept_input()?) } else { None };
        Ok(WrittenOutput { value, rename, kept_in })
    }

    /// The input `into` names, and where it is named.
    fn kept_input(&mut self) -> Result<(GraphInputIndex, Position), ParseError> {
        let position = self.cursor.position();
        let value = self.lookup()?;
        let input = self.builder.input_index(value);
        let not_an_input = || ParseError::new(position, ParseErrorKind::NotAnInput);
        input.map(|input| (input, position)).ok_or_else(not_an_input)
    }

    /// The name an output is given after `as`.
    fn new_name(&mut self) -> Result<ValueName, ParseError> {
        match self.cursor.value()? {
            (ValueRef::Named(name), _) => Ok(ValueName::new(name)),
            (ValueRef::Unnamed(_), position) => Err(ParseError::new(
                position,
                ParseErrorKind::Unexpected {
                    expected: "a name such as `%y`",
                    found: "a number".to_owned(),
                },
            )),
        }
    }
}
