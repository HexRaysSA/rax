//! Selection of straight-line, register-only 64-bit expressions for one
//! scalar operation or one iteration of a bounded HVX loop.
//! This is a compile-time builder. It never interprets a guest operand.
use super::*;
use std::cell::RefCell;

#[derive(Clone, Copy)]
pub(super) enum Value {
    Constant(u64),
    Register(VReg),
    Chunk(vectors::Span),
    ChunkIndex,
    Prefix,
    Result(usize),
}

impl From<u64> for Value {
    fn from(value: u64) -> Self {
        Self::Constant(value)
    }
}
impl From<VReg> for Value {
    fn from(reg: VReg) -> Self {
        Self::Register(reg)
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Binary(Binary),
    Compare(Condition),
    Select(Value),
    LeadingZeros,
    Indexed(vectors::Span),
    BinCell(vectors::Bins),
}

#[derive(Clone, Copy)]
struct Node {
    op: Operation,
    left: Value,
    right: Value,
}

#[derive(Default)]
pub(super) struct Expr(RefCell<Vec<Node>>);

impl Expr {
    fn push(&self, op: Operation, left: Value, right: Value) -> Value {
        let mut nodes = self.0.borrow_mut();
        let index = nodes.len();
        nodes.push(Node { op, left, right });
        Value::Result(index)
    }

    /// Integer arithmetic wraps modulo 2^64. Variable shift counts use
    /// the low six bits on both targets. Callers handle larger distances.
    pub(super) fn bin(&self, op: Binary, a: impl Into<Value>, b: impl Into<Value>) -> Value {
        self.push(Operation::Binary(op), a.into(), b.into())
    }

    pub(super) fn cmp(&self, cond: Condition, a: impl Into<Value>, b: impl Into<Value>) -> Value {
        self.push(Operation::Compare(cond), a.into(), b.into())
    }

    pub(super) fn select(&self, cond: Value, yes: impl Into<Value>, no: impl Into<Value>) -> Value {
        self.push(Operation::Select(cond), yes.into(), no.into())
    }

    /// Each indexed read stays within the immutable 16-cell input.
    pub(super) fn indexed(&self, span: vectors::Span, index: Value) -> Value {
        self.push(Operation::Indexed(span), index, 0.into())
    }

    pub(super) fn bin_cell(&self, bins: vectors::Bins, index: Value) -> Value {
        self.push(Operation::BinCell(bins), index, 0.into())
    }

    /// One ordered update inside the caller's input-cell loop. A new
    /// expression sees the result of the previous update, including when
    /// both contributions have exactly the same bin number.
    pub(super) fn emit_bin(
        self,
        c: &mut Compiler<'_, impl Host>,
        bins: vectors::Bins,
        index: Value,
        result: Value,
    ) -> Option<()> {
        let count = bins.register(0)?.cells();
        let cells = self.generate(c, [index, result].into_iter(), count, false)?;
        c.expression_input(A, result, &cells, count)?;
        c.expression_input(B, index, &cells, count)?;
        c.host.store_bin(bins);
        Some(())
    }

    pub(super) fn clz(&self, value: Value) -> Value {
        self.push(Operation::LeadingZeros, value, 0.into())
    }

    pub(super) fn bit(&self, value: Value, index: u32) -> Value {
        self.bin(And, self.bin(Shr, value, u64::from(index)), 1)
    }

    pub(super) fn negate(&self, value: Value) -> Value {
        self.bin(Sub, 0, value)
    }

    pub(super) fn emit(
        self,
        c: &mut Compiler<'_, impl Host>,
        outputs: &[(VReg, Value)],
        flags: Value,
    ) -> Option<()> {
        if outputs.is_empty()
            || outputs.len() > 2
            || (outputs.len() == 2 && outputs[0].0 == outputs[1].0)
        {
            return None;
        }
        let roots = outputs.iter().map(|&(_, value)| value).chain([flags]);
        let cells = self.generate(c, roots, 0, false)?;

        // A destination can alias a source or occupy an expression cell.
        // Capture every result before publishing either half of the operation.
        for (i, &(_, value)) in outputs.iter().enumerate() {
            c.expression_input(A, value, &cells, 0)?;
            c.host.store(SCRATCH + i, A);
        }
        if !matches!(flags, Value::Constant(0)) {
            c.expression_input(A, flags, &cells, 0)?;
            c.host.load(B, STICKY);
            c.host.binary(Or, W64);
            c.host.store(STICKY, A);
        }
        for (i, &(dst, _)) in outputs.iter().enumerate() {
            c.host.load(A, SCRATCH + i);
            c.write(dst, W64)?;
        }
        Some(())
    }

    /// Emit one loop over checked immutable inputs and fresh outputs.
    /// The expressions never modify the counter or the input spans.
    pub(super) fn emit_chunks(
        self,
        c: &mut Compiler<'_, impl Host>,
        outputs: &[(vectors::Span, Value)],
    ) -> Option<()> {
        self.emit_scan(c, outputs, None)
    }

    /// The optional prefix is the final population count of this chunk.
    /// Initialize once per operation, then pass it to the next iteration.
    pub(super) fn emit_scan(
        self,
        c: &mut Compiler<'_, impl Host>,
        outputs: &[(vectors::Span, Value)],
        prefix: Option<Value>,
    ) -> Option<()> {
        let count = outputs.first()?.0.cells();
        if prefix.is_some() {
            c.host.immediate(A, 0);
            c.host.store(SCRATCH, A);
        }
        let start = c.host.begin_chunks();
        let roots = outputs.iter().map(|&(_, value)| value).chain(prefix);
        let cells = self.generate(c, roots, count, prefix.is_some())?;
        for &(output, value) in outputs {
            c.expression_input(A, value, &cells, count)?;
            c.host.store_chunk(output.base(count)?, A);
        }
        if let Some(value) = prefix {
            c.expression_input(A, value, &cells, count)?;
            c.host.store(SCRATCH, A);
        }
        c.host.end_chunks(start, count)
    }

    /// Compute the roots and return the cell of every node that they need.
    pub(super) fn generate(
        self,
        c: &mut Compiler<'_, impl Host>,
        roots: impl Iterator<Item = Value>,
        count: usize,
        allow_prefix: bool,
    ) -> Option<Vec<Option<usize>>> {
        let nodes = self.0.into_inner();
        // Allocate only reachable expressions, immediately above the
        // highest live SMIR input. Future operations may reuse every cell.
        let mut live = vec![false; nodes.len()];
        let mark = |live: &mut [bool], value: Value| {
            match value {
                Value::Prefix if !allow_prefix => return None,
                Value::Result(i) => *live.get_mut(i)? = true,
                _ => {}
            }
            Some(())
        };
        for value in roots {
            mark(&mut live, value)?;
        }
        for (i, node) in nodes.iter().enumerate().rev() {
            if live[i] {
                mark(&mut live[..i], node.left)?;
                mark(&mut live[..i], node.right)?;
                if let Operation::Select(test) = node.op {
                    mark(&mut live[..i], test)?;
                }
            }
        }

        let mut cells = Vec::with_capacity(nodes.len());
        let mut next = c.first_temp + c.defined.len();
        for (node, used) in nodes.into_iter().zip(live) {
            if !used {
                cells.push(None);
                continue;
            }
            if next >= MAX_CELLS {
                return None;
            }
            c.expression_input(A, node.left, &cells, count)?;
            if !matches!(
                node.op,
                Operation::LeadingZeros | Operation::Indexed(_) | Operation::BinCell(_)
            ) {
                c.expression_input(B, node.right, &cells, count)?;
            }
            match node.op {
                Operation::LeadingZeros => c.host.count_zeros(true, W64),
                Operation::Indexed(span) => c.host.indexed_chunk(span.base(16)?),
                Operation::BinCell(bins) => c.host.load_bin(bins),
                Operation::Binary(op) => c.host.binary(op, W64),
                Operation::Compare(cond) => c.host.compare(cond, W64)?,
                Operation::Select(test) => {
                    c.expression_input(C, test, &cells, count)?;
                    c.host.select();
                }
            }
            c.host.store(next, A);
            cells.push(Some(next));
            next += 1;
        }
        c.high_water = c.high_water.max(next);

        Some(cells)
    }
}

impl<H: Host> Compiler<'_, H> {
    fn expression_input(
        &mut self,
        reg: Reg,
        value: Value,
        cells: &[Option<usize>],
        count: usize,
    ) -> Option<()> {
        match value {
            Value::Constant(bits) => self.host.immediate(reg, bits),
            Value::Register(src) => self.read(reg, src)?,
            Value::Chunk(span) => self.host.load_chunk(reg, span.base(count)?),
            Value::ChunkIndex if count != 0 => self.host.chunk_index(reg),
            Value::Prefix if count != 0 => self.host.load(reg, SCRATCH),
            Value::ChunkIndex | Value::Prefix => return None,
            Value::Result(index) => self.host.load(reg, (*cells.get(index)?)?),
        }
        Some(())
    }
}
