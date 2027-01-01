use crate::chip::Chip;
use crate::expr::{Constraint, Variable};
use crate::scpf;
use crate::starkom::proto::plonk::v15 as proto;
use crate::utils::{self, encode_cell, encode_scalar, encode_usize, padded_circuit_size};
use crate::witness::{Cell, CellOffset, Partitioner, Witness, WitnessView};
use anyhow::{Result, anyhow};
use primitive_types::H256;
use prost::Name;
use starkom_ff::{Field, Field256, PrimeField256};
use starkom_pcs::{self as pcs, hash::Hasher};
use starkom_poly::Polynomial;
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::{Arc, LazyLock};

pub mod solidity;

/// The default of [`CircuitOptions::blowup_log2`]: a blowup factor of 16, in logarithmic form.
///
/// Used with the underlying PCS to compute low-degree extensions.
pub const DEFAULT_BLOWUP_LOG2: usize = 4;

/// Default setting for [`pcs::Options::fold_rate`].
const DEFAULT_FRI_FOLD_RATE: usize = 1;

const COMMIT_INDEX_CIRCUIT: usize = 0;
const COMMIT_INDEX_WITNESS: usize = 1;
const COMMIT_INDEX_PERMUTATION_ARGUMENT: usize = 2;
const COMMIT_INDEX_QUOTIENT: usize = 3;
const NUM_COMMIT_INDICES: usize = 4;

// Domain separator tags used for various Fiat-Shamir challenges.

static DST_ALPHA: LazyLock<H256> =
    LazyLock::new(|| utils::make_dst(b"starkom/plonk/challenge/alpha"));

static DST_BETA: LazyLock<H256> =
    LazyLock::new(|| utils::make_dst(b"starkom/plonk/challenge/beta"));

static DST_GAMMA: LazyLock<H256> =
    LazyLock::new(|| utils::make_dst(b"starkom/plonk/challenge/gamma"));

static DST_DELTA: LazyLock<H256> =
    LazyLock::new(|| utils::make_dst(b"starkom/plonk/challenge/delta"));

static DST_PSI: LazyLock<H256> = LazyLock::new(|| utils::make_dst(b"starkom/plonk/challenge/psi"));

static DST_XI: LazyLock<H256> = LazyLock::new(|| utils::make_dst(b"starkom/plonk/challenge/xi"));

/// Builds the set of all rotations used in a circuit.
///
/// NOTE: we're always including 0 and +1 because we need to open xi and xi*omega regardless;
/// they're needed for the final algebraic check and for the shifted permutation argument,
/// respectively.
fn get_rotation_set<'a, F: Field>(
    gates: impl IntoIterator<Item = &'a Constraint<F>>,
) -> BTreeSet<isize> {
    gates
        .into_iter()
        .flat_map(|constraint| {
            constraint
                .get_free_variables()
                .iter()
                .map(Variable::rotation)
                .collect::<BTreeSet<isize>>()
                .into_iter()
        })
        .chain([0, 1])
        .collect::<BTreeSet<isize>>()
}

/// Calculates the degree bound of the PLONK quotient, typically much higher than the circuit's
/// general [degree bound](`Circuit::degree_bound`) `N` because the constraint equations involve
/// several polynomial multiplications, such as the gate selectors multiplied by the gate
/// constraints combined with the witness columns.
///
/// The algorithm uses the formula `(N - 1) * E`, where `E = max(max_gate_degree, 3)`. The rationale
/// behind it is:
///
/// * each column has degree less than or equal to `N - 1`;
/// * the grand gate constraint has degree less than or equal to
///   `(N - 1) * (1 + max_gate_degree)` (the selector contributes one factor, degree composition
///   with the constraint columns contributes `max_gate_degree` more);
/// * each helper authentication constraint of the permutation argument is the product of three
///   polynomials of degree less than `N` (the helper column, the numerator factor, and the
///   denominator factor) times the [circuit area selector](`Circuit::circuit_area_selector`) of
///   degree `N - num_rows`, for a total of `3 * (N - 1) + N - num_rows`; every circuit has at least
///   one row, so that never exceeds `4 * (N - 1)`, and covering it with the `(N - 1) * (1 + E)`
///   bound below requires `1 + E >= 4`, hence `E >= 3`;
/// * the anchor and public cell constraints have degree less than or equal to `2 * (N - 1)`, and
///   the recurrence constraint is linear in the committed columns even after being gated, so none
///   of them exceeds the above;
/// * the grand PLONK constraint therefore has degree less than or equal to `(N - 1) * (1 + E)`;
/// * dividing that by the zero polynomial (`x^N - 1`, degree-N) yields a quotient with degree
///   `(N - 1) * (1 + E) - N`;
/// * so the degree bound of the quotient is `(N - 1) * (1 + E) - N + 1`
/// * ... which simplifies to `(N - 1) * E`.
fn quotient_degree_bound<'a, F: Field>(
    degree_bound: usize,
    gate_constraints: impl IntoIterator<Item = &'a Constraint<F>>,
) -> usize {
    let max_gate_degree = gate_constraints
        .into_iter()
        .map(|constraint| constraint.get_degree())
        .max()
        .unwrap_or(0);
    (degree_bound - 1) * std::cmp::max(max_gate_degree, 3)
}

/// Calculates the degree bound of the polynomials used to mask the
/// [quotient split](`Circuit::split_quotient`).
fn mask_degree_bound<'a, F: Field>(
    security_bits: usize,
    blowup_log2: usize,
    grinding_bits: usize,
    gate_constraints: impl IntoIterator<Item = &'a Constraint<F>>,
) -> usize {
    get_rotation_set(gate_constraints).len()
        + pcs::num_queries(security_bits, blowup_log2, grinding_bits)
        + 1
}

/// Returns the number of witness randomizers of a circuit, i.e. the uniformly random polynomials
/// committed after the witness columns in the witness batch.
///
/// The witness batch is committed over the base field `F`, so every leaf of its Merkle tree holds
/// one element of `F` per polynomial, and the Merkle paths reveal the hashes of unopened leaves. A
/// blinded circuit needs ~256 bits of entropy in every leaf to make brute-forcing them infeasible,
/// so if it has fewer witness columns than the extension degree `T` of `G` over `F` (e.g. 4 for
/// Goldilocks^4, 1 when F and G coincide) it pads the batch with random polynomials up to `T`.
/// They take part in no constraint and the verifier ignores their openings.
fn num_witness_randomizers<G: Field256>(blinded: bool, num_columns: usize) -> usize {
    if blinded {
        G::EXTENSION_DEGREE.saturating_sub(num_columns)
    } else {
        0
    }
}

/// Builds a polynomial that vanishes on the padding area. Used to switch the permutation argument
/// off in the padding area while keeping it active in the circuit area, hence the name.
///
/// REQUIRES: `0 < num_rows <= degree_bound`. Note that the padding area may be empty, e.g. in an
/// unblinded circuit with a power-of-2 number of rows.
///
/// Note that this function computes the vanishing polynomial of the padding area rather than the
/// Lagrange indicator of the witness rows: the two constrain identically, but this one has degree
/// `N - num_rows` rather than `N - 1`.
///
/// Running time: O(N - num_rows), plus one field inversion.
///
/// Writing `R = num_rows`, `P = N - R`, and `w` for the `N`-th root of unity, the result is the
/// monic polynomial `Z(X) = (X - w^R) * (X - w^(R+1)) * ... * (X - w^(N-1))`.
///
/// The roots of `Z(w * X)` are those of `Z(X)` divided by `w`, that is `w^(R-1)` to `w^(N-2)`, so
/// `Z(X)` and `Z(wX)` share most linear factors. Precisely, we have:
///
/// ```text
/// (X - w^(N-1)) * Z(w * X) = w^P * (X - w^(R-1)) * Z(X)
/// ```
///
/// Matching the coefficients of `X^m` on both sides yields a recurrence on the coefficients `z_m`
/// of `Z(X)`, which we run from `z_P = 1` down to `z_0`:
///
/// ```text
/// z_{m-1} = z_m * (w^m - 1) / (w^m - w^(P+1))
/// ```
///
/// The denominators are never zero because `0 < m <= P < N`, so we invert all of them at once with
/// Montgomery batch inversion.
fn make_circuit_area_selector<F: Field>(num_rows: usize, degree_bound: usize) -> Polynomial<F> {
    let padding_size = degree_bound - num_rows;
    let omega = Polynomial::<F>::domain_element2(1, degree_bound);
    let mut powers = Vec::with_capacity(padding_size);
    let mut power = omega;
    for _ in 0..padding_size {
        powers.push(power);
        power *= omega;
    }
    let last_power = power;
    let mut inverses: Vec<F::BaseField> = powers.iter().map(|&power| power - last_power).collect();
    F::BaseField::invert_batch_vartime(inverses.as_mut_slice());
    let mut coefficients = vec![F::BaseField::ZERO; padding_size + 1];
    coefficients[padding_size] = F::BaseField::ONE;
    for i in (1..=padding_size).rev() {
        coefficients[i - 1] =
            coefficients[i] * (powers[i - 1] - F::BaseField::ONE) * inverses[i - 1];
    }
    Polynomial::with_coefficients(coefficients.into_iter().map(F::from).collect())
}

/// Evaluates the [Lagrange basis `L_0`](`Polynomial::lagrange0_2`) at a point, without
/// materializing the polynomial.
fn lagrange0<F: Field256>(x: F, n: usize) -> F {
    (x.pow_small(n) - F::ONE) * (F::from(n as u64) * (x - F::ONE)).invert_unwrap()
}

/// Derives the Fiat-Shamir challenge used to batch the public cell constraints of all columns in a
/// single constraint. See [`Circuit::build_public_cell_constraint`] for details.
///
/// NOTE: the claimed public values MUST be part of the transcript. The witness polynomials are
/// domain-shifted by the DEEP layer in the PCS before getting committed to any Merkle tree, so none
/// of the Merkle roots provided by the PCS are bound to the public inputs.
///
/// WARNING: `alpha` and `xi` must absorb this challenge, which binds them to the public inputs too.
/// Otherwise the prover could learn them first and then solve the grand constraint, which is linear
/// in every public value, for one of the public values. The challenges that precede this one don't
/// need it because the constraints they're used in don't involve the public values.
fn public_cell_challenge<F: Field, G: Field256, H: Hasher<G>>(
    transcript_hash: H256,
    public_inputs: &BTreeMap<Cell, F>,
) -> G {
    let mut transcript = Vec::with_capacity(public_inputs.len() * 2 + 2);
    transcript.push(transcript_hash);
    transcript.push(encode_usize(public_inputs.len()));
    for (cell, value) in public_inputs {
        transcript.push(encode_cell(*cell));
        transcript.push(encode_scalar(*value));
    }
    H::challenge(*DST_PSI, transcript.as_slice())
}

fn pcs_config_to_proto(config: &pcs::Requirements) -> proto::PcsConfig {
    proto::PcsConfig {
        degree_bound: config.degree_bound as u64,
        security_bits: config.security_bits as u32,
        blowup_log2: config.blowup_log2 as u32,
        grinding_bits: config.grinding_bits as u32,
    }
}

fn pcs_config_from_proto<F: Field>(proto: &proto::PcsConfig) -> Result<pcs::Requirements> {
    let config = pcs::Requirements {
        degree_bound: usize::try_from(proto.degree_bound)?,
        security_bits: proto.security_bits as usize,
        blowup_log2: proto.blowup_log2 as usize,
        grinding_bits: proto.grinding_bits as usize,
    };
    config.validate::<F>()?;
    Ok(config)
}

/// Circuit compilation options.
///
/// The FRI settings of the underlying PCS aren't part of a circuit, because they don't affect it:
/// every proof chooses its own (see [`ProofOptions`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitOptions {
    /// Converts all constraints to canonical form using [`Constraint::canonicalize`].
    ///
    /// When disabled, proving errors out rather than attempting canonicalization if there are
    /// negative exponents.
    ///
    /// Canonicalization is carried out inside [`CircuitBuilder::build`].
    ///
    /// WARNING: canonicalized constraints may be more permissive than their original form because a
    /// negative exponent requires the variable to be different from zero. Starkom does not allow
    /// proving with negative exponents, so enable this flag only if your circuit is correctly
    /// constrained even when those variables are zero.
    pub canonicalize_constraints: bool,

    /// The target security level in bits for the underlying PCS (see
    /// [`pcs::Options::security_bits`]). Together with [`blowup_log2`](`Self::blowup_log2`) and
    /// [`grinding_bits`](`Self::grinding_bits`) it determines the number of FRI queries (see
    /// [`pcs::num_queries`]).
    ///
    /// NOTE: when the [`blind`](`Self::blind`) flag is enabled every FRI query requires extra
    /// blinding rows, so a higher security level may increase the padded circuit size.
    pub security_bits: usize,

    /// Log2 of the blowup factor used to compute the low-degree extensions for the underlying PCS.
    pub blowup_log2: usize,

    /// The minimum number of proof-of-work bits that verifiers require from the proofs of the
    /// circuit (see [`pcs::Options::grinding_bits`]). It's also the default of the proofs, which
    /// can use more (see [`ProofOptions::grinding_bits`]). Must not exceed 256.
    ///
    /// Every grinding bit lowers the number of FRI queries, so the minimum determines the largest
    /// number of queries of a proof, and therefore the blinding of blinded circuits: their blinding
    /// rows and the masks of their quotient chunks are always sized for it, even in proofs with
    /// more grinding bits.
    ///
    /// NOTE: to grind more than a circuit requires, prove with that same circuit and pass the
    /// [`ProofOptions`] to [`Circuit::prove`]. A blinded circuit built with more grinding bits
    /// requires more, and sizes its blinding for fewer queries, so its proofs don't verify
    /// against this circuit even if the two have the same commitment.
    pub grinding_bits: usize,

    /// Indicates whether or not blinding must be added to the circuit. In other words, this flag
    /// toggles the zero-knowledge feature of Starkom.
    ///
    /// Blinding is disabled by default because it adds extra costs due to increasing the minimum
    /// padding area and adding several columns for randomization.
    pub blind: bool,
}

impl Default for CircuitOptions {
    fn default() -> Self {
        Self {
            canonicalize_constraints: false,
            security_bits: 128,
            blowup_log2: DEFAULT_BLOWUP_LOG2,
            grinding_bits: 0,
            blind: false,
        }
    }
}

/// The settings of the underlying PCS that every proof chooses on its own, independently of the
/// circuit.
///
/// Verifiers accept every proof that [satisfies](`pcs::Options::satisfies`) the
/// [requirements](`pcs::Requirements`) of the circuit.
#[derive(Debug, Clone)]
pub struct ProofOptions {
    /// Number of FRI folds per round, i.e. the base-2 logarithm of the folding arity (see
    /// [`pcs::Options::fold_rate`]). Must be greater than 0.
    pub fri_fold_rate: usize,

    /// Maximum number of FRI folding rounds (see [`pcs::Options::max_rounds`]). The polynomial left
    /// after the last round is sent in the clear, so 0 sends the whole DEEP quotient.
    ///
    /// This field must not exceed [`pcs::MAX_FRI_ROUNDS`], which stands for no limit.
    ///
    /// NOTE: specifying 0 does not impact zero-knowledge. If the circuit is
    /// [blinded](`CircuitOptions::blind`) it will be infeasible for an external observer to recover
    /// the original witness regardless of the number of FRI rounds. `max_fri_rounds` and
    /// [`fri_fold_rate`](`Self::fri_fold_rate`) only trade proof size for verification cost.
    pub max_fri_rounds: usize,

    /// Number of proof-of-work bits (see [`pcs::Options::grinding_bits`]). Must be at least the
    /// minimum required by the circuit in [`CircuitOptions::grinding_bits`], and must not exceed
    /// 256.
    ///
    /// Every grinding bit above the minimum lowers the number of FRI queries, and therefore the
    /// size of the proof, at the cost of a longer proof-of-work search.
    pub grinding_bits: usize,

    /// The [`pcs::Grinder`] that searches the proof-of-work nonce, e.g. one of the GPU grinders of
    /// `starkom-pcs`. It must compute the proof-of-work hash of the hash backend of the proof.
    ///
    /// If `None`, the proof grinds on a single CPU core using [`pcs::CpuGrinder`].
    ///
    /// Not used if [`grinding_bits`](`Self::grinding_bits`) is 0.
    pub grinder: Option<Arc<dyn pcs::Grinder>>,
}

pub trait CircuitView<F: Field, G: Field256<BaseField = F>> {
    /// Returns a reference to the [`CircuitBuilder`].
    fn builder(&self) -> &CircuitBuilder<F, G>;

    /// Returns a mutable reference to the [`CircuitBuilder`].
    fn builder_mut(&mut self) -> &mut CircuitBuilder<F, G>;

    /// Returns the number of columns included in the view.
    ///
    /// If this is the root view, that is the raw [`CircuitBuilder`] instance, the width is
    /// unbounded and `None` is returned.
    fn width(&self) -> Option<usize>;

    /// Returns the number of rows included in the view.
    ///
    /// If this is the root view, that is the raw [`CircuitBuilder`] instance, the height is
    /// unbounded and `None` is returned.
    fn height(&self) -> Option<usize>;

    /// Returns the row offset of the view (0 for the [`CircuitBuilder`] itself).
    ///
    /// This is always an absolute value even for transitive sub-views. It is not relative to
    /// the parent view.
    fn row_offset(&self) -> usize;

    /// Returns the column offset of the view (0 for the [`CircuitBuilder`] itself).
    ///
    /// This is always an absolute value even for transitive sub-views. It is not relative to
    /// the parent view.
    fn column_offset(&self) -> usize;

    /// Returns [`Self::row_offset()`] and [`Self::column_offset()`] as a [`Cell`].
    fn root_cell(&self) -> Cell {
        Cell::new(self.row_offset(), self.column_offset())
    }

    /// Creates a [`Cell`] relative to this view.
    ///
    /// For example, if this view is at row offset 3 and column offset 5, then `cell(6, 2)` will
    /// return the cell at row 9 and column 7.
    fn cell(&self, row_offset: impl CellOffset, column_offset: impl CellOffset) -> Cell {
        let row = self.row_offset() as isize + row_offset.into_offset();
        let column = self.column_offset() as isize + column_offset.into_offset();
        assert!(row >= 0);
        assert!(column >= 0);
        Cell::new(row as usize, column as usize)
    }

    /// Indicates whether the specified `cell` is contained in this view.
    ///
    /// Always true for the root [`CircuitBuilder`].
    fn contains_cell(&self, cell: Cell) -> bool {
        let row_offset = self.row_offset();
        let column_offset = self.column_offset();
        if cell.row() < row_offset || cell.column() < column_offset {
            return false;
        }
        if let Some(width) = self.width() {
            assert!(cell.column() < column_offset + width);
        }
        if let Some(height) = self.height() {
            assert!(cell.row() < row_offset + height);
        }
        true
    }

    /// Adds a gate to the circuit.
    ///
    /// NOTE: the function panics if the root cell of the gate lies outside the view. It is however
    /// not forbidden to refer to external cells from within the gate constraint by using rotations
    /// or overflowing column numbers. For example, it's okay to place a gate at row 0 and refer to
    /// `rvar(0, -1)`, or to place it at the rightmost column and refer to `var(1)`.
    fn add_gate(&mut self, row: usize, constraint: Constraint<F>) {
        let root_cell = self.cell(row, 0);
        assert!(self.contains_cell(root_cell));
        self.builder_mut().add_gate_internal(root_cell, constraint);
    }

    /// "Connects" two circuit [`Cell`]s, meaning they will be constrained to have the same value.
    fn connect(&mut self, cell1: Option<Cell>, cell2: Option<Cell>) {
        self.builder_mut().connect_internal(cell1, cell2);
    }

    /// Spawns a child `CircuitView` at the given coordinates.
    ///
    /// If `width` and/or `height` are specified they must not overflow the parent view. If they are
    /// not specified the child view will automatically extend to the full width and/or height of
    /// the parent view.
    ///
    /// The function will panic if the child view overflows the parent view.
    ///
    /// NOTE: the width and height of the root view are undefined because the [`CircuitBuilder`] is
    /// unbounded, so the `width` and `height` parameters MUST be specified when creating direct
    /// children of the [`CircuitBuilder`].
    fn sub(
        &mut self,
        row_offset: usize,
        column_offset: usize,
        width: Option<usize>,
        height: Option<usize>,
    ) -> impl CircuitView<F, G> {
        let width = width.unwrap_or(self.width().unwrap() - column_offset);
        let height = height.unwrap_or(self.height().unwrap() - row_offset);
        if let Some(parent_width) = self.width() {
            assert!(column_offset + width <= parent_width);
        }
        if let Some(parent_height) = self.height() {
            assert!(row_offset + height <= parent_height);
        }
        let row_offset = self.row_offset() + row_offset;
        let column_offset = self.column_offset() + column_offset;
        CircuitSectionBuilder::new(self.builder_mut(), row_offset, column_offset, width, height)
    }

    /// Spawns a child `CircuitView` at the given coordinates and runs the provided `callback` on
    /// it.
    ///
    /// `sub_fn` returns `self`, not the child view. The child view is only valid for the duration
    /// of the callback, while `self` is returned to make `sub_fn` chainable.
    ///
    /// See [`Self::sub`] for details about how the `width` and `height` parameters are treated.
    fn sub_fn(
        &mut self,
        row_offset: usize,
        column_offset: usize,
        width: Option<usize>,
        height: Option<usize>,
        callback: impl FnOnce(&mut CircuitSectionBuilder<F, G>),
    ) -> &mut Self {
        self.sub_fn_or(row_offset, column_offset, width, height, |view| {
            callback(view);
            Ok(())
        })
        .unwrap()
    }

    /// Like [`Self::sub_fn`] but the callback may return an error.
    fn sub_fn_or(
        &mut self,
        row_offset: usize,
        column_offset: usize,
        width: Option<usize>,
        height: Option<usize>,
        callback: impl FnOnce(&mut CircuitSectionBuilder<F, G>) -> Result<()>,
    ) -> Result<&mut Self> {
        let width = width.unwrap_or(self.width().unwrap() - column_offset);
        let height = height.unwrap_or(self.height().unwrap() - row_offset);
        if let Some(parent_width) = self.width() {
            assert!(column_offset + width <= parent_width);
        }
        if let Some(parent_height) = self.height() {
            assert!(row_offset + height <= parent_height);
        }
        let row_offset = self.row_offset() + row_offset;
        let column_offset = self.column_offset() + column_offset;
        callback(&mut CircuitSectionBuilder::new(
            self.builder_mut(),
            row_offset,
            column_offset,
            width,
            height,
        ))?;
        Ok(self)
    }

    /// Spawns a child `WitnessView` at the given coordinates and runs the provided `chip` on it.
    fn sub_chip<const I: usize, const O: usize>(
        &mut self,
        row_offset: usize,
        column_offset: usize,
        chip: &impl Chip<F, I, O>,
        inputs: [Option<Cell>; I],
    ) -> Result<[Option<Cell>; O]> {
        let chip_width = chip.width();
        let chip_height = chip.height();
        if let Some(parent_width) = self.width() {
            assert!(column_offset + chip_width <= parent_width);
        }
        if let Some(parent_height) = self.height() {
            assert!(row_offset + chip_height <= parent_height);
        }
        let row_offset = self.row_offset() + row_offset;
        let column_offset = self.column_offset() + column_offset;
        let mut child = CircuitSectionBuilder::new(
            self.builder_mut(),
            row_offset,
            column_offset,
            chip_width,
            chip_height,
        );
        chip.build(&mut child, inputs)
    }
}

#[derive(Debug)]
pub struct CircuitViewGenerator<'a, F: Field, G: Field256<BaseField = F>> {
    /// Reference to the [`CircuitBuilder`].
    builder: &'a mut CircuitBuilder<F, G>,

    /// Row offset where all sub-sections are rooted.
    row_offset: usize,

    /// Width of each sub-section.
    width: usize,

    /// Height of each sub-section.
    height: usize,

    /// Number of sub-sections to generate.
    count: usize,
}

impl<'a, F: Field, G: Field256<BaseField = F>> CircuitViewGenerator<'a, F, G> {
    pub fn get(&'a mut self, index: usize) -> CircuitSectionBuilder<'a, F, G> {
        assert!(index < self.count);
        CircuitSectionBuilder::new(
            self.builder,
            self.row_offset,
            self.width * index,
            self.width,
            self.height,
        )
    }
}

/// Describes an instance of a gate.
///
/// NOTE: this struct doesn't specify the row of the root cell where the gate was placed because
/// activating a gate at the correct rows is the gate selector's job. The column of the root cell,
/// on the other hand, is specified by [`Self::column_index`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GateInstance {
    /// Column of the root cell where the gate was placed.
    column_index: usize,

    /// Index of the gate selector polynomial within the [selector pool](`Circuit::selectors`).
    selector_index: usize,
}

/// Allows building PLONK [`Circuit`]s.
#[derive(Debug, Default, Clone)]
pub struct CircuitBuilder<F: Field, G: Field256<BaseField = F>> {
    /// Current number of rows in the circuit.
    num_rows: usize,

    /// Current number of columns in the circuit.
    num_columns: usize,

    /// The gates of the circuit, indexed by constraint.
    ///
    /// For every gate type (that is, for every unique gate constraint) this map associates the list
    /// of places where the gate has been instantiated. Such list is represented as an array of
    /// "root cells", each root cell being the reference cell for the gate instance: the row of the
    /// root cell corresponds to rotation 0 of all variables referenced by the gate, and the column
    /// corresponds to the column offset of the [`CircuitView`] used to instantiate the gate.
    ///
    /// NOTE: in order to minimize the number of different gate types stored in a circuit, the
    /// constraints stored in this map are _not_ [remapped](`Constraint::remap_variables`). This map
    /// basically keeps "raw gate types".
    gates: BTreeMap<Constraint<F>, Vec<Cell>>,

    /// Cell partitioning inferred from the connections made with [`Self::connect`].
    partitioner: Partitioner,

    /// List of cells that are revealed in the proofs.
    public_cells: BTreeSet<Cell>,

    _data: PhantomData<G>,
}

impl<F: Field, G: Field256<BaseField = F>> CircuitBuilder<F, G> {
    fn add_gate_internal(&mut self, mut root_cell: Cell, mut constraint: Constraint<F>) {
        {
            let min_column_index = constraint.get_min_column_index();
            root_cell = root_cell.remap(Cell::new(0, min_column_index));
            constraint = constraint.remap_variables(-(min_column_index as isize));
        }
        let row = root_cell.row();
        let column = root_cell.column();
        {
            self.num_rows = std::cmp::max(self.num_rows, row + 1);
            self.num_columns = std::cmp::max(self.num_columns, column + 1);
            for variable in constraint.get_free_variables() {
                let rotation = variable.rotation();
                self.num_rows = std::cmp::max(
                    self.num_rows,
                    if rotation < 0 {
                        assert!(rotation.unsigned_abs() <= row);
                        row - rotation.unsigned_abs()
                    } else {
                        row + rotation.unsigned_abs()
                    } + 1,
                );
                self.num_columns =
                    std::cmp::max(self.num_columns, column + variable.column_index() + 1);
            }
        }
        self.gates.entry(constraint).or_default().push(root_cell);
    }

    fn connect_internal(&mut self, cell1: Option<Cell>, cell2: Option<Cell>) {
        match (cell1, cell2) {
            (Some(cell1), Some(cell2)) => {
                self.num_rows = std::cmp::max(self.num_rows, cell1.row() + 1);
                self.num_rows = std::cmp::max(self.num_rows, cell2.row() + 1);
                self.num_columns = std::cmp::max(self.num_columns, cell1.column() + 1);
                self.num_columns = std::cmp::max(self.num_columns, cell2.column() + 1);
                self.partitioner.connect(cell1, cell2);
            }
            _ => {}
        }
    }

    /// Updates the list of witness rows that are revealed.
    ///
    /// This method drops any previously provided lists, so if it's called multiple times only the
    /// list provided in the last call is used.
    ///
    /// Like gates and copy constraints, the public cells extend the circuit: [`Self::build`] makes
    /// sure that the circuit has enough rows and columns to contain all of them.
    ///
    /// Ideally you should call this method only once after adding all gates, right before
    /// [`Self::build`].
    pub fn declare_public_cells<I: IntoIterator<Item = Cell>>(&mut self, cells: I) {
        self.public_cells = BTreeSet::from_iter(cells);
    }

    fn make_selector(degree_bound: usize, activation_row_set: BTreeSet<usize>) -> Polynomial<F> {
        let mut selector_values = vec![F::ZERO; degree_bound];
        for row in activation_row_set {
            selector_values[row] = F::ONE;
        }
        Polynomial::encode2(selector_values)
    }

    fn build_gates_and_selectors(
        &self,
        degree_bound: usize,
    ) -> (
        BTreeMap<Constraint<F>, BTreeSet<GateInstance>>,
        Vec<Polynomial<F>>,
    ) {
        // Keys are (constraint, column_index) pairs; values are activation row sets.
        let mut row_set_map: BTreeMap<(Constraint<F>, usize), BTreeSet<usize>> =
            BTreeMap::default();
        for (constraint, root_cells) in &self.gates {
            for root_cell in root_cells.as_slice() {
                let key = (constraint.clone(), root_cell.column());
                let row = root_cell.row();
                row_set_map.entry(key).or_default().insert(row);
            }
        }

        // Roughly the inverse of `row_set_map`: keys are activation row sets, values are the list
        // of (constraint, column_index) instances that activate at those rows.
        let mut gates_by_row_set: BTreeMap<BTreeSet<usize>, Vec<(Constraint<F>, usize)>> =
            BTreeMap::default();
        for ((constraint, column_index), row_set) in row_set_map {
            gates_by_row_set
                .entry(row_set)
                .or_default()
                .push((constraint, column_index));
        }

        let mut gates: BTreeMap<Constraint<F>, BTreeSet<GateInstance>> = BTreeMap::default();
        let mut selectors: Vec<Polynomial<F>> = vec![];

        for (selector_index, (activation_row_set, gate_instances)) in
            gates_by_row_set.into_iter().enumerate()
        {
            selectors.push(Self::make_selector(degree_bound, activation_row_set));
            for (constraint, column_index) in gate_instances {
                gates.entry(constraint).or_default().insert(GateInstance {
                    column_index,
                    selector_index,
                });
            }
        }

        (gates, selectors)
    }

    /// Compiles the circuit built so far into a [`Circuit`] object.
    pub fn build(mut self, options: CircuitOptions) -> Result<Circuit<F, G>> {
        for cell in &self.public_cells {
            self.num_rows = std::cmp::max(self.num_rows, cell.row() + 1);
            self.num_columns = std::cmp::max(self.num_columns, cell.column() + 1);
        }

        if options.canonicalize_constraints {
            let mut old_gates: BTreeMap<Constraint<F>, Vec<Cell>> = BTreeMap::default();
            std::mem::swap(&mut self.gates, &mut old_gates);
            for (constraint, mut root_cells) in old_gates {
                self.gates
                    .entry(constraint.canonicalize())
                    .or_default()
                    .append(&mut root_cells);
            }
        } else {
            for (constraint, _) in &self.gates {
                if !constraint.is_canonical() {
                    return Err(anyhow!("constraint `{}` is not canonical", constraint));
                }
            }
        }

        let degree_bound = padded_circuit_size::<F, G>(
            self.num_rows,
            options.security_bits,
            options.blowup_log2,
            options.grinding_bits,
            options.blind,
            self.gates.iter().flat_map(|(constraint, _)| {
                constraint
                    .get_free_variables()
                    .iter()
                    .map(Variable::rotation)
                    .collect::<BTreeSet<isize>>()
            }),
        );

        let (gates, selectors) = Self::build_gates_and_selectors(&self, degree_bound);

        let nodes: Vec<&BTreeSet<Cell>> = self
            .partitioner
            .iter_nodes()
            .filter(|node| node.len() > 1)
            .collect();

        let permuted_columns: Vec<usize> = nodes
            .iter()
            .flat_map(|node| node.iter().map(Cell::column))
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();

        let sigma_values: Vec<Vec<F>> = {
            let omega = Polynomial::<G>::domain_element2(1, degree_bound);
            let mut sigma: Vec<Vec<F>> = permuted_columns
                .iter()
                .map(|&column| {
                    let mut values = Vec::with_capacity(degree_bound);
                    let mut value = F::MULTIPLICATIVE_GENERATOR.pow_small_vartime(column);
                    for _ in 0..degree_bound {
                        values.push(value);
                        value *= omega;
                    }
                    values
                })
                .collect();
            for node in nodes {
                let indices: Vec<(usize, usize)> = node
                    .iter()
                    .map(|cell| {
                        let i = permuted_columns.binary_search(&cell.column()).unwrap();
                        (i, cell.row())
                    })
                    .collect();
                let mut permuted: Vec<F> = indices.iter().map(|&(i, row)| sigma[i][row]).collect();
                permuted.rotate_left(1);
                for (&(i, row), value) in indices.iter().zip(permuted) {
                    sigma[i][row] = value;
                }
            }
            sigma
        };

        let sigma = sigma_values
            .iter()
            .map(|values| Polynomial::encode2(values.clone()))
            .collect();

        Ok(Circuit {
            num_rows: self.num_rows,
            num_columns: self.num_columns,
            pcs_config: pcs::Requirements {
                degree_bound,
                security_bits: options.security_bits,
                blowup_log2: options.blowup_log2,
                grinding_bits: options.grinding_bits,
            },
            blinded: options.blind,
            selectors,
            gates,
            permuted_columns,
            sigma,
            sigma_values,
            circuit_area_selector: make_circuit_area_selector(self.num_rows, degree_bound),
            public_cells: self.public_cells,
            _data: PhantomData,
        })
    }
}

impl<F: Field, G: Field256<BaseField = F>> CircuitView<F, G> for CircuitBuilder<F, G> {
    fn builder(&self) -> &CircuitBuilder<F, G> {
        self
    }

    fn builder_mut(&mut self) -> &mut CircuitBuilder<F, G> {
        self
    }

    fn width(&self) -> Option<usize> {
        None
    }

    fn height(&self) -> Option<usize> {
        None
    }

    fn row_offset(&self) -> usize {
        0
    }

    fn column_offset(&self) -> usize {
        0
    }
}

/// Implements [`CircuitView`] for a sub-section of the circuit.
#[derive(Debug)]
pub struct CircuitSectionBuilder<'a, F: Field, G: Field256<BaseField = F>> {
    /// Reference to the parent [`CircuitBuilder`].
    builder: &'a mut CircuitBuilder<F, G>,

    /// Row offset of the sub-section.
    row_offset: usize,

    /// Column offset of the sub-section.
    column_offset: usize,

    /// Width (number of columns) of the sub-section.
    width: usize,

    /// Height (number of rows) of the sub-section.
    height: usize,
}

impl<'a, F: Field, G: Field256<BaseField = F>> CircuitSectionBuilder<'a, F, G> {
    fn new(
        builder: &'a mut CircuitBuilder<F, G>,
        row_offset: usize,
        column_offset: usize,
        width: usize,
        height: usize,
    ) -> Self {
        Self {
            builder,
            row_offset,
            column_offset,
            width,
            height,
        }
    }
}

impl<'a, F: Field, G: Field256<BaseField = F>> CircuitView<F, G>
    for CircuitSectionBuilder<'a, F, G>
{
    fn builder(&self) -> &CircuitBuilder<F, G> {
        self.builder
    }

    fn builder_mut(&mut self) -> &mut CircuitBuilder<F, G> {
        self.builder
    }

    fn width(&self) -> Option<usize> {
        Some(self.width)
    }

    fn height(&self) -> Option<usize> {
        Some(self.height)
    }

    fn row_offset(&self) -> usize {
        self.row_offset
    }

    fn column_offset(&self) -> usize {
        self.column_offset
    }
}

/// A PLONK proof.
///
/// The API in the implementation mostly mirrors that of the underlying PCS proof.
#[derive(Debug, Clone)]
pub struct Proof<F: Field, G: Field256<BaseField = F>, H: Hasher<G>> {
    public_inputs: BTreeMap<Cell, F>,
    commitment: pcs::Commitment<G, H>,
    inner_proof: pcs::Proof<G, H>,
    _data: PhantomData<F>,
}

impl<F: Field, G: Field256<BaseField = F>, H: Hasher<G>> Proof<F, G, H> {
    /// Returns the options used to configure the PCS.
    pub fn pcs_config(&self) -> &pcs::Options {
        self.inner_proof.options()
    }

    /// Returns the number of committed polynomials.
    ///
    /// These include the circuit selectors, the sigma polynomials, the circuit area selector, the
    /// witness columns, the witness randomizers, the permutation argument accumulator, the LogUp
    /// helpers, the chunks of the grand quotient, and the FRI randomizer.
    pub fn num_polys(&self) -> usize {
        self.commitment.num_polys()
    }

    /// Returns a reference to the map of the revealed witness locations and corresponding values.
    pub fn public_inputs(&self) -> &BTreeMap<Cell, F> {
        &self.public_inputs
    }

    /// Serializes this proof to a [`Proof`](`proto::Proof`) protobuf.
    pub fn to_proto(&self) -> proto::Proof {
        proto::Proof {
            public_inputs: self
                .public_inputs
                .iter()
                .map(|(cell, &value)| proto::proof::PublicInput {
                    row: cell.row() as u64,
                    column: cell.column() as u64,
                    value: utils::store_scalar(value),
                })
                .collect(),
            commitment: Some(self.commitment.to_proto()),
            inner_proof: Some(self.inner_proof.to_proto()),
        }
    }

    /// Deserializes a proof from a [`Proof`](`proto::Proof`) protobuf.
    ///
    /// NOTE: this method does not validate the proof, it only deserializes it. The caller must
    /// invoke [`Circuit::verify`] or [`CompressedCircuit::verify`] separately.
    pub fn from_proto(proto: &proto::Proof) -> Result<Self> {
        let public_inputs: BTreeMap<Cell, F> = proto
            .public_inputs
            .iter()
            .map(|input| {
                Ok((
                    Cell::new(usize::try_from(input.row)?, usize::try_from(input.column)?),
                    utils::load_scalar(input.value.as_slice())?,
                ))
            })
            .collect::<Result<_>>()?;
        let commitment = match &proto.commitment {
            Some(commitment) => pcs::Commitment::from_proto(commitment),
            None => Err(anyhow!("missing PCS commitment")),
        }?;
        let inner_proof = match &proto.inner_proof {
            Some(inner_proof) => pcs::Proof::from_proto(inner_proof),
            None => Err(anyhow!("missing PCS proof")),
        }?;
        Ok(Self {
            public_inputs,
            commitment,
            inner_proof,
            _data: PhantomData,
        })
    }
}

impl<G: PrimeField256, H: Hasher<G>> Proof<G, G, H> {
    /// Serializes this proof to SCPF, the Starkom Compact Proof Format, which minimizes the gas
    /// cost of sending it to EVM verifiers.
    ///
    /// The proof is serialized to its [protobuf](`proto::Proof`) and transcoded to SCPF with the
    /// layout specified in [`SCPF.md`](https://github.com/libernet-xyz/plonk/blob/main/SCPF.md).
    /// The format itself is specified in
    /// [`FORMAT.md`](https://github.com/libernet-xyz/scpf/blob/main/FORMAT.md) in the `scpf`
    /// repository.
    pub fn to_scpf(&self) -> Vec<u8> {
        scpf::encode_proof::<G>(&self.to_proto())
    }
}

impl Name for proto::Proof {
    const NAME: &'static str = "Proof";
    const PACKAGE: &'static str = "starkom.proto.plonk.v15";

    /// Returns the type URL of the message, prefixed with `type.starkom.io` like the ones of the
    /// messages of `starkom-pcs`.
    fn type_url() -> String {
        format!("type.starkom.io/{}", Self::full_name())
    }
}

/// A PLONK circuit.
#[derive(Debug, Clone)]
pub struct Circuit<F: Field, G: Field256<BaseField = F>> {
    /// The raw number of rows of the circuit.
    ///
    /// Unlike [`Self::degree_bound`], this count doesn't include the blinding rows and is not
    /// padded to the next power of 2.
    num_rows: usize,

    /// Number of witness columns.
    num_columns: usize,

    /// Whether or not the circuit is blinded (see [`CircuitOptions::blind`]).
    blinded: bool,

    /// The settings of the underlying PCS that all proofs must satisfy.
    pcs_config: pcs::Requirements,

    /// Gate selectors.
    ///
    /// This is a pool of Lagrange bases that the grand gate constraint uses to selectively activate
    /// gates at the rows where they're used.
    ///
    /// The size of this pool is not (necessarily) the number of rows: [`CircuitBuilder`]'s
    /// algorithm tries to reuse selectors as much as possible.
    selectors: Vec<Polynomial<F>>,

    /// Gates used in the circuit: the first component of each pair is the gate constraint and the
    /// second component is the set of instances of that gate across the circuit.
    gates: BTreeMap<Constraint<F>, BTreeSet<GateInstance>>,

    /// Indices of the [permuted columns](`Self::permuted_columns`), in strictly increasing order.
    permuted_columns: Vec<usize>,

    /// Sigma polynomials of the permutation argument, one for every
    /// [permuted column](`Self::permuted_columns`), in the same order.
    sigma: Vec<Polynomial<F>>,

    /// The [sigma polynomials](`Self::sigma`) expressed on the value domain.
    ///
    /// The layout is analogous to [`Self::sigma`] itself: the values are indexed column-first.
    sigma_values: Vec<Vec<F>>,

    /// Selector that switches the permutation argument off in the padding area.
    ///
    /// See [`make_circuit_area_selector`]. It's committed in the circuit batch, right after the
    /// sigma polynomials, so the verifier reads it from the openings rather than evaluating it.
    circuit_area_selector: Polynomial<F>,

    /// List of witness cells that are revealed in the proofs.
    public_cells: BTreeSet<Cell>,

    _data: PhantomData<G>,
}

impl<F: Field, G: Field256<BaseField = F>> Circuit<F, G> {
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn num_columns(&self) -> usize {
        self.num_columns
    }

    pub fn is_blinded(&self) -> bool {
        self.blinded
    }

    pub fn pcs_config(&self) -> &pcs::Requirements {
        &self.pcs_config
    }

    /// Returns the default options of the proofs of this circuit: one FRI fold per round, no limit
    /// on the number of FRI rounds, the minimum number of grinding bits of the circuit, and
    /// grinding on a single CPU core.
    pub fn default_proof_options(&self) -> ProofOptions {
        ProofOptions {
            fri_fold_rate: DEFAULT_FRI_FOLD_RATE,
            max_fri_rounds: pcs::MAX_FRI_ROUNDS,
            grinding_bits: self.pcs_config.grinding_bits,
            grinder: None,
        }
    }

    pub fn num_gates(&self) -> usize {
        self.gates
            .iter()
            .map(|(_, instances)| instances.len())
            .sum()
    }

    /// Returns the indices of the permuted columns, i.e. the witness columns with at least one copy
    /// constraint, in strictly increasing order.
    ///
    /// Only these columns take part in the permutation argument: each of them has a sigma
    /// polynomial in the circuit batch and a LogUp helper in the proofs.
    pub fn permuted_columns(&self) -> &[usize] {
        self.permuted_columns.as_slice()
    }

    pub fn public_cells(&self) -> &BTreeSet<Cell> {
        &self.public_cells
    }

    pub fn get_max_gate_degree(&self) -> usize {
        self.gates
            .iter()
            .map(|(constraint, _)| constraint.get_degree())
            .max()
            .unwrap_or(0)
    }

    /// Makes an empty [`Witness`] objects suitable for use with this circuit.
    pub fn make_witness(&self) -> Witness<F> {
        Witness::new(
            self.num_rows,
            self.num_columns,
            self.pcs_config.degree_bound,
        )
    }

    /// Performs various checks to verify that the provided `witness` is compatible with this
    /// circuit and doesn't violate any constraints.
    pub fn check_witness(&self, witness: &Witness<F>) -> Result<()> {
        let degree_bound = self.pcs_config.degree_bound;

        if witness.num_rows() != self.num_rows {
            return Err(anyhow!(
                "wrong number of rows: got {}, want {}",
                witness.num_rows(),
                self.num_rows
            ));
        }
        if witness.num_columns() != self.num_columns {
            return Err(anyhow!(
                "wrong number of columns: got {}, want {}",
                witness.num_columns(),
                self.num_columns
            ));
        }
        if witness.degree_bound() != degree_bound {
            return Err(anyhow!(
                "incorrect degree bound: got {}, want {degree_bound}",
                witness.degree_bound()
            ));
        }

        let active_row_set: Vec<BTreeSet<usize>> = self
            .selectors
            .iter()
            .map(|selector| {
                selector
                    .clone()
                    .decode2()
                    .into_iter()
                    .enumerate()
                    .filter(|(_, value)| *value != F::ZERO)
                    .map(|(index, _)| index)
                    .collect()
            })
            .collect();
        for (constraint, gate_instances) in &self.gates {
            for gate_instance in gate_instances {
                let variables = constraint.get_free_variables();
                for &row in &active_row_set[gate_instance.selector_index] {
                    let root_cell = Cell::new(row, gate_instance.column_index);
                    let substitution: BTreeMap<Variable, F> = variables
                        .iter()
                        .map(|variable| {
                            (
                                variable.clone(),
                                witness.get_at(variable.map_to_cell(root_cell)),
                            )
                        })
                        .collect();
                    if constraint.evaluate(&substitution) != F::ZERO {
                        return Err(anyhow!(
                            "gate constraint `{}` violated at row {}, column {}",
                            constraint,
                            row,
                            gate_instance.column_index
                        ));
                    }
                }
            }
        }

        let cell_by_identity_value: BTreeMap<F, Cell> = {
            let mut cell_by_identity_value = BTreeMap::default();
            let omega = Polynomial::<G>::domain_element2(1, degree_bound);
            for &column in &self.permuted_columns {
                let mut identity_value = F::MULTIPLICATIVE_GENERATOR.pow_small_vartime(column);
                for row in 0..degree_bound {
                    cell_by_identity_value.insert(identity_value, Cell::new(row, column));
                    identity_value *= omega;
                }
            }
            cell_by_identity_value
        };
        for (sigma_values, &column) in self.sigma_values.iter().zip(&self.permuted_columns) {
            for (row, sigma_value) in sigma_values[0..self.num_rows].iter().enumerate() {
                let source_cell = Cell::new(row, column);
                let target_cell = *cell_by_identity_value.get(sigma_value).unwrap();
                let source_value = witness.get_at(source_cell);
                let target_value = witness.get_at(target_cell);
                if source_value != target_value {
                    return Err(anyhow!(
                        "wire constraint violated: cell({}, {}) = {}, cell({}, {}) = {}",
                        source_cell.row(),
                        source_cell.column(),
                        source_value,
                        target_cell.row(),
                        target_cell.column(),
                        target_value,
                    ));
                }
            }
        }

        Ok(())
    }

    /// Converts a polynomial over F to one over G.
    fn embed_polynomial(polynomial: &Polynomial<F>) -> Polynomial<G> {
        Polynomial::with_coefficients(
            polynomial
                .coefficients()
                .iter()
                .copied()
                .map(G::from)
                .collect(),
        )
    }

    /// Converts a polynomial over F to one over G, scaling it by a factor in the process.
    ///
    /// This function is equivalent to `embed_polynomial(...) * scale`, but it's faster when G is an
    /// tower extension of F because multiplications between F and G are faster than those between G
    /// and G.
    fn embed_and_scale_polynomial(polynomial: &Polynomial<F>, scale: G) -> Polynomial<G> {
        Polynomial::with_coefficients(
            polynomial
                .coefficients()
                .iter()
                .copied()
                .map(|coefficient| scale * coefficient)
                .collect(),
        )
    }

    /// Builds a PCS committer for the settings of the circuit with the circuit batch: the gate
    /// selectors, the sigma polynomials, and the circuit area selector, all over the base field
    /// `F`.
    ///
    /// The circuit batch doesn't depend on the [proof-specific settings](`ProofOptions`), so
    /// neither does the circuit commitment.
    fn make_committer<H: Hasher<G>>(&self) -> pcs::Committer<G, H> {
        let mut committer = pcs::Committer::<G, H>::new(self.pcs_config);
        committer.add_base_batch(
            self.selectors
                .iter()
                .chain(self.sigma.iter())
                .chain(std::iter::once(&self.circuit_area_selector))
                .cloned()
                .collect(),
        );
        committer
    }

    fn get_variable_substitution(
        &self,
        omega: F,
        omega_inv: F,
        columns: &[Polynomial<F>],
    ) -> BTreeMap<Variable, Polynomial<F>> {
        let mut substitution: BTreeMap<Variable, Polynomial<F>> = BTreeMap::default();
        for (constraint, instances) in &self.gates {
            for instance in instances {
                for variable in constraint
                    .get_free_variables()
                    .into_iter()
                    .map(|variable| variable.remap(instance.column_index as isize))
                {
                    if !substitution.contains_key(&variable) {
                        let column = variable.rotate_column(
                            columns[variable.column_index()].clone(),
                            omega,
                            omega_inv,
                        );
                        substitution.insert(variable, column);
                    }
                }
            }
        }
        substitution
    }

    /// `build_permutation_argument` builds the polynomials used in the LogUp permutation argument.
    /// The components of the returned tuple are, respectively: the accumulator `Z`, the start
    /// anchor constraint, the end anchor constraint, the helper columns `h_i`, the helper
    /// authentication constraints, and the recurrence constraint.
    ///
    /// The accumulator and helper columns will be committed in the PCS, while the start/end anchor
    /// constraints, helper authentication constraints, and the recurrence constraints are only
    /// included in the grand constraint and the computation of the PLONK quotient. Since `Z` and
    /// the `h_i`s are committed and witness-derived, if the circuit is blinded this function blinds
    /// them by filling the rows corresponding to the padding area with random G values so that they
    /// don't leak any information about the witness ([`padded_circuit_size`] ensures that the
    /// padding area has enough capacity to warrant effective blinding given the number of rotations
    /// used in the circuit and the required FRI queries). If the circuit is not blinded those rows
    /// are filled with zeros, so that proofs are deterministic.
    ///
    /// We use the Fiat-Shamir challenge `gamma` as the abstract variable for LogUp. The numerator
    /// factors of the standard PLONK permutation argument are:
    ///
    ///   N_i(X) = W_i(X) + beta * g^i * X + gamma
    ///
    /// where `W_i` is the i-th witness column and `g` is
    /// [`F::MULTIPLICATIVE_GENERATOR`](`Field::MULTIPLICATIVE_GENERATOR`). The denominator factors
    /// are:
    ///
    ///   D_i(X) = W_i(X) + beta * sigma_i(X) + gamma
    ///
    /// where `sigma_i` is the i-th [sigma column](Self::sigma) (note that the powers of the
    /// multiplicative generator are premultiplied in all sigma polynomials so that we can spare a
    /// few multiplications here).
    ///
    /// The full numerator and denominator products are, respectively:
    ///
    ///   N(X) = Prod(N_i(X))
    ///   D(X) = Prod(D_i(X))
    ///
    /// Log-deriving both in `gamma` we get the sums of inverses, respectively:
    ///
    ///   [log(N(X))]' = Sum(1 / (W_i(X) + beta * g^i * X + gamma))
    ///   [log(D(X))]' = Sum(1 / (W_i(X) + beta * sigma_i(X) + gamma))
    ///
    /// Rather than committing one helper column per fraction we pair the numerator and the
    /// denominator of every column, so that a single helper column per column interpolates the
    /// difference of the two rational values materialized at every row:
    ///
    ///   h_i(X) = FFT^-1(1 / N_i(X) - 1 / D_i(X))
    ///
    /// (`FFT^-1` is the inverse Fourier Transform, as implemented in [`Polynomial::encode2`].)
    ///
    /// Since the numerator and denominator of any column that is not involved in the permutation
    /// argument (ie. doesn't have any copy constraints) are trivially identical, we only commit the
    /// sigma and helper polynomials of the [permuted columns](`Self::permuted_columns`).
    /// Non-permuted columns contribute a factor of 1 to the PLONK running product, which means they
    /// contribute 0 to the LogUp running sum; for this reason their sigma and LogUp helper
    /// polynomials are never even taken into account by the algebraic check of the permutation
    /// argument.
    ///
    /// In general `1 / N - 1 / D = (D - N) / (N * D)`, so the helpers are authenticated by the
    /// following constraint:
    ///
    ///   h_i(X) * N_i(X) * D_i(X) + N_i(X) - D_i(X) = 0 mod H
    ///
    /// As mentioned above, the `h_i` columns are blinded in the padding area, so the random values
    /// stored in that area would break the above constraint. For this reason we gate it with the
    /// [circuit area selector](`make_circuit_area_selector`) `S(X)`:
    ///
    ///   S(X) * (h_i(X) * N_i(X) * D_i(X) + N_i(X) - D_i(X)) = 0 mod H
    ///
    /// The start anchor and recurrence constraints of the log-derived accumulator are:
    ///
    ///   Z(X) * L_0(X) = 0 mod H
    ///   Z(wX) - Z(X) - Sum(h_i(X)) = 0 mod H
    ///
    /// where `L_0` is the Lagrange basis that activates at `w^0` and vanishes everywhere else (see
    /// [`lagrange0`]).
    ///
    /// Since the expression of the recurrence constraint contains `h_i` it suffers from the same
    /// breakage in the padding area as the `h_i`s themselves, so this too needs to be gated by
    /// `S(X)`. Moreover, gating the recurrence constraint means it is no longer guaranteed to loop
    /// back to 0 at the end of the domain (it will be 0 only because `S(X)` vanishes at that
    /// location), so we need to add a new anchor constraint for the tail end. The original
    /// (non-randomized) helper columns `h_i` are always zero in the padding area because that area
    /// has no wires and all `N_i` / `D_i` pairs are identical, so Z never changes in that area;
    /// that means Z must loop back to 0 when the circuit area ends, on the first padding location.
    /// So we add the following end anchor constraint:
    ///
    ///   Z(X) * L_{num_rows}(X) = 0 mod H
    ///
    fn build_permutation_argument(
        &self,
        witness: &Witness<F>,
        columns: &[Polynomial<F>],
        beta: G,
        gamma: G,
    ) -> Result<(
        Polynomial<G>,      // accumulator
        Polynomial<G>,      // start anchor constraint
        Polynomial<G>,      // end anchor constraint
        Vec<Polynomial<G>>, // helper columns
        Vec<Polynomial<G>>, // helper constraints
        Polynomial<G>,      // recurrence constraint
    )> {
        let degree_bound = self.pcs_config.degree_bound;

        let omega = Polynomial::<G>::domain_element2(1, degree_bound);
        let omega_inv = omega.invert_vartime().unwrap();
        let circuit_area_selector = Self::embed_polynomial(&self.circuit_area_selector);

        // Helper columns are initially stored in these two flat arrays, expressed in the value
        // domain and laid out in column-major order, one column for every column involved in the
        // permutation argument. Later on they're converted to individual column polynomials.
        let num_permuted_columns = self.permuted_columns.len();
        let mut numerator_table = vec![G::ZERO; num_permuted_columns * degree_bound];
        let mut denominator_table = vec![G::ZERO; num_permuted_columns * degree_bound];

        for (i, &column) in self.permuted_columns.iter().enumerate() {
            let offset = i * degree_bound;
            let mut identity_value = F::MULTIPLICATIVE_GENERATOR.pow_small_vartime(column);
            for j in 0..degree_bound {
                let witness_value: G = witness.get_at(Cell::new(j, column)).into();
                numerator_table[offset + j] = witness_value + beta * identity_value + gamma;
                denominator_table[offset + j] =
                    witness_value + beta * self.sigma_values[i][j] + gamma;
                identity_value *= omega;
            }
        }

        G::invert_batch(numerator_table.as_mut_slice());
        G::invert_batch(denominator_table.as_mut_slice());

        let mut accumulator = vec![G::ZERO; degree_bound];
        for i in 0..self.num_rows {
            accumulator[(i + 1) % degree_bound] = accumulator[i]
                + (0..num_permuted_columns)
                    .map(|j| {
                        numerator_table[j * degree_bound + i]
                            - denominator_table[j * degree_bound + i]
                    })
                    .sum::<G>();
        }
        if self.blinded {
            for i in (self.num_rows + 1)..degree_bound {
                accumulator[i] = G::random_default();
            }
        }
        if accumulator[self.num_rows % degree_bound] != G::ZERO {
            return Err(anyhow!("permutation accumulator end anchor check failed"));
        }

        let accumulator = Polynomial::<G>::encode2(accumulator);

        let helpers: Vec<Polynomial<G>> = numerator_table
            .chunks(degree_bound)
            .zip(denominator_table.chunks(degree_bound))
            .map(|(numerators, denominators)| {
                let mut values: Vec<G> = numerators[0..self.num_rows]
                    .iter()
                    .zip(denominators[0..self.num_rows].iter())
                    .map(|(&numerator, &denominator)| numerator - denominator)
                    .collect();
                if self.blinded {
                    values.resize_with(degree_bound, G::random_default);
                } else {
                    values.resize(degree_bound, G::ZERO);
                }
                Polynomial::encode2(values)
            })
            .collect();

        let identity = Polynomial::with_coefficients(vec![F::ZERO, F::ONE]);
        let helper_constraints: Vec<Polynomial<G>> = helpers
            .iter()
            .zip(self.permuted_columns.iter().zip(self.sigma.iter()))
            .map(|(helper, (&column, sigma))| {
                let generator_power = F::MULTIPLICATIVE_GENERATOR.pow_small_vartime(column);
                let witness_column = Self::embed_polynomial(&columns[column]);
                let numerator = witness_column.clone()
                    + Polynomial::with_coefficients(vec![gamma, beta * generator_power]);
                let denominator =
                    witness_column + Self::embed_and_scale_polynomial(sigma, beta) + gamma;
                let constraint = Polynomial::multiply_batch([helper, &numerator, &denominator])
                    + Self::embed_and_scale_polynomial(
                        &(identity.clone() * generator_power - sigma.clone()),
                        beta,
                    );
                constraint.multiply(circuit_area_selector.clone())
            })
            .collect();

        let start_anchor_constraint =
            accumulator.clone() * Polynomial::lagrange0_2(degree_bound).clone();
        let end_anchor_constraint = accumulator.clone()
            * Polynomial::<G>::lagrange0_2(degree_bound)
                .clone()
                .shift_domain_by(omega_inv.pow_small(self.num_rows).into());
        let recurrence_constraint = (accumulator.clone().shift_domain_by(omega.into())
            - accumulator.clone()
            - helpers.iter().sum::<Polynomial<G>>())
        .multiply(circuit_area_selector);

        Ok((
            accumulator,
            start_anchor_constraint,
            end_anchor_constraint,
            helpers,
            helper_constraints,
            recurrence_constraint,
        ))
    }

    /// Builds the constraint that binds every [public cell](Self::public_cells) to its claimed
    /// value.
    ///
    /// Writing `S_j` for the selector of the public cells of column `j`, `W_j` for the j-th witness
    /// column, and `v_{ij}` for the claimed value of cell `(i, j)`, the constraint of a single
    /// column is:
    ///
    ///   S_j(X) * W_j(X) - PI_j(X) = 0 mod H
    ///
    /// with `PI_j` interpolating `v_{ij}` at every public row of column `j` and zero elsewhere: at
    /// a public row that reduces to `W_j(w^i) = v_{ij}`, while at all other rows both terms vanish
    /// identically, leaving the rest of the row unconstrained (and therefore still private).
    ///
    /// All columns are batched in a single constraint with the powers of the
    /// [`psi`](`public_cell_challenge`) challenge:
    ///
    ///   Sum(psi^j * S_j(X) * W_j(X)) - PI(X) = 0 mod H
    ///
    /// where `PI` interpolates `Sum(psi^j * v_{ij})` at every row. Note that `S_j` is entirely
    /// determined by public information, so it's never committed: the verifier reconstructs
    /// `S_j(xi)` in closed form out of the Lagrange bases of the public rows.
    ///
    /// The resulting constraint has degree `2 * (N - 1)`, so it never exceeds the
    /// [quotient degree bound](`quotient_degree_bound`).
    fn build_public_cell_constraint(
        &self,
        columns: &[Polynomial<F>],
        public_inputs: &BTreeMap<Cell, F>,
        psi: G,
    ) -> Polynomial<G> {
        let mut cells_by_column: BTreeMap<usize, Vec<(usize, F)>> = BTreeMap::new();
        for (cell, &value) in public_inputs {
            cells_by_column
                .entry(cell.column())
                .or_default()
                .push((cell.row(), value));
        }
        let degree_bound = self.pcs_config.degree_bound;
        let mut public_inputs = vec![G::ZERO; degree_bound];
        let mut constraint = Polynomial::<G>::default();
        for (&column_index, cells) in &cells_by_column {
            let power = psi.pow_small(column_index);
            let mut selector = vec![F::ZERO; degree_bound];
            for &(row, value) in cells {
                selector[row] = F::ONE;
                public_inputs[row] += power * value;
            }
            constraint += Self::embed_and_scale_polynomial(
                &(Polynomial::encode2(selector) * columns[column_index].clone()),
                power,
            );
        }
        constraint - Polynomial::encode2(public_inputs)
    }

    /// Splits the quotient polynomial in chunks so that it can be batch-committed even though its
    /// degree is much higher than the bound configured in the underlying PCS.
    ///
    /// Writing `T` for the quotient and `M` for the quotient stride (ie. the degree bound of each
    /// chunk), the chunks satisfy:
    ///
    ///   T(X) = Sum(T_c(X) * X^(c * M))
    ///
    /// The verifier only ever needs `T(xi)`, but a proof reveals every committed polynomial at
    /// `s = num_rotations + num_queries` points; for the grand quotient that means `C * s` points
    /// are actually revealed, where `C` is the number of chunks. In other words, chunking increases
    /// the number of reveals by a factor of `C`. Since the quotient is a function of the witness,
    /// this is an information leak that must be compensated by the blinding system.
    ///
    /// Unlike every other committed polynomial the quotient can't simply be blinded in the padding
    /// area, because it has no "rows" of its own: the algebraic check pins it completely, and any
    /// mask committed alongside it would be revealed at the same points and cancel out. Therefore
    /// PLONK uses a telescoping mask technique: a pair of random polynomials are added to each
    /// chunk in such a way that the first one cancels with the second one of the previous chunk and
    /// the second one cancels with the first one of the next chunk.
    ///
    /// Let `C` be the number of chunks and `R_i` the i-th random mask, with `0 <= i <= C` and
    /// `R_0(X) = R_C(X) = 0`. Rather than committing the `T_c` chunks directly we commit:
    ///
    ///   T'_c(X) = T_c(X) + R_{c+1}(X) * X^M - R_c(X)
    ///
    /// The internal masks `R_1` through `R_{C-1}` telescope away in the recombination while the
    /// external masks `R_0` and `R_C` are zero, so `T(X) = Sum(T'_c(X) * X^(c * M))` still holds.
    ///
    /// The `R_i` masks must compensate `s = num_rotations + num_queries` reveals, so their degree
    /// bound must be `s + 1` (as computed by [`mask_degree_bound`]). That means the degree bound of
    /// each chunk will be `M = N - s - 1` rather than `N` itself, and that's always okay because
    /// [`padded_circuit_size`] rounds `num_rows + num_queries + T * (num_rotations + 1)` up to the
    /// next power of two, with `T >= 1` being the extension degree of `G` over `F`, so `N` is
    /// guaranteed to exceed `s + 1` by at least `num_rows`.
    fn split_quotient(&self, quotient: Polynomial<G>) -> Vec<Polynomial<G>> {
        let quotient_degree_bound = quotient_degree_bound(
            self.pcs_config.degree_bound,
            self.gates.iter().map(|(constraint, _)| constraint),
        );

        let mask_degree_bound = if self.blinded {
            mask_degree_bound(
                self.pcs_config.security_bits,
                self.pcs_config.blowup_log2,
                self.pcs_config.grinding_bits,
                self.gates.iter().map(|(constraint, _)| constraint),
            )
        } else {
            0
        };
        assert!(mask_degree_bound < self.pcs_config.degree_bound);
        let stride = self.pcs_config.degree_bound - mask_degree_bound;

        let mut coefficients = quotient.take();
        assert!(coefficients.len() <= quotient_degree_bound);
        coefficients.resize(quotient_degree_bound, G::ZERO);

        let num_chunks = quotient_degree_bound.div_ceil(stride);

        let mut chunks = vec![vec![G::ZERO; stride + mask_degree_bound]; num_chunks];
        for (c, chunk) in chunks.iter_mut().enumerate() {
            let start = c * stride;
            let end = std::cmp::min(start + stride, quotient_degree_bound);
            chunk[..(end - start)].copy_from_slice(&coefficients[start..end]);
        }

        for c in 1..num_chunks {
            for j in 0..mask_degree_bound {
                let mask = G::random_default();
                chunks[c - 1][stride + j] += mask;
                chunks[c][j] -= mask;
            }
        }

        chunks
            .into_iter()
            .map(Polynomial::with_coefficients)
            .collect()
    }

    /// Samples the uniformly random polynomial that makes the DEEP-FRI layer zero-knowledge.
    ///
    /// FRI is not zero-knowledge on its own: the cosets opened by the queries and the folded
    /// polynomial sent in the clear after the last round are linear functionals of the random
    /// linear combination of all committed polynomials, and they can be enough to determine that
    /// combination entirely -- one random linear combination of every witness column, helper, and
    /// quotient chunk. With zero rounds the folded polynomial is the whole DEEP quotient, which
    /// together with the opened values always determines it. Adding a polynomial with all its `N`
    /// coefficients uniformly random makes the combination itself uniform, so that FRI reveals
    /// nothing beyond the point openings and the query leaves, which the blinding rows of the
    /// witness take care of.
    ///
    /// The randomizer takes part in no constraint and the verifier ignores its openings; it only
    /// needs to be in the batch. Note that it has to be uniform over `G`, not `F`: it masks
    /// `G`-linear functionals of a polynomial over `G`.
    ///
    /// Since it serves no purpose other than zero-knowledge it's committed only when the circuit is
    /// [blinded](`CircuitOptions::blind`), saving one low-degree extension, one Merkle column, one
    /// value in every query leaf and one evaluation at every opened point. It's the last polynomial
    /// of the quotient batch, so leaving it out shifts no other index.
    fn make_fri_randomizer(&self) -> Polynomial<G> {
        Polynomial::with_coefficients(
            (0..self.pcs_config.degree_bound)
                .map(|_| G::random_default())
                .collect(),
        )
    }

    /// Samples the [witness randomizers](`num_witness_randomizers`), uniformly random polynomials
    /// over `F` with all their `N` coefficients random, so that all their evaluations on the
    /// extended domain are random too.
    fn make_witness_randomizers(&self) -> Vec<Polynomial<F>> {
        (0..num_witness_randomizers::<G>(self.blinded, self.num_columns))
            .map(|_| {
                Polynomial::with_coefficients(
                    (0..self.pcs_config.degree_bound)
                        .map(|_| F::random_default())
                        .collect(),
                )
            })
            .collect()
    }

    /// Builds the PCS configuration of a proof, combining the
    /// [settings of the circuit](`CircuitOptions`) with the [proof-specific ones](`ProofOptions`)
    /// and grinding with a [`pcs::CpuGrinder`] of `H` if the latter don't specify a grinder.
    ///
    /// The PCS checks that the result is valid and that it satisfies the settings of the circuit
    /// when proving (see [`pcs::Prover::prove`]).
    fn proof_pcs_config<H: Hasher<G> + 'static>(&self, options: &ProofOptions) -> pcs::Options {
        let grinder = options
            .grinder
            .clone()
            .unwrap_or_else(|| Arc::new(pcs::CpuGrinder::<G, H>::default()));
        pcs::Options {
            degree_bound: self.pcs_config.degree_bound,
            security_bits: self.pcs_config.security_bits,
            blowup_log2: self.pcs_config.blowup_log2,
            fold_rate: options.fri_fold_rate,
            max_rounds: options.max_fri_rounds,
            grinding_bits: options.grinding_bits,
            grinder: Some(grinder),
        }
    }

    /// Proves correctness of the given witness with the given options, or returns an error in case
    /// of a constraint violation, of invalid options, or of a failure of the grinder.
    ///
    /// Use [`Self::default_proof_options`] for the defaults of the circuit. The proof verifies
    /// against this circuit with any valid options, as long as they have at least as many
    /// grinding bits as the circuit requires (see [`ProofOptions`]). The options only affect the
    /// size of the proof and the costs of proving and verifying it.
    ///
    /// Proving is asynchronous because the proof-of-work search of the grinder is (see
    /// [`ProofOptions::grinder`]).
    pub async fn prove<H: Hasher<G> + 'static>(
        &self,
        mut witness: Witness<F>,
        options: &ProofOptions,
    ) -> Result<Proof<F, G, H>> {
        let pcs_config = self.proof_pcs_config::<H>(options);

        if self.blinded {
            witness.blind();
        }

        let degree_bound = self.pcs_config.degree_bound;

        if witness.num_rows() != self.num_rows {
            return Err(anyhow!(
                "incorrect witness size (got {} rows, want {})",
                witness.num_rows(),
                self.num_rows
            ));
        }
        if witness.degree_bound() != degree_bound {
            return Err(anyhow!(
                "incorrect witness degree bound (got {}, want {degree_bound})",
                witness.degree_bound()
            ));
        }
        if witness.num_columns() != self.num_columns {
            return Err(anyhow!(
                "incorrect witness size (got {} columns, want {})",
                witness.num_columns(),
                self.num_columns
            ));
        }

        let mut committer = self.make_committer::<H>();

        let columns = witness.clone().encode();
        committer.add_base_batch(
            columns
                .iter()
                .cloned()
                .chain(self.make_witness_randomizers())
                .collect(),
        );

        let omega = Polynomial::<G>::domain_element2(1, degree_bound);
        let omega_inv = omega.invert_vartime().unwrap();

        let gate_constraint = {
            let substitution = self.get_variable_substitution(omega, omega_inv, columns.as_slice());
            let delta = H::challenge(*DST_DELTA, &[committer.transcript_hash()]);
            let mut gate_constraint = Polynomial::<G>::default();
            let mut power = G::ONE;
            for (constraint, instances) in &self.gates {
                for instance in instances {
                    let constraint = if instance.column_index != 0 {
                        constraint
                            .clone()
                            .remap_variables(instance.column_index as isize)
                    } else {
                        constraint.clone()
                    };
                    gate_constraint += Self::embed_and_scale_polynomial(
                        &(self.selectors[instance.selector_index].clone()
                            * constraint.compose2(&substitution)),
                        power,
                    );
                    power *= delta;
                }
            }
            gate_constraint
        };

        let (
            permutation_accumulator,
            permutation_start_anchor_constraint,
            permutation_end_anchor_constraint,
            permutation_helpers,
            permutation_helper_constraints,
            permutation_recurrence_constraint,
        ) = {
            let beta = H::challenge(*DST_BETA, &[committer.transcript_hash()]);
            let gamma = H::challenge(*DST_GAMMA, &[committer.transcript_hash()]);
            self.build_permutation_argument(&witness, columns.as_slice(), beta, gamma)?
        };
        committer.add_batch(
            std::iter::once(permutation_accumulator)
                .chain(permutation_helpers.into_iter())
                .collect(),
        );

        let public_inputs: BTreeMap<Cell, F> = self
            .public_cells
            .iter()
            .map(|&cell| (cell, witness.get_at(cell)))
            .collect();

        let psi = public_cell_challenge::<F, G, H>(committer.transcript_hash(), &public_inputs);
        let public_cell_constraint =
            self.build_public_cell_constraint(columns.as_slice(), &public_inputs, psi);

        let alpha = H::challenge(
            *DST_ALPHA,
            &[committer.transcript_hash(), encode_scalar(psi)],
        );

        let quotient = {
            let mut power = alpha;
            let mut constraint = gate_constraint + permutation_start_anchor_constraint * power;
            power *= alpha;
            constraint += permutation_end_anchor_constraint * power;
            power *= alpha;
            for permutation_helper_constraint in permutation_helper_constraints {
                constraint += permutation_helper_constraint * power;
                power *= alpha;
            }
            constraint += permutation_recurrence_constraint * power;
            power *= alpha;
            constraint += public_cell_constraint * power;
            constraint.divide_by_zero(degree_bound)?
        };
        committer.add_batch(
            self.split_quotient(quotient)
                .into_iter()
                .chain(self.blinded.then(|| self.make_fri_randomizer()))
                .collect(),
        );

        let xi = H::challenge(*DST_XI, &[committer.transcript_hash(), encode_scalar(psi)]);

        let (commitment, prover) = committer.commit();
        let points = BTreeSet::from_iter(
            get_rotation_set(self.gates.iter().map(|(constraint, _)| constraint))
                .into_iter()
                .map(|rotation| {
                    xi * if rotation < 0 { omega_inv } else { omega }
                        .pow_small(rotation.unsigned_abs())
                }),
        );
        let inner_proof = prover.prove(&pcs_config, points).await?;

        Ok(Proof {
            public_inputs,
            commitment,
            inner_proof,
            _data: PhantomData,
        })
    }

    pub fn to_compressed<H: Hasher<G>>(self) -> CompressedCircuit<F, G, H> {
        let committer = self.make_committer::<H>();
        CompressedCircuit {
            num_rows: self.num_rows,
            num_columns: self.num_columns,
            blinded: self.blinded,
            pcs_config: self.pcs_config,
            gates: self
                .gates
                .into_iter()
                .map(|(constraint, instances)| (constraint, instances.into_iter().collect()))
                .collect(),
            permuted_columns: self.permuted_columns,
            public_cells: self.public_cells,
            circuit_commitment: committer.root_hash(COMMIT_INDEX_CIRCUIT),
            _data: PhantomData,
        }
    }

    pub fn as_compressed<H: Hasher<G>>(&self) -> CompressedCircuit<F, G, H> {
        let committer = self.make_committer::<H>();
        CompressedCircuit {
            num_rows: self.num_rows,
            num_columns: self.num_columns,
            blinded: self.blinded,
            pcs_config: self.pcs_config,
            gates: self
                .gates
                .iter()
                .map(|(constraint, instances)| {
                    (constraint.clone(), instances.iter().cloned().collect())
                })
                .collect(),
            permuted_columns: self.permuted_columns.clone(),
            public_cells: self.public_cells.clone(),
            circuit_commitment: committer.root_hash(COMMIT_INDEX_CIRCUIT),
            _data: Default::default(),
        }
    }

    /// Verifies a [`Proof`] like [`CompressedCircuit::verify`] does, including its warning about
    /// the cost of verification.
    pub fn verify<H: Hasher<G>>(&self, proof: &Proof<F, G, H>) -> Result<BTreeMap<Cell, F>> {
        self.as_compressed::<H>().verify(proof)
    }

    /// Serializes this circuit to a [`Circuit`](`proto::Circuit`) protobuf.
    pub fn to_proto(&self) -> proto::Circuit {
        proto::Circuit {
            num_rows: self.num_rows as u64,
            num_columns: self.num_columns as u64,
            blinded: self.blinded,
            pcs_config: Some(pcs_config_to_proto(&self.pcs_config)),
            selectors: self
                .selectors
                .iter()
                .map(|selector| proto::RowSelector {
                    coefficients: selector
                        .coefficients()
                        .iter()
                        .copied()
                        .map(utils::store_scalar)
                        .collect(),
                })
                .collect(),
            gates: self
                .gates
                .iter()
                .map(|(constraint, instances)| proto::Gate {
                    constraint: Some(constraint.to_proto()),
                    instances: instances
                        .iter()
                        .map(|instance| proto::GateInstance {
                            column_index: instance.column_index as u64,
                            selector_index: instance.selector_index as u64,
                        })
                        .collect(),
                })
                .collect(),
            permuted_columns: self
                .permuted_columns
                .iter()
                .map(|&column| column as u64)
                .collect(),
            sigma_table: self
                .sigma_values
                .iter()
                .flat_map(|values| values.iter().copied().map(utils::store_scalar))
                .collect(),
            public_cells: self
                .public_cells
                .iter()
                .map(|cell| proto::PublicCell {
                    row_index: cell.row() as u64,
                    column_index: cell.column() as u64,
                })
                .collect(),
        }
    }

    /// Deserializes a circuit from a [`Circuit`](`proto::Circuit`) protobuf.
    pub fn from_proto(proto: &proto::Circuit) -> Result<Self> {
        let num_rows = usize::try_from(proto.num_rows)?;
        if num_rows < 1 {
            return Err(anyhow!("circuits must have at least one row"));
        }

        let num_columns = usize::try_from(proto.num_columns)?;
        let permuted_columns: Vec<usize> = proto
            .permuted_columns
            .iter()
            .map(|&column| {
                let column = usize::try_from(column)?;
                if column >= num_columns {
                    return Err(anyhow!(
                        "invalid permuted column {column} (the circuit has {num_columns} columns)"
                    ));
                }
                Ok(column)
            })
            .collect::<Result<BTreeSet<usize>>>()?
            .into_iter()
            .collect();

        let pcs_config = match &proto.pcs_config {
            Some(proto) => pcs_config_from_proto::<G>(proto),
            None => Err(anyhow!("missing PCS settings")),
        }?;

        let degree_bound = pcs_config.degree_bound;
        if degree_bound < num_rows {
            return Err(anyhow!(
                "the degree bound {} is lower than the number of rows {}",
                degree_bound,
                num_rows
            ));
        }

        let selectors: Vec<Polynomial<F>> = proto
            .selectors
            .iter()
            .map(|selector| {
                if selector.coefficients.len() > degree_bound {
                    return Err(anyhow!(
                        "invalid selector with {} coefficients (the degree bound is {})",
                        selector.coefficients.len(),
                        degree_bound
                    ));
                }
                Ok(Polynomial::with_coefficients(
                    selector
                        .coefficients
                        .iter()
                        .map(|coefficient| utils::load_scalar(coefficient.as_slice()))
                        .collect::<Result<_>>()?,
                ))
            })
            .collect::<Result<_>>()?;

        let gates: BTreeMap<Constraint<F>, BTreeSet<GateInstance>> = proto
            .gates
            .iter()
            .map(|gate| {
                let constraint = match &gate.constraint {
                    Some(constraint) => Constraint::from_proto(constraint),
                    None => Err(anyhow!("missing gate constraint")),
                }?;
                let max_column_index = constraint.get_max_column_index();
                Ok((
                    constraint,
                    gate.instances
                        .iter()
                        .map(|instance| {
                            let column_index = usize::try_from(instance.column_index)?;
                            if column_index
                                .checked_add(max_column_index)
                                .is_none_or(|last_column| last_column >= num_columns)
                            {
                                return Err(anyhow!(
                                    "invalid gate placement: column {} + {} overflows",
                                    column_index,
                                    max_column_index
                                ));
                            }
                            let selector_index = usize::try_from(instance.selector_index)?;
                            if selector_index >= selectors.len() {
                                return Err(anyhow!(
                                    "invalid selector index {} in gate instance",
                                    selector_index
                                ));
                            }
                            Ok(GateInstance {
                                column_index,
                                selector_index,
                            })
                        })
                        .collect::<Result<_>>()?,
                ))
            })
            .collect::<Result<_>>()?;

        if permuted_columns.len().checked_mul(degree_bound) != Some(proto.sigma_table.len()) {
            return Err(anyhow!(
                "invalid sigma table size {} (want {} columns of {} values)",
                proto.sigma_table.len(),
                permuted_columns.len(),
                degree_bound
            ));
        }
        let sigma_values: Vec<Vec<F>> = proto
            .sigma_table
            .chunks_exact(degree_bound)
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|value| utils::load_scalar(value.as_slice()))
                    .collect::<Result<_>>()
            })
            .collect::<Result<_>>()?;

        let omega = Polynomial::<G>::domain_element2(1, degree_bound);
        let mut circuit_area_identity_values = BTreeSet::new();
        for &column in &permuted_columns {
            let mut identity_value = F::MULTIPLICATIVE_GENERATOR.pow_small_vartime(column);
            for _ in 0..num_rows {
                circuit_area_identity_values.insert(identity_value);
                identity_value *= omega;
            }
        }
        for (column_sigma_values, &column) in sigma_values.iter().zip(&permuted_columns) {
            let mut identity_value = F::MULTIPLICATIVE_GENERATOR.pow_small_vartime(column);
            for (row, sigma_value) in column_sigma_values.iter().enumerate() {
                let valid = if row < num_rows {
                    circuit_area_identity_values.remove(sigma_value)
                } else {
                    *sigma_value == identity_value
                };
                if !valid {
                    return Err(anyhow!("invalid sigma value at row {row}, column {column}"));
                }
                identity_value *= omega;
            }
        }

        let sigma: Vec<Polynomial<F>> = sigma_values
            .iter()
            .map(|column| Polynomial::encode2(column.clone()))
            .collect();

        let public_cells: BTreeSet<Cell> = proto
            .public_cells
            .iter()
            .map(|cell| {
                let row_index = usize::try_from(cell.row_index)?;
                let column_index = usize::try_from(cell.column_index)?;
                if row_index < num_rows && column_index < num_columns {
                    Ok(Cell::new(row_index, column_index))
                } else {
                    Err(anyhow!(
                        "invalid public cell ({}, {})",
                        row_index,
                        column_index
                    ))
                }
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            num_rows,
            num_columns,
            blinded: proto.blinded,
            pcs_config,
            selectors,
            gates,
            permuted_columns,
            sigma,
            sigma_values,
            circuit_area_selector: make_circuit_area_selector(num_rows, degree_bound),
            public_cells,
            _data: PhantomData,
        })
    }
}

/// A PLONK circuit in committed form.
///
/// This struct is much smaller than the original circuit but still allows full verification of a
/// proof for the circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedCircuit<F: Field, G: Field256<BaseField = F>, H: Hasher<G>> {
    /// The raw number of rows of the circuit.
    ///
    /// Unlike [`Self::degree_bound`], this count doesn't include the blinding rows and is not
    /// padded to the next power of 2.
    num_rows: usize,

    /// Number of witness columns.
    num_columns: usize,

    /// Whether or not the circuit is blinded (see [`CircuitOptions::blind`]).
    blinded: bool,

    /// The settings of the underlying PCS that all proofs must satisfy.
    pcs_config: pcs::Requirements,

    /// Gates used in the circuit: the first component of each pair is the gate constraint and the
    /// second component is the set of instances of that gate across the circuit.
    gates: Vec<(Constraint<F>, Vec<GateInstance>)>,

    /// The [permuted columns](`Circuit::permuted_columns`), in strictly increasing order.
    permuted_columns: Vec<usize>,

    /// List of witness cells that are revealed in the proofs.
    public_cells: BTreeSet<Cell>,

    /// Merkle root of the gate selectors, the sigma polynomials of the permuted columns, and the
    /// circuit area selector.
    circuit_commitment: H256,

    _data: PhantomData<(G, H)>,
}

impl<F: Field, G: Field256<BaseField = F>, H: Hasher<G>> CompressedCircuit<F, G, H> {
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn num_columns(&self) -> usize {
        self.num_columns
    }

    pub fn is_blinded(&self) -> bool {
        self.blinded
    }

    pub fn pcs_config(&self) -> &pcs::Requirements {
        &self.pcs_config
    }

    pub fn permuted_columns(&self) -> &[usize] {
        self.permuted_columns.as_slice()
    }

    pub fn public_cells(&self) -> &BTreeSet<Cell> {
        &self.public_cells
    }

    pub fn get_max_gate_degree(&self) -> usize {
        self.gates
            .iter()
            .map(|(constraint, _)| constraint.get_degree())
            .max()
            .unwrap_or(0)
    }

    pub fn commitment(&self) -> H256 {
        self.circuit_commitment
    }

    /// Calculates the stride of this circuit's quotient split.
    ///
    /// See [`Circuit::split_quotient`] for details.
    fn get_quotient_stride(&self) -> Result<usize> {
        let mask_degree_bound = if self.blinded {
            mask_degree_bound(
                self.pcs_config.security_bits,
                self.pcs_config.blowup_log2,
                self.pcs_config.grinding_bits,
                self.gates.iter().map(|(constraint, _)| constraint),
            )
        } else {
            0
        };
        if mask_degree_bound >= self.pcs_config.degree_bound {
            return Err(anyhow!(
                "degree bound {} too small for blinding (the quotient masks need {})",
                self.pcs_config.degree_bound,
                mask_degree_bound
            ));
        }
        Ok(self.pcs_config.degree_bound - mask_degree_bound)
    }

    /// Calculates the number of chunks the quotient was split into.
    ///
    /// See [`quotient_degree_bound`] for details.
    fn get_num_quotient_chunks(&self) -> Result<usize> {
        Ok(quotient_degree_bound(
            self.pcs_config.degree_bound,
            self.gates.iter().map(|(constraint, _)| constraint),
        )
        .div_ceil(self.get_quotient_stride()?))
    }

    /// Verifies a [`Proof`], returning the map of proven public inputs if successful or an error
    /// otherwise.
    ///
    /// The returned map has exactly one entry for every cell in [`Self::public_cells`]. Any extra
    /// opening the proof may carry is ignored.
    ///
    /// The proof is accepted with any FRI settings and any number of grinding bits that satisfy the
    /// settings of the circuit (see [`ProofOptions`]).
    ///
    /// WARNING: the prover chooses the FRI settings, and with them the cost of verification. The
    /// polynomial left after the last folding round is sent in the clear and evaluated at every
    /// query, so for example with [`max_fri_rounds`](`ProofOptions::max_fri_rounds`) set to 0
    /// verification takes `O(num_queries * degree_bound)` field operations, and the proof carries
    /// `degree_bound` more field elements. That's not a soundness issue, but verifiers of untrusted
    /// proofs that must bound their costs should check the settings of the proof (see
    /// [`Proof::pcs_config`]) before verifying it, e.g. by rejecting proofs whose folded
    /// polynomial has more than a given number of coefficients
    /// (`degree_bound >> (num_rounds * fold_rate)`, see [`pcs::Options::num_rounds`]). EVM
    /// verifiers don't need to, because the submitter of the proof pays for the gas.
    pub fn verify(&self, proof: &Proof<F, G, H>) -> Result<BTreeMap<Cell, F>> {
        let commitment = &proof.commitment;
        let inner_proof = &proof.inner_proof;

        let batches = commitment.batches();
        if batches.len() != NUM_COMMIT_INDICES {
            return Err(anyhow!(
                "wrong number of Merkle roots (got {}, want {})",
                batches.len(),
                NUM_COMMIT_INDICES
            ));
        }
        if batches[COMMIT_INDEX_CIRCUIT].root() != self.circuit_commitment {
            return Err(anyhow!(
                "wrong circuit commitment (got {}, want {})",
                batches[COMMIT_INDEX_CIRCUIT].root(),
                self.circuit_commitment
            ));
        }

        let degree_bound = self.pcs_config.degree_bound;

        let num_gate_selectors = self
            .gates
            .iter()
            .flat_map(|(_, gate_instances)| {
                gate_instances
                    .iter()
                    .map(|instance| instance.selector_index)
            })
            .collect::<BTreeSet<usize>>()
            .len();
        let num_sigma_polynomials = self.permuted_columns.len();
        let num_circuit_area_selectors = 1;
        let num_witness_columns = self.num_columns;
        let num_witness_randomizers = num_witness_randomizers::<G>(self.blinded, self.num_columns);
        let num_permutation_accumulators = 1;
        let num_permutation_helpers = self.permuted_columns.len();
        let num_quotient_chunks = self.get_num_quotient_chunks()?;
        let num_fri_randomizers = if self.blinded { 1 } else { 0 };

        if !batches[COMMIT_INDEX_CIRCUIT].base_field() {
            return Err(anyhow!(
                "the circuit polynomials must be over the base field"
            ));
        }
        if batches[COMMIT_INDEX_CIRCUIT].num_polys()
            != num_gate_selectors + num_sigma_polynomials + num_circuit_area_selectors
        {
            return Err(anyhow!(
                "invalid number of circuit polynomials (got {}, want {})",
                batches[COMMIT_INDEX_CIRCUIT].num_polys(),
                num_gate_selectors + num_sigma_polynomials + num_circuit_area_selectors,
            ));
        }
        if !batches[COMMIT_INDEX_WITNESS].base_field() {
            return Err(anyhow!(
                "the witness polynomials must be over the base field"
            ));
        }
        if batches[COMMIT_INDEX_WITNESS].num_polys()
            != num_witness_columns + num_witness_randomizers
        {
            return Err(anyhow!(
                "invalid number of witness polynomials (got {}, want {})",
                batches[COMMIT_INDEX_WITNESS].num_polys(),
                num_witness_columns + num_witness_randomizers,
            ));
        }
        if batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].base_field() {
            return Err(anyhow!(
                "the permutation argument polynomials must not be over the base field"
            ));
        }
        if batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].num_polys()
            != num_permutation_accumulators + num_permutation_helpers
        {
            return Err(anyhow!(
                "invalid number of permutation argument polynomials (got {}, want {})",
                batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].num_polys(),
                num_permutation_accumulators + num_permutation_helpers,
            ));
        }
        if batches[COMMIT_INDEX_QUOTIENT].base_field() {
            return Err(anyhow!(
                "the polynomials in the quotient batch must not be over the base field"
            ));
        }
        if batches[COMMIT_INDEX_QUOTIENT].num_polys() != num_quotient_chunks + num_fri_randomizers {
            return Err(anyhow!(
                "invalid number of polynomials in the quotient batch (got {}, want {})",
                batches[COMMIT_INDEX_QUOTIENT].num_polys(),
                num_quotient_chunks + num_fri_randomizers,
            ));
        }

        for (_, gate_instances) in &self.gates {
            for instance in gate_instances {
                if instance.selector_index >= num_gate_selectors {
                    return Err(anyhow!(
                        "invalid selector index {} (the circuit has {} selectors)",
                        instance.selector_index,
                        num_gate_selectors
                    ));
                }
            }
        }

        let omega = Polynomial::<G>::domain_element2(1, degree_bound);
        let omega_inv = omega.invert_vartime().unwrap();

        let public_inputs: BTreeMap<Cell, F> = self
            .public_cells
            .iter()
            .map(|&cell| match proof.public_inputs().get(&cell) {
                Some(&value) => Ok((cell, value)),
                None => Err(anyhow!(
                    "the proof doesn't have an opening for public cell ({}, {})",
                    cell.row(),
                    cell.column()
                )),
            })
            .collect::<Result<_>>()?;

        let psi = public_cell_challenge::<F, G, H>(
            commitment.transcript_hash(COMMIT_INDEX_PERMUTATION_ARGUMENT + 1),
            &public_inputs,
        );
        let xi = H::challenge(
            *DST_XI,
            &[
                commitment.transcript_hash(COMMIT_INDEX_QUOTIENT + 1),
                encode_scalar(psi),
            ],
        );

        let points = inner_proof.points();
        for rotation in get_rotation_set(self.gates.iter().map(|(constraint, _)| constraint)) {
            let challenge = xi
                * if rotation < 0 { omega_inv } else { omega }
                    .pow_small_vartime(rotation.unsigned_abs());
            if !points.contains_key(&challenge) {
                return Err(anyhow!(
                    "the proof doesn't have an opening for the required rotation {}",
                    rotation
                ));
            }
        }

        inner_proof.verify(&self.pcs_config, commitment)?;

        let sigma: Vec<G> = {
            let offset = num_gate_selectors;
            (0..num_sigma_polynomials)
                .map(|i| points[&xi][offset + i])
                .collect()
        };

        let gate_constraint: G = {
            let selectors: Vec<G> = (0..num_gate_selectors).map(|i| points[&xi][i]).collect();
            let delta = H::challenge(
                *DST_DELTA,
                &[commitment.transcript_hash(COMMIT_INDEX_WITNESS + 1)],
            );
            let mut result = G::ZERO;
            let mut power = G::ONE;
            for (constraint, gate_instances) in &self.gates {
                for instance in gate_instances {
                    let constraint = constraint
                        .clone()
                        .remap_variables(instance.column_index as isize);
                    let substitution: BTreeMap<Variable, G> = constraint
                        .get_free_variables()
                        .into_iter()
                        .map(|variable| {
                            let offset = num_gate_selectors
                                + num_sigma_polynomials
                                + num_circuit_area_selectors;
                            let rotation = variable.rotation();
                            let challenge = xi
                                * if rotation < 0 { omega_inv } else { omega }
                                    .pow_small_vartime(rotation.unsigned_abs());
                            (
                                variable,
                                points[&challenge][offset + variable.column_index()],
                            )
                        })
                        .collect();
                    result += selectors[instance.selector_index]
                        * constraint.evaluate(&substitution)
                        * power;
                    power *= delta;
                }
            }
            result
        };

        let (permutation_accumulator, shifted_permutation_accumulator) = {
            let index = num_gate_selectors
                + num_sigma_polynomials
                + num_circuit_area_selectors
                + num_witness_columns
                + num_witness_randomizers;
            (points[&xi][index], points[&(xi * omega)][index])
        };
        let permutation_helpers: Vec<G> = {
            let offset = num_gate_selectors
                + num_sigma_polynomials
                + num_circuit_area_selectors
                + num_witness_columns
                + num_witness_randomizers
                + num_permutation_accumulators;
            (0..num_permutation_helpers)
                .map(|i| points[&xi][offset + i])
                .collect()
        };

        let beta = H::challenge(
            *DST_BETA,
            &[commitment.transcript_hash(COMMIT_INDEX_WITNESS + 1)],
        );
        let gamma = H::challenge(
            *DST_GAMMA,
            &[commitment.transcript_hash(COMMIT_INDEX_WITNESS + 1)],
        );

        let witness_columns: Vec<G> = {
            let offset = num_gate_selectors + num_sigma_polynomials + num_circuit_area_selectors;
            (0..self.num_columns)
                .map(|i| points[&xi][offset + i])
                .collect()
        };

        let circuit_area_selector = points[&xi][num_gate_selectors + num_sigma_polynomials];

        let (permutation_helper_constraints, permutation_recurrence_constraint) = {
            let helper_constraints: Vec<G> = self
                .permuted_columns
                .iter()
                .zip(permutation_helpers.iter().zip(sigma))
                .map(|(&column, (&helper, sigma))| {
                    let generator_power = F::MULTIPLICATIVE_GENERATOR.pow_small_vartime(column);
                    let witness_column = witness_columns[column];
                    (helper
                        * (witness_column + beta * generator_power * xi + gamma)
                        * (witness_column + beta * sigma + gamma)
                        + beta * (xi * generator_power - sigma))
                        * circuit_area_selector
                })
                .collect();
            let recurrence_constraint = (shifted_permutation_accumulator
                - permutation_accumulator
                - permutation_helpers.into_iter().sum::<G>())
                * circuit_area_selector;
            (helper_constraints, recurrence_constraint)
        };

        let quotient: G = {
            let offset = num_gate_selectors
                + num_sigma_polynomials
                + num_circuit_area_selectors
                + num_witness_columns
                + num_witness_randomizers
                + num_permutation_accumulators
                + num_permutation_helpers;
            let stride = self.get_quotient_stride()?;
            (0..num_quotient_chunks)
                .map(|i| points[&xi][offset + i] * xi.pow_small(i * stride))
                .sum()
        };
        let zero = xi.pow_small(degree_bound) - G::ONE;

        let alpha = H::challenge(
            *DST_ALPHA,
            &[
                commitment.transcript_hash(COMMIT_INDEX_PERMUTATION_ARGUMENT + 1),
                encode_scalar(psi),
            ],
        );

        let permutation_start_anchor_constraint =
            permutation_accumulator * lagrange0(xi, degree_bound);
        let permutation_end_anchor_constraint = permutation_accumulator
            * lagrange0(
                xi * omega_inv.pow_small_vartime(self.num_rows),
                degree_bound,
            );

        let public_cell_constraint: G = {
            let rows: Vec<usize> = public_inputs
                .keys()
                .map(Cell::row)
                .collect::<BTreeSet<usize>>()
                .into_iter()
                .collect();
            let mut lagrange: Vec<G> = rows
                .iter()
                .map(|&row| G::from(degree_bound as u64) * (xi - omega.pow_small_vartime(row)))
                .collect();
            G::invert_batch(lagrange.as_mut_slice());
            let lagrange: BTreeMap<usize, G> = rows
                .iter()
                .zip(lagrange)
                .map(|(&row, inverse)| (row, zero * omega.pow_small_vartime(row) * inverse))
                .collect();
            public_inputs
                .iter()
                .map(|(cell, &value)| {
                    psi.pow_small(cell.column())
                        * lagrange[&cell.row()]
                        * (witness_columns[cell.column()] - G::from(value))
                })
                .sum()
        };

        let full_constraint = {
            let mut power = alpha;
            let mut result = gate_constraint + power * permutation_start_anchor_constraint;
            power *= alpha;
            result += power * permutation_end_anchor_constraint;
            power *= alpha;
            for constraint in permutation_helper_constraints {
                result += power * constraint;
                power *= alpha;
            }
            result += power * permutation_recurrence_constraint;
            power *= alpha;
            result += power * public_cell_constraint;
            result
        };
        if full_constraint != quotient * zero {
            return Err(anyhow!("constraint violation"));
        }

        Ok(public_inputs)
    }

    /// Serializes this compressed circuit to a [`CompressedCircuit`](`proto::CompressedCircuit`)
    /// protobuf.
    pub fn to_proto(&self) -> proto::CompressedCircuit {
        proto::CompressedCircuit {
            hash_backend: Some(prost_types::Any::from_msg(&H::ProtoTag::default()).unwrap()),
            num_rows: self.num_rows as u64,
            num_columns: self.num_columns as u64,
            blinded: self.blinded,
            pcs_config: Some(pcs_config_to_proto(&self.pcs_config)),
            gates: self
                .gates
                .iter()
                .map(|(constraint, instances)| proto::Gate {
                    constraint: Some(constraint.to_proto()),
                    instances: instances
                        .iter()
                        .map(|instance| proto::GateInstance {
                            column_index: instance.column_index as u64,
                            selector_index: instance.selector_index as u64,
                        })
                        .collect(),
                })
                .collect(),
            permuted_columns: self
                .permuted_columns
                .iter()
                .map(|&column| column as u64)
                .collect(),
            public_cells: self
                .public_cells
                .iter()
                .map(|cell| proto::PublicCell {
                    row_index: cell.row() as u64,
                    column_index: cell.column() as u64,
                })
                .collect(),
            circuit_commitment: utils::store_hash(self.circuit_commitment),
        }
    }

    /// Deserializes a compressed circuit from a
    /// [`CompressedCircuit`](`proto::CompressedCircuit`) protobuf.
    pub fn from_proto(proto: &proto::CompressedCircuit) -> Result<Self> {
        match &proto.hash_backend {
            Some(hash_backend) => {
                hash_backend.to_msg::<H::ProtoTag>().map_err(|_| {
                    anyhow!(
                        "incorrect hash backend (got {}, want {})",
                        hash_backend.type_url,
                        H::ProtoTag::type_url()
                    )
                })?;
                Ok(())
            }
            None => Err(anyhow!("hash backend not specified")),
        }?;

        let num_rows = usize::try_from(proto.num_rows)?;
        let num_columns = usize::try_from(proto.num_columns)?;
        let permuted_columns: Vec<usize> = proto
            .permuted_columns
            .iter()
            .map(|&column| {
                let column = usize::try_from(column)?;
                if column >= num_columns {
                    return Err(anyhow!(
                        "invalid permuted column {column} (the circuit has {num_columns} columns)"
                    ));
                }
                Ok(column)
            })
            .collect::<Result<BTreeSet<usize>>>()?
            .into_iter()
            .collect();

        let pcs_config = match &proto.pcs_config {
            Some(proto) => pcs_config_from_proto::<G>(proto),
            None => Err(anyhow!("missing PCS settings")),
        }?;

        let degree_bound = pcs_config.degree_bound;
        if degree_bound < num_rows {
            return Err(anyhow!(
                "the degree bound {} is lower than the number of rows {}",
                degree_bound,
                num_rows
            ));
        }

        let gates: BTreeMap<Constraint<F>, BTreeSet<GateInstance>> = proto
            .gates
            .iter()
            .map(|gate| {
                let constraint = match &gate.constraint {
                    Some(constraint) => Constraint::from_proto(constraint),
                    None => Err(anyhow!("missing gate constraint")),
                }?;
                let max_column_index = constraint.get_max_column_index();
                Ok((
                    constraint,
                    gate.instances
                        .iter()
                        .map(|instance| {
                            let column_index = usize::try_from(instance.column_index)?;
                            if column_index
                                .checked_add(max_column_index)
                                .is_none_or(|last_column| last_column >= num_columns)
                            {
                                return Err(anyhow!(
                                    "invalid gate placement: column {} + {} overflows",
                                    column_index,
                                    max_column_index
                                ));
                            }
                            let selector_index = usize::try_from(instance.selector_index)?;
                            Ok(GateInstance {
                                column_index,
                                selector_index,
                            })
                        })
                        .collect::<Result<_>>()?,
                ))
            })
            .collect::<Result<_>>()?;
        let gates: Vec<(Constraint<F>, Vec<GateInstance>)> = gates
            .into_iter()
            .map(|(constraint, instances)| (constraint, instances.into_iter().collect()))
            .collect();

        let public_cells: BTreeSet<Cell> = proto
            .public_cells
            .iter()
            .map(|cell| {
                let row_index = usize::try_from(cell.row_index)?;
                let column_index = usize::try_from(cell.column_index)?;
                if row_index < num_rows && column_index < num_columns {
                    Ok(Cell::new(row_index, column_index))
                } else {
                    Err(anyhow!(
                        "invalid public cell ({}, {})",
                        row_index,
                        column_index
                    ))
                }
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            num_rows,
            num_columns,
            blinded: proto.blinded,
            pcs_config,
            gates,
            permuted_columns,
            public_cells,
            circuit_commitment: utils::load_hash(proto.circuit_commitment.as_slice())?,
            _data: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::var;
    use crate::utils::block_on;
    use crate::witness::WitnessView;
    use starkom_bluesky::{Scalar as BS, from_const};
    use starkom_goldilocks::{GL, GL4};
    use starkom_pcs::hash::{Keccak256Hash, Sha2Hash};

    fn parse_hash(s: &'static str) -> H256 {
        s.parse().unwrap()
    }

    #[inline]
    fn cell(row: usize, column: usize) -> Cell {
        Cell::new(row, column)
    }

    #[test]
    fn test_circuit_area_selector_without_padding() {
        assert_eq!(
            make_circuit_area_selector::<GL>(8, 8).coefficients(),
            [GL::from_const(1)]
        );
    }

    #[test]
    fn test_circuit_area_selector_with_one_padding_row() {
        assert_eq!(
            make_circuit_area_selector::<GL>(7, 8).coefficients(),
            [GL::from_const(0xfffffeff00000101), GL::from_const(1)]
        );
    }

    #[test]
    fn test_circuit_area_selector_with_three_padding_rows() {
        assert_eq!(
            make_circuit_area_selector::<GL>(5, 8).coefficients(),
            [
                GL::from_const(0xfffeffff00000001),
                GL::from_const(0xfffffeff01000100),
                GL::from_const(0x0000feffff000100),
                GL::from_const(1),
            ]
        );
    }

    #[test]
    fn test_circuit_area_selector_with_one_circuit_row() {
        assert_eq!(
            make_circuit_area_selector::<GL>(1, 8).coefficients(),
            [GL::from_const(1); 8]
        );
    }

    #[test]
    fn test_circuit_area_selector_in_extension_field() {
        assert_eq!(
            make_circuit_area_selector::<GL4>(5, 8).coefficients(),
            [
                GL4::from_const(0xfffeffff00000001),
                GL4::from_const(0xfffffeff01000100),
                GL4::from_const(0x0000feffff000100),
                GL4::from_const(1),
            ]
        );
    }

    // This function tests the circuit from Vitalik's PLONK tutorial,
    // https://vitalik.eth.limo/general/2019/09/22/plonk.html#how-plonk-works.
    fn test_vitalik_circuit_impl<F: Field, G: Field256<BaseField = F>, H: Hasher<G> + 'static>(
        canonicalize_constraints: bool,
        blowup_log2: usize,
        blind: bool,
        expected_degree_bound: usize,
        expected_num_polys: usize,
        commitment: H256,
    ) -> Result<()> {
        let mut builder = CircuitBuilder::<F, G>::default();
        builder.add_gate(0, (var(0) ^ 2) - var(1));
        builder.connect(cell(0, 0).into(), cell(1, 0).into());
        builder.connect(cell(0, 1).into(), cell(1, 1).into());
        builder.add_gate(1, var(0) * var(1) + var(0) + 5 - var(2));
        builder.connect(cell(0, 0).into(), cell(2, 0).into());
        builder.connect(cell(1, 2).into(), cell(2, 1).into());
        builder.add_gate(2, Constraint::nop());
        builder.declare_public_cells([cell(2, 0), cell(2, 1)]);
        let circuit = builder.build(CircuitOptions {
            canonicalize_constraints,
            blowup_log2,
            blind,
            ..CircuitOptions::default()
        })?;
        assert_eq!(circuit.num_rows(), 3);
        assert_eq!(circuit.pcs_config().degree_bound, expected_degree_bound);
        assert_eq!(circuit.num_columns(), 3);
        assert_eq!(circuit.pcs_config().blowup_log2, blowup_log2);
        assert_eq!(circuit.is_blinded(), blind);
        assert_eq!(circuit.num_gates(), 3);
        assert_eq!(circuit.get_max_gate_degree(), 2);
        let mut witness = circuit.make_witness();
        assert_eq!(witness.num_rows(), 3);
        assert_eq!(witness.degree_bound(), expected_degree_bound);
        assert_eq!(witness.num_columns(), 3);
        witness.set(cell(0, 0), 3u8.into());
        witness.set(cell(0, 1), 9u8.into());
        witness.set(cell(1, 0), 3u8.into());
        witness.set(cell(1, 1), 9u8.into());
        witness.set(cell(1, 2), 35u8.into());
        witness.set(cell(2, 0), 3u8.into());
        witness.set(cell(2, 1), 35u8.into());
        assert!(circuit.check_witness(&witness).is_ok());
        let proof = block_on(circuit.prove::<H>(witness, &circuit.default_proof_options()))?;
        assert_eq!(proof.pcs_config().degree_bound, expected_degree_bound);
        assert_eq!(proof.pcs_config().blowup_log2, blowup_log2);
        assert_eq!(
            proof.pcs_config().extended_domain_size(),
            expected_degree_bound << blowup_log2
        );
        assert_eq!(proof.num_polys(), expected_num_polys);
        let circuit = circuit.to_compressed();
        assert_eq!(circuit.commitment(), commitment);
        let public_inputs = circuit.verify(&proof)?;
        assert_eq!(public_inputs[&cell(2, 0)], 3u8.into());
        assert_eq!(public_inputs[&cell(2, 1)], 35u8.into());
        Ok(())
    }

    #[test]
    fn test_vitalik_circuit_bluesky_sha2_blowup_2() {
        let c = parse_hash("0xa50d56f230b7d6aa3fad7d4155aeb9f81c1466209d744d0fbda7b899eccb6a85");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(false, 1, false, 4, 17, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(true, 1, false, 4, 17, c).is_ok()
        );
        let c = parse_hash("0x16f60a492dfd369df3251b8458c2e2c2db7920159f97f91e9387ac9109be1216");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(false, 1, true, 512, 22, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(true, 1, true, 512, 22, c).is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_goldilocks_sha2_blowup_2() {
        let c = parse_hash("0xecae9813182a1afce0664ecfd0263989aad15f0df9fa15e90e58dcf0b34c32da");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(false, 1, false, 4, 17, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(true, 1, false, 4, 17, c).is_ok()
        );
        let c = parse_hash("0x05cc4459c489ac02cf616fa23f901517a70832ed76b6fe12d59848d8c567ac9d");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(false, 1, true, 512, 23, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(true, 1, true, 512, 23, c).is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_bluesky_keccak256_blowup_2() {
        let c = parse_hash("0x2fdb065db07faf4e0f3e870f3ca5fa071d4cf723f0ec4cf7e166548c1c7459a6");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(false, 1, false, 4, 17, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(true, 1, false, 4, 17, c)
                .is_ok()
        );
        let c = parse_hash("0x61e3a1f2a5871210932b70796a30f1f2b42f997e4fc64a1be1526669d750157f");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(false, 1, true, 512, 22, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(true, 1, true, 512, 22, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_goldilocks_keccak256_blowup_2() {
        let c = parse_hash("0x1cfdf49a4ad9c04773c4128e36c829ee6d56f3346da61a007455db3eca87fae6");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(false, 1, false, 4, 17, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(true, 1, false, 4, 17, c)
                .is_ok()
        );
        let c = parse_hash("0x0f32b46f58f296a63ea54359febca3efa335e067f3684acf738d6a6cea02eb40");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(false, 1, true, 512, 23, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(true, 1, true, 512, 23, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_bluesky_sha2_blowup_4() {
        let c = parse_hash("0x2eddc3df755eeeff8491387aa63c6c550b3a812fb01b203ccd0d73a503cde9fc");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(false, 2, false, 4, 17, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(true, 2, false, 4, 17, c).is_ok()
        );
        let c = parse_hash("0x200cef566677a060c9f15f362c8781dce296378679afdaab276fe1e88eba8e5e");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(false, 2, true, 256, 22, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(true, 2, true, 256, 22, c).is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_goldilocks_sha2_blowup_4() {
        let c = parse_hash("0x0cb0571df8b19c5167198e7b67641235ab4305c4decc42e1e533d6ec0ab30b01");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(false, 2, false, 4, 17, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(true, 2, false, 4, 17, c).is_ok()
        );
        let c = parse_hash("0xbc3e61e2978a32bd6f86b854996fbb8715b168e626057a83b0f7852748f855f4");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(false, 2, true, 256, 23, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(true, 2, true, 256, 23, c).is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_bluesky_keccak256_blowup_4() {
        let c = parse_hash("0x74e0e2cbaf2170be82b0bc2f1d407f1ce6e38d531c427a7bf31be193f5e5257a");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(false, 2, false, 4, 17, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(true, 2, false, 4, 17, c)
                .is_ok()
        );
        let c = parse_hash("0x45efd757aafb36e57a314e4a6dbdff5369efb91502572e56a5f4c2f5177d4609");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(false, 2, true, 256, 22, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(true, 2, true, 256, 22, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_goldilocks_keccak256_blowup_4() {
        let c = parse_hash("0x808cb587d04173c9993e688ff4c9bbd481028c9e63cb7c2597bd231b89c5a977");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(false, 2, false, 4, 17, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(true, 2, false, 4, 17, c)
                .is_ok()
        );
        let c = parse_hash("0x5cb54f90aadb74457d408440173ecdf4cd16f3f299279f841a0869f0e09fb907");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(false, 2, true, 256, 23, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(true, 2, true, 256, 23, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_bluesky_sha2_blowup_8() {
        let c = parse_hash("0x8645a6a5c02132e38660559175a2f44645670d6ce2e681224dda072c69621b0e");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(false, 3, false, 4, 17, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(true, 3, false, 4, 17, c).is_ok()
        );
        let c = parse_hash("0xa8d9eb51b1e0141c02a57ec5add4670fe71a190e5d240821a7ab2cee2136ed91");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(false, 3, true, 128, 25, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Sha2Hash<BS>>(true, 3, true, 128, 25, c).is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_goldilocks_sha2_blowup_8() {
        let c = parse_hash("0x6fcdfcb37af00d5698120b5c79a417063daed0173f1a95cf27b28afca3f03f02");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(false, 3, false, 4, 17, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(true, 3, false, 4, 17, c).is_ok()
        );
        let c = parse_hash("0x320ee599700518a094554a1f265dbeed5ce01748d098cbcf578994565f6d26cb");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(false, 3, true, 128, 26, c).is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(true, 3, true, 128, 26, c).is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_bluesky_keccak256_blowup_8() {
        let c = parse_hash("0xf7df798f43941cbb9b65dea803848702fa8c6ab71946c35fee2269d9a040443a");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(false, 3, false, 4, 17, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(true, 3, false, 4, 17, c)
                .is_ok()
        );
        let c = parse_hash("0x77b9f0d57c534ef83c8cf4e482646d261eb484f6f3caa63e360143aaaf8634c3");
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(false, 3, true, 128, 25, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<BS, BS, Keccak256Hash<BS>>(true, 3, true, 128, 25, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_goldilocks_keccak256_blowup_8() {
        let c = parse_hash("0x6668ecb9015d90696479cc2a26336e0cb25014a44ad35df7f03f515b3d92536b");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(false, 3, false, 4, 17, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(true, 3, false, 4, 17, c)
                .is_ok()
        );
        let c = parse_hash("0x72b40757e032e6661a4cdbe848ab66cad8f59f9c5bd0e8d2bc10842b6f258f19");
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(false, 3, true, 128, 26, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_impl::<GL, GL4, Keccak256Hash<GL4>>(true, 3, true, 128, 26, c)
                .is_ok()
        );
    }

    /// A slight variation of Vitalik's circuit. This one proves knowledge of three numbers x, y,
    /// and z such that x^3 + xy + 5 = z. Valid combinations are (3, 4, 44) and (4, 3, 81).
    fn test_vitalik_circuit_variation<
        F: Field,
        G: Field256<BaseField = F>,
        H: Hasher<G> + 'static,
    >(
        canonicalize_constraints: bool,
        blowup_log2: usize,
        blind: bool,
        expected_degree_bound: usize,
        expected_num_polys: usize,
        commitment: H256,
    ) -> Result<()> {
        let mut builder = CircuitBuilder::<F, G>::default();
        builder.add_gate(0, (var(0) ^ 2) - var(1));
        let x = cell(0, 0);
        let square = cell(0, 1);
        builder.add_gate(1, var(0) * var(1) - var(2));
        builder.connect(x.into(), cell(1, 0).into());
        let y = cell(1, 1);
        let mul = cell(1, 2);
        builder.add_gate(2, var(0) * var(1) + var(2) + 5 - var(3));
        builder.connect(x.into(), cell(2, 0).into());
        builder.connect(square.into(), cell(2, 1).into());
        builder.connect(mul.into(), cell(2, 2).into());
        let result = cell(2, 3);
        let x_out = cell(3, 0);
        builder.connect(x.into(), x_out.into());
        let y_out = cell(3, 1);
        builder.connect(y.into(), y_out.into());
        let result_out = cell(3, 2);
        builder.connect(result.into(), result_out.into());
        builder.declare_public_cells([x_out, y_out, result_out]);
        let circuit = builder.build(CircuitOptions {
            canonicalize_constraints,
            blowup_log2,
            blind,
            ..CircuitOptions::default()
        })?;
        assert_eq!(circuit.num_rows(), 4);
        assert_eq!(circuit.pcs_config().degree_bound, expected_degree_bound);
        assert_eq!(circuit.num_columns(), 4);
        assert_eq!(circuit.pcs_config().blowup_log2, blowup_log2);
        assert_eq!(circuit.is_blinded(), blind);
        assert_eq!(circuit.num_gates(), 3);
        assert_eq!(circuit.get_max_gate_degree(), 2);
        let mut witness = circuit.make_witness();
        assert_eq!(witness.num_rows(), 4);
        assert_eq!(witness.degree_bound(), expected_degree_bound);
        assert_eq!(witness.num_columns(), 4);
        witness.set(cell(0, 0), 3u8.into());
        witness.set(cell(0, 1), 9u8.into());
        witness.set(cell(1, 0), 3u8.into());
        witness.set(cell(1, 1), 4u8.into());
        witness.set(cell(1, 2), 12u8.into());
        witness.set(cell(2, 0), 3u8.into());
        witness.set(cell(2, 1), 9u8.into());
        witness.set(cell(2, 2), 12u8.into());
        witness.set(cell(2, 3), 44u8.into());
        witness.set(cell(3, 0), 3u8.into());
        witness.set(cell(3, 1), 4u8.into());
        witness.set(cell(3, 2), 44u8.into());
        assert!(circuit.check_witness(&witness).is_ok());
        let proof = block_on(circuit.prove::<H>(witness, &circuit.default_proof_options()))?;
        assert_eq!(proof.pcs_config().degree_bound, expected_degree_bound);
        assert_eq!(proof.pcs_config().blowup_log2, blowup_log2);
        assert_eq!(
            proof.pcs_config().extended_domain_size(),
            expected_degree_bound << blowup_log2
        );
        assert_eq!(proof.num_polys(), expected_num_polys);
        let circuit = circuit.to_compressed();
        assert_eq!(circuit.commitment(), commitment);
        let public_inputs = circuit.verify(&proof)?;
        assert_eq!(public_inputs[&x_out], 3u8.into());
        assert_eq!(public_inputs[&y_out], 4u8.into());
        assert_eq!(public_inputs[&result_out], 44u8.into());
        Ok(())
    }

    #[test]
    fn test_vitalik_circuit_variation_bluesky_blowup_2() {
        let c = parse_hash("0x14663a22fd17d00655866bc603dc22665a44c462944b02e944cc5c92066d353b");
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(false, 1, false, 4, 20, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(true, 1, false, 4, 20, c)
                .is_ok()
        );
        let c = parse_hash("0xbd9a36bfc8985cd0bea8737773f2611ef045d4360b2818dc6a10729e58bb62c1");
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(false, 1, true, 512, 25, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(true, 1, true, 512, 25, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_variation_goldilocks_blowup_2() {
        let c = parse_hash("0x2424fd36f2070b3236830ea5e1e7a45fcf432f4b92f00b216566c6f604f6148d");
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(false, 1, false, 4, 20, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(true, 1, false, 4, 20, c)
                .is_ok()
        );
        let c = parse_hash("0xc1cded7d04e31b9aa1340d4883395b634eb2e5593eaba98c3c57ab686cdaead8");
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(false, 1, true, 512, 25, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(true, 1, true, 512, 25, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_variation_bluesky_blowup_4() {
        let c = parse_hash("0xb1ddc8f1c8e08467da59ba69a419315dff00e34574eed905045f97252194c1d6");
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(false, 2, false, 4, 20, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(true, 2, false, 4, 20, c)
                .is_ok()
        );
        let c = parse_hash("0x968a8b32257b2a6a25e6be8a6989da592dcb3792326f1d3d546a176a230757d1");
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(false, 2, true, 256, 25, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<BS, BS, Sha2Hash<BS>>(true, 2, true, 256, 25, c)
                .is_ok()
        );
    }

    #[test]
    fn test_vitalik_circuit_variation_goldilocks_blowup_4() {
        let c = parse_hash("0xc98a1aa48a73f5a483e70f3b28987d8881f1defa4e975dbbbbf6c9feb6b3c2e0");
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(false, 2, false, 4, 20, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(true, 2, false, 4, 20, c)
                .is_ok()
        );
        let c = parse_hash("0x99b72751f89e039dd11844218aa9404ab111f88e938bd8b759f7c972082ca028");
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(false, 2, true, 256, 25, c)
                .is_ok()
        );
        assert!(
            test_vitalik_circuit_variation::<GL, GL4, Sha2Hash<GL4>>(true, 2, true, 256, 25, c)
                .is_ok()
        );
    }

    fn vitalik_circuit_options() -> CircuitOptions {
        CircuitOptions {
            canonicalize_constraints: false,
            blowup_log2: 1,
            blind: false,
            ..CircuitOptions::default()
        }
    }

    fn build_vitalik_circuit() -> Circuit<BS, BS> {
        build_vitalik_circuit_with_options(vitalik_circuit_options())
    }

    fn build_vitalik_circuit_with_options(options: CircuitOptions) -> Circuit<BS, BS> {
        build_generic_vitalik_circuit(options)
    }

    /// Builds Vitalik's circuit over any field.
    fn build_generic_vitalik_circuit<F: Field, G: Field256<BaseField = F>>(
        options: CircuitOptions,
    ) -> Circuit<F, G> {
        let mut builder = CircuitBuilder::<F, G>::default();
        builder.add_gate(0, (var(0) ^ 2) - var(1));
        builder.connect(cell(0, 0).into(), cell(1, 0).into());
        builder.connect(cell(0, 1).into(), cell(1, 1).into());
        builder.add_gate(1, var(0) * var(1) + var(0) + 5 - var(2));
        builder.connect(cell(0, 0).into(), cell(2, 0).into());
        builder.connect(cell(1, 2).into(), cell(2, 1).into());
        builder.add_gate(2, Constraint::nop());
        builder.declare_public_cells([cell(2, 0), cell(2, 1)]);
        builder.build(options).unwrap()
    }

    #[test]
    fn test_check_witness_detects_wrong_number_of_rows() {
        let circuit = build_vitalik_circuit();
        let witness = Witness::new(4, 3, circuit.pcs_config().degree_bound);
        let error = circuit.check_witness(&witness).unwrap_err();
        assert!(error.to_string().contains("wrong number of rows"));
    }

    #[test]
    fn test_check_witness_detects_wrong_number_of_columns() {
        let circuit = build_vitalik_circuit();
        let witness = Witness::new(3, 4, circuit.pcs_config().degree_bound);
        let error = circuit.check_witness(&witness).unwrap_err();
        assert!(error.to_string().contains("wrong number of columns"));
    }

    #[test]
    fn test_check_witness_detects_wrong_degree_bound() {
        let circuit = build_vitalik_circuit();
        let witness = Witness::new(3, 3, circuit.pcs_config().degree_bound * 2);
        let error = circuit.check_witness(&witness).unwrap_err();
        assert!(error.to_string().contains("incorrect degree bound"));
    }

    #[test]
    fn test_check_witness_detects_gate_constraint_violation() {
        let circuit = build_vitalik_circuit();
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), from_const(3));
        witness.set(cell(0, 1), from_const(10));
        witness.set(cell(1, 0), from_const(3));
        witness.set(cell(1, 1), from_const(9));
        witness.set(cell(1, 2), from_const(35));
        witness.set(cell(2, 0), from_const(3));
        witness.set(cell(2, 1), from_const(35));
        let error = circuit.check_witness(&witness).unwrap_err();
        assert!(error.to_string().contains("gate constraint"));
    }

    #[test]
    fn test_check_witness_detects_direct_wire_constraint_violation() {
        let circuit = build_vitalik_circuit();
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), from_const(3));
        witness.set(cell(0, 1), from_const(9));
        witness.set(cell(1, 0), from_const(4));
        witness.set(cell(1, 1), from_const(9));
        witness.set(cell(1, 2), from_const(45));
        witness.set(cell(2, 0), from_const(3));
        witness.set(cell(2, 1), from_const(45));
        let error = circuit.check_witness(&witness).unwrap_err();
        assert!(error.to_string().contains("wire constraint violated"));
    }

    #[test]
    fn test_check_witness_detects_transitive_wire_constraint_violation() {
        let circuit = build_vitalik_circuit();
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), from_const(3));
        witness.set(cell(0, 1), from_const(9));
        witness.set(cell(1, 0), from_const(3));
        witness.set(cell(1, 1), from_const(9));
        witness.set(cell(1, 2), from_const(35));
        witness.set(cell(2, 0), from_const(99));
        witness.set(cell(2, 1), from_const(35));
        let error = circuit.check_witness(&witness).unwrap_err();
        assert!(error.to_string().contains("wire constraint violated"));
    }

    fn prove_vitalik_circuit() -> (
        CompressedCircuit<BS, BS, Sha2Hash<BS>>,
        Proof<BS, BS, Sha2Hash<BS>>,
    ) {
        prove_vitalik_circuit_with_options(vitalik_circuit_options())
    }

    fn prove_vitalik_circuit_with_options(
        options: CircuitOptions,
    ) -> (
        CompressedCircuit<BS, BS, Sha2Hash<BS>>,
        Proof<BS, BS, Sha2Hash<BS>>,
    ) {
        prove_generic_vitalik_circuit(options)
    }

    /// Returns a valid witness for Vitalik's circuit, proving that 3 is a solution of
    /// `x^3 + x + 5 = 35`.
    fn make_vitalik_witness<F: Field, G: Field256<BaseField = F>>(
        circuit: &Circuit<F, G>,
    ) -> Witness<F> {
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), 3u8.into());
        witness.set(cell(0, 1), 9u8.into());
        witness.set(cell(1, 0), 3u8.into());
        witness.set(cell(1, 1), 9u8.into());
        witness.set(cell(1, 2), 35u8.into());
        witness.set(cell(2, 0), 3u8.into());
        witness.set(cell(2, 1), 35u8.into());
        witness
    }

    /// Builds Vitalik's circuit over any field and proves it with a valid witness and the default
    /// proof options of the circuit.
    fn prove_generic_vitalik_circuit<
        F: Field,
        G: Field256<BaseField = F>,
        H: Hasher<G> + 'static,
    >(
        options: CircuitOptions,
    ) -> (CompressedCircuit<F, G, H>, Proof<F, G, H>) {
        let circuit = build_generic_vitalik_circuit::<F, G>(options);
        let proof = block_on(circuit.prove(
            make_vitalik_witness(&circuit),
            &circuit.default_proof_options(),
        ))
        .unwrap();
        (circuit.to_compressed(), proof)
    }

    #[test]
    fn test_public_cells_are_proven() {
        let (circuit, proof) = prove_vitalik_circuit();
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    #[test]
    fn test_tampered_public_cell_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        proof.public_inputs.insert(cell(2, 1), from_const(36));
        assert!(circuit.verify(&proof).is_err());
    }

    #[test]
    fn test_missing_public_cell_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        proof.public_inputs.remove(&cell(2, 1));
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("doesn't have an opening for public cell")
        );
    }

    /// Builds the circuit of the forgery tests: it proves `x^2 = y` on the first row, where both
    /// `x` and `y` are public, and has two more public cells on the second row, which is
    /// unconstrained.
    fn build_forgery_circuit() -> Circuit<BS, BS> {
        let mut builder = CircuitBuilder::<BS, BS>::default();
        builder.add_gate(0, (var(0) ^ 2) - var(1));
        builder.declare_public_cells([cell(0, 0), cell(0, 1), cell(1, 0), cell(1, 1)]);
        builder.build(vitalik_circuit_options()).unwrap()
    }

    /// Plays a malicious prover that learns the challenges before choosing one of the public
    /// inputs, the one of cell (0, 0), and returns the resulting proof.
    ///
    /// The two witness columns are constant and equal to `x` and `y`, while `claims` are the values
    /// claimed for the other public cells: (0, 1), (1, 0), and (1, 1), respectively. None of them
    /// needs to be consistent.
    ///
    /// The permutation argument and the quotient are zero, so the final algebraic check passes if
    /// and only if all the other constraints add up to zero at `xi`:
    ///
    ///   L_0 * (x^2 - y) + alpha^4 * (
    ///     L_0 * ((x - v) + psi * (y - claims[0])) +
    ///     L_1 * ((x - claims[1]) + psi * (y - claims[2]))
    ///   ) = 0
    ///
    /// with `L_i` being the Lagrange basis of the i-th row at `xi`. The prover solves that for `v`,
    /// the value that it then claims for cell (0, 0), using the challenges that it would get if
    /// they weren't bound to the public inputs: `alpha` and `xi` are derived from the Merkle roots
    /// alone, and `psi` is derived for a placeholder value of cell (0, 0).
    ///
    /// The proof is opened at both the unbound `xi` and the one bound to the final public inputs,
    /// so it always gets to the algebraic check no matter which one the verifier uses.
    fn forge(
        circuit: &Circuit<BS, BS>,
        x: BS,
        y: BS,
        claims: [BS; 3],
    ) -> Proof<BS, BS, Sha2Hash<BS>> {
        type H = Sha2Hash<BS>;
        let constant = |value: BS| Polynomial::with_coefficients(vec![value]);
        let num_quotient_chunks = circuit
            .as_compressed::<H>()
            .get_num_quotient_chunks()
            .unwrap();
        let mut public_inputs = BTreeMap::from([
            (cell(0, 0), x),
            (cell(0, 1), claims[0]),
            (cell(1, 0), claims[1]),
            (cell(1, 1), claims[2]),
        ]);

        let mut committer = circuit.make_committer::<H>();
        committer.add_base_batch(vec![constant(x), constant(y)]);
        committer.add_batch(vec![constant(BS::ZERO)]);
        let constraint_hash = committer.transcript_hash();
        let psi = public_cell_challenge::<BS, BS, H>(constraint_hash, &public_inputs);
        let alpha: BS = H::challenge(*DST_ALPHA, &[constraint_hash]);
        committer.add_batch(vec![constant(BS::ZERO); num_quotient_chunks]);
        let quotient_hash = committer.transcript_hash();
        let xi: BS = H::challenge(*DST_XI, &[quotient_hash]);

        let degree_bound = circuit.pcs_config.degree_bound;
        let omega = Polynomial::<BS>::domain_element2(1, degree_bound);
        let lagrange_ratio = lagrange0(xi * omega.invert_unwrap(), degree_bound)
            * lagrange0(xi, degree_bound).invert_unwrap();
        let v = x
            + psi * (y - claims[0])
            + lagrange_ratio * ((x - claims[1]) + psi * (y - claims[2]))
            + (x * x - y) * alpha.pow_small(4).invert_unwrap();
        public_inputs.insert(cell(0, 0), v);

        let psi = public_cell_challenge::<BS, BS, H>(constraint_hash, &public_inputs);
        let bound_xi: BS = H::challenge(*DST_XI, &[quotient_hash, encode_scalar(psi)]);
        let points = BTreeSet::from([xi, xi * omega, bound_xi, bound_xi * omega]);
        let (commitment, prover) = committer.commit();
        let pcs_config = circuit.proof_pcs_config::<H>(&circuit.default_proof_options());
        Proof {
            public_inputs,
            commitment,
            inner_proof: block_on(prover.prove(&pcs_config, points)).unwrap(),
            _data: PhantomData,
        }
    }

    /// Checks that a proof by [`forge`] is rejected.
    ///
    /// This checks the error message because a forged proof is well-formed: it must fail the final
    /// algebraic check, any other error means that [`forge`] is out of date.
    fn test_forgery_impl(x: u64, y: u64, claims: [u64; 3]) {
        let circuit = build_forgery_circuit();
        let proof = forge(
            &circuit,
            from_const(x),
            from_const(y),
            claims.map(from_const),
        );
        let error = circuit
            .to_compressed::<Sha2Hash<BS>>()
            .verify(&proof)
            .unwrap_err();
        assert!(error.to_string().contains("constraint violation"));
    }

    /// The gate is violated and the forged public input, which depends on `alpha` only, makes up
    /// for it.
    #[test]
    fn test_forgery_with_alpha_is_rejected() {
        test_forgery_impl(3, 10, [10, 3, 10]);
    }

    /// The value claimed for cell (0, 1) is wrong and the forged public input, which is on the same
    /// row and depends on `psi` only, makes up for it.
    #[test]
    fn test_forgery_with_psi_is_rejected() {
        test_forgery_impl(3, 9, [10, 3, 9]);
    }

    /// The value claimed for cell (1, 0) is wrong and the forged public input, which is in the
    /// same column and depends on `xi` only, makes up for it.
    #[test]
    fn test_forgery_with_xi_is_rejected() {
        test_forgery_impl(3, 9, [9, 4, 9]);
    }

    #[test]
    fn test_wrong_circuit_batch_size_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_CIRCUIT].num_polys -= 1;
        commitment.batches[COMMIT_INDEX_WITNESS].num_polys += 1;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid number of circuit polynomials")
        );
    }

    #[test]
    fn test_wrong_witness_batch_size_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_WITNESS].num_polys -= 1;
        commitment.batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].num_polys += 1;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid number of witness polynomials")
        );
    }

    #[test]
    fn test_wrong_permutation_argument_batch_size_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].num_polys -= 1;
        commitment.batches[COMMIT_INDEX_QUOTIENT].num_polys += 1;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid number of permutation argument polynomials")
        );
    }

    #[test]
    fn test_wrong_quotient_batch_size_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_QUOTIENT].num_polys -= 1;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid number of polynomials in the quotient batch")
        );
    }

    #[test]
    fn test_circuit_batch_over_extension_field_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_CIRCUIT].base_field = false;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the circuit polynomials must be over the base field")
        );
    }

    /// A witness committed over `G` rather than `F` wouldn't be proven to be over `F`.
    #[test]
    fn test_witness_batch_over_extension_field_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_WITNESS].base_field = false;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the witness polynomials must be over the base field")
        );
    }

    #[test]
    fn test_permutation_argument_batch_over_base_field_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].base_field = true;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the permutation argument polynomials must not be over the base field")
        );
    }

    #[test]
    fn test_quotient_batch_over_base_field_is_rejected() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_QUOTIENT].base_field = true;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the polynomials in the quotient batch must not be over the base field")
        );
    }

    /// Vitalik's circuit has 3 witness columns, one fewer than the extension degree of
    /// Goldilocks^4, so blinding adds one witness randomizer.
    #[test]
    fn test_blinded_witness_batch_is_padded_to_extension_degree() {
        let (circuit, proof) =
            prove_generic_vitalik_circuit::<GL, GL4, Sha2Hash<GL4>>(CircuitOptions {
                blind: true,
                ..vitalik_circuit_options()
            });
        let batch = proof.commitment.batches()[COMMIT_INDEX_WITNESS];
        assert!(batch.base_field());
        assert_eq!(batch.num_polys(), 4);
        assert!(circuit.verify(&proof).is_ok());
    }

    #[test]
    fn test_unblinded_witness_batch_is_not_padded() {
        let (circuit, proof) =
            prove_generic_vitalik_circuit::<GL, GL4, Sha2Hash<GL4>>(CircuitOptions {
                blind: false,
                ..vitalik_circuit_options()
            });
        let batch = proof.commitment.batches()[COMMIT_INDEX_WITNESS];
        assert!(batch.base_field());
        assert_eq!(batch.num_polys(), 3);
        assert!(circuit.verify(&proof).is_ok());
    }

    /// The extension degree of BlueSky over itself is 1.
    #[test]
    fn test_blinded_witness_batch_is_not_padded_with_bluesky() {
        let (circuit, proof) = prove_vitalik_circuit_with_options(CircuitOptions {
            blind: true,
            ..vitalik_circuit_options()
        });
        let batch = proof.commitment.batches()[COMMIT_INDEX_WITNESS];
        assert!(batch.base_field());
        assert_eq!(batch.num_polys(), 3);
        assert!(circuit.verify(&proof).is_ok());
    }

    #[test]
    fn test_witness_batch_without_randomizer_is_rejected() {
        let (circuit, mut proof) =
            prove_generic_vitalik_circuit::<GL, GL4, Sha2Hash<GL4>>(CircuitOptions {
                blind: true,
                ..vitalik_circuit_options()
            });
        let mut commitment = proof.commitment.to_proto();
        commitment.batches[COMMIT_INDEX_WITNESS].num_polys -= 1;
        commitment.batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].num_polys += 1;
        proof.commitment = pcs::Commitment::from_proto(&commitment).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid number of witness polynomials")
        );
    }

    #[test]
    fn test_extra_opening_is_not_reported_as_public() {
        let (circuit, mut proof) = prove_vitalik_circuit();
        proof.public_inputs.insert(cell(1, 2), from_const(35));
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert!(!public_inputs.contains_key(&cell(1, 2)));
    }

    #[test]
    fn test_oversized_selector_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        let degree_bound = proto.pcs_config.as_ref().unwrap().degree_bound as usize;
        proto.selectors[0]
            .coefficients
            .resize(degree_bound + 1, vec![1]);
        let error = Circuit::<BS, BS>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("invalid selector"));
    }

    #[test]
    fn test_truncated_sigma_table_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.sigma_table.pop();
        let error = Circuit::<BS, BS>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("invalid sigma table size"));
    }

    #[test]
    fn test_oversized_sigma_table_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.sigma_table.push(proto.sigma_table[0].clone());
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_overflowing_sigma_table_size_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        // 8 columns of 2^61 values wrap around to 0 in a 64-bit `usize`.
        proto.num_columns = 8;
        proto.pcs_config.as_mut().unwrap().degree_bound = 1 << 61;
        proto.permuted_columns = (0..8).collect();
        proto.sigma_table.clear();
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_sigma_value_of_no_cell_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.sigma_table[0] = utils::store_scalar(BS::ZERO);
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_duplicate_sigma_value_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.sigma_table[1] = proto.sigma_table[0].clone();
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_sigma_table_leaving_the_circuit_area_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        let degree_bound = proto.pcs_config.as_ref().unwrap().degree_bound as usize;
        proto.sigma_table.swap(0, degree_bound - 1);
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_sigma_table_permuting_the_padding_area_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        let degree_bound = proto.pcs_config.as_ref().unwrap().degree_bound as usize;
        proto
            .sigma_table
            .swap(degree_bound - 1, 2 * degree_bound - 1);
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_any_permutation_of_the_circuit_area_is_accepted() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.sigma_table.swap(0, 1);
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_ok());
    }

    #[test]
    fn test_misplaced_gate_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.gates[1].instances[0].column_index = 1;
        let error = Circuit::<BS, BS>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("invalid gate placement"));
    }

    #[test]
    fn test_misplaced_compressed_gate_is_rejected() {
        let (circuit, _) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        proto.gates[1].instances[0].column_index = 1;
        let error = CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("invalid gate placement"));
    }

    #[test]
    fn test_wrapping_gate_placement_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        // The gate spans columns 0 to 2, so its last column wraps around to 1.
        proto.gates[1].instances[0].column_index = u64::MAX;
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_wrapping_compressed_gate_placement_is_rejected() {
        let (circuit, _) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        // The gate spans columns 0 to 2, so its last column wraps around to 1.
        proto.gates[1].instances[0].column_index = u64::MAX;
        assert!(CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).is_err());
    }

    #[test]
    fn test_decoded_circuit_with_extra_blinding_rows_is_provable() {
        let circuit = build_vitalik_circuit_with_options(CircuitOptions {
            grinding_bits: 0,
            blind: true,
            ..vitalik_circuit_options()
        });
        let mut proto = circuit.to_proto();
        // 8 grinding bits save 16 queries and 16 blinding rows, so 256 rows would be enough, but
        // the circuit keeps its 512.
        proto.pcs_config.as_mut().unwrap().grinding_bits = 8;
        let circuit = Circuit::<BS, BS>::from_proto(&proto).unwrap();
        let witness = make_vitalik_witness(&circuit);
        let proof =
            block_on(circuit.prove::<Sha2Hash<BS>>(witness, &circuit.default_proof_options()))
                .unwrap();
        assert_eq!(circuit.pcs_config().degree_bound, 512);
        assert!(circuit.verify(&proof).is_ok());
    }

    #[test]
    fn test_sparse_selector_indices_are_rejected() {
        let (circuit, proof) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        for gate in &mut proto.gates {
            for instance in &mut gate.instances {
                if instance.selector_index == 2 {
                    instance.selector_index = 99;
                }
            }
        }
        let circuit = CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(error.to_string().contains("invalid selector index 99"));
    }

    #[test]
    fn test_circuit_serialization() {
        let circuit = build_vitalik_circuit();
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), from_const(3));
        witness.set(cell(0, 1), from_const(9));
        witness.set(cell(1, 0), from_const(3));
        witness.set(cell(1, 1), from_const(9));
        witness.set(cell(1, 2), from_const(35));
        witness.set(cell(2, 0), from_const(3));
        witness.set(cell(2, 1), from_const(35));
        let proof =
            block_on(circuit.prove::<Sha2Hash<BS>>(witness, &circuit.default_proof_options()))
                .unwrap();
        let circuit = Circuit::<BS, BS>::from_proto(&circuit.to_proto()).unwrap();
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    #[test]
    fn test_compressed_circuit_serialization() {
        let (circuit, proof) = prove_vitalik_circuit();
        let circuit =
            CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&circuit.to_proto()).unwrap();
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    #[test]
    fn test_reordered_gates_are_accepted() {
        let (circuit, proof) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        proto.gates.reverse();
        let circuit = CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap();
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    #[test]
    fn test_circuit_without_rows_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.num_rows = 0;
        let error = Circuit::<BS, BS>::from_proto(&proto).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("circuits must have at least one row")
        );
    }

    #[test]
    fn test_compressed_circuit_without_hash_backend_is_rejected() {
        let (circuit, _) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        proto.hash_backend = None;
        let error = CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("hash backend not specified"));
    }

    #[test]
    fn test_compressed_circuit_with_wrong_hash_backend_is_rejected() {
        let (circuit, _) = prove_vitalik_circuit();
        let error = CompressedCircuit::<BS, BS, Keccak256Hash<BS>>::from_proto(&circuit.to_proto())
            .unwrap_err();
        assert!(error.to_string().contains("incorrect hash backend"));
    }

    #[test]
    fn test_unblinded_proofs_are_deterministic() {
        let (_, proof1) = prove_vitalik_circuit();
        let (_, proof2) = prove_vitalik_circuit();
        assert_eq!(proof1.commitment.to_proto(), proof2.commitment.to_proto());
        assert_eq!(proof1.inner_proof.to_proto(), proof2.inner_proof.to_proto());
    }

    #[test]
    fn test_proof_serialization() {
        let (circuit, proof) = prove_vitalik_circuit();
        let proto = proof.to_proto();
        let proof = Proof::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap();
        assert_eq!(proof.to_proto(), proto);
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    #[test]
    fn test_proof_without_commitment_is_rejected() {
        let (_, proof) = prove_vitalik_circuit();
        let mut proto = proof.to_proto();
        proto.commitment = None;
        let error = Proof::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("missing PCS commitment"));
    }

    #[test]
    fn test_proof_without_inner_proof_is_rejected() {
        let (_, proof) = prove_vitalik_circuit();
        let mut proto = proof.to_proto();
        proto.inner_proof = None;
        let error = Proof::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("missing PCS proof"));
    }

    #[test]
    fn test_proof_with_oversized_public_input_is_rejected() {
        let (_, proof) = prove_vitalik_circuit();
        let mut proto = proof.to_proto();
        proto.public_inputs[0].value.push(0);
        let error = Proof::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("invalid scalar length"));
    }

    #[test]
    fn test_proof_with_wrong_hash_backend_is_rejected() {
        let (_, proof) = prove_vitalik_circuit();
        let error = Proof::<BS, BS, Keccak256Hash<BS>>::from_proto(&proof.to_proto()).unwrap_err();
        assert!(error.to_string().contains("incorrect hash backend"));
    }

    #[test]
    fn test_tampered_serialized_public_input_is_rejected() {
        let (circuit, proof) = prove_vitalik_circuit();
        let mut proto = proof.to_proto();
        proto.public_inputs[1].value = utils::store_scalar(from_const(36));
        let proof = Proof::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap();
        assert!(circuit.verify(&proof).is_err());
    }

    #[test]
    fn test_blinded_circuit_without_room_for_masks_is_rejected() {
        let (circuit, proof) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        proto.blinded = true;
        let circuit = CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap();
        let error = circuit.verify(&proof).unwrap_err();
        assert!(error.to_string().contains("too small for blinding"));
    }

    #[test]
    fn test_blinded_circuit_with_grinding() {
        // 8 grinding bits bring the queries from 257 down to 241, so the 3 rows and the 244
        // blinding rows fit in 256 rather than 512.
        let (circuit, proof) = prove_vitalik_circuit_with_options(CircuitOptions {
            grinding_bits: 8,
            blind: true,
            ..vitalik_circuit_options()
        });
        assert_eq!(circuit.pcs_config().degree_bound, 256);
        assert_eq!(circuit.pcs_config().grinding_bits, 8);
        assert_eq!(proof.pcs_config().requirements(), *circuit.pcs_config());
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    fn test_mismatched_pcs_config_is_rejected_impl(
        circuit_options: CircuitOptions,
        proof_options: CircuitOptions,
    ) {
        let (circuit, _) = prove_vitalik_circuit_with_options(circuit_options);
        let (_, proof) = prove_vitalik_circuit_with_options(proof_options);
        assert!(circuit.verify(&proof).is_err());
    }

    #[test]
    fn test_mismatched_pcs_config_is_rejected() {
        test_mismatched_pcs_config_is_rejected_impl(
            vitalik_circuit_options(),
            CircuitOptions {
                security_bits: 120,
                ..vitalik_circuit_options()
            },
        );
        test_mismatched_pcs_config_is_rejected_impl(
            CircuitOptions {
                grinding_bits: 8,
                ..vitalik_circuit_options()
            },
            vitalik_circuit_options(),
        );
    }

    #[test]
    fn test_default_proof_options() {
        let circuit = build_vitalik_circuit_with_options(CircuitOptions {
            grinding_bits: 8,
            ..vitalik_circuit_options()
        });
        let options = circuit.default_proof_options();
        assert_eq!(options.fri_fold_rate, 1);
        assert_eq!(options.max_fri_rounds, pcs::MAX_FRI_ROUNDS);
        assert_eq!(options.grinding_bits, 8);
        assert!(options.grinder.is_none());
    }

    #[test]
    fn test_proof_options_are_used() {
        let circuit = build_vitalik_circuit_with_options(CircuitOptions {
            grinding_bits: 8,
            ..vitalik_circuit_options()
        });
        let options = ProofOptions {
            fri_fold_rate: 2,
            max_fri_rounds: 1,
            grinding_bits: 12,
            grinder: None,
        };
        let proof =
            block_on(circuit.prove::<Sha2Hash<BS>>(make_vitalik_witness(&circuit), &options))
                .unwrap();
        let pcs_config = proof.pcs_config();
        assert_eq!(pcs_config.fold_rate, 2);
        assert_eq!(pcs_config.max_rounds, 1);
        assert_eq!(
            pcs_config.requirements(),
            pcs::Requirements {
                grinding_bits: 12,
                ..*circuit.pcs_config()
            }
        );
    }

    /// Builds Vitalik's circuit with `circuit_options`, proves it with `proof_options`, and
    /// checks that the proof verifies against the circuit.
    fn test_proof_with_proof_options_is_accepted_impl(
        circuit_options: CircuitOptions,
        proof_options: ProofOptions,
    ) {
        let circuit = build_vitalik_circuit_with_options(circuit_options);
        let proof =
            block_on(circuit.prove::<Sha2Hash<BS>>(make_vitalik_witness(&circuit), &proof_options))
                .unwrap();
        let public_inputs = circuit
            .to_compressed::<Sha2Hash<BS>>()
            .verify(&proof)
            .unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    #[test]
    fn test_proof_with_more_grinding_bits_than_the_circuit_is_accepted() {
        // A blinded circuit sizes the masks of its quotient for the largest number of queries,
        // i.e. for its minimum number of grinding bits, so a proof with more grinding bits (and
        // fewer queries) must keep the same masks.
        for blind in [false, true] {
            for grinding_bits in [12, 16, 20] {
                test_proof_with_proof_options_is_accepted_impl(
                    CircuitOptions {
                        grinding_bits: 8,
                        blind,
                        ..vitalik_circuit_options()
                    },
                    ProofOptions {
                        fri_fold_rate: 1,
                        max_fri_rounds: pcs::MAX_FRI_ROUNDS,
                        grinding_bits,
                        grinder: None,
                    },
                );
            }
        }
    }

    #[test]
    fn test_proof_with_other_fri_settings_than_the_circuit_is_accepted() {
        for blind in [false, true] {
            let circuit_options = CircuitOptions {
                grinding_bits: 8,
                blind,
                ..vitalik_circuit_options()
            };
            test_proof_with_proof_options_is_accepted_impl(
                circuit_options.clone(),
                ProofOptions {
                    fri_fold_rate: 2,
                    max_fri_rounds: pcs::MAX_FRI_ROUNDS,
                    grinding_bits: 8,
                    grinder: None,
                },
            );
            test_proof_with_proof_options_is_accepted_impl(
                circuit_options.clone(),
                ProofOptions {
                    fri_fold_rate: 1,
                    max_fri_rounds: 1,
                    grinding_bits: 8,
                    grinder: None,
                },
            );
            test_proof_with_proof_options_is_accepted_impl(
                circuit_options.clone(),
                ProofOptions {
                    fri_fold_rate: 1,
                    max_fri_rounds: 0,
                    grinding_bits: 8,
                    grinder: None,
                },
            );
            test_proof_with_proof_options_is_accepted_impl(
                circuit_options,
                ProofOptions {
                    fri_fold_rate: 2,
                    max_fri_rounds: 1,
                    grinding_bits: 16,
                    grinder: None,
                },
            );
        }
    }

    #[test]
    fn test_proof_with_grinder_is_accepted() {
        test_proof_with_proof_options_is_accepted_impl(
            CircuitOptions {
                grinding_bits: 8,
                ..vitalik_circuit_options()
            },
            ProofOptions {
                fri_fold_rate: 1,
                max_fri_rounds: pcs::MAX_FRI_ROUNDS,
                grinding_bits: 16,
                grinder: Some(Arc::new(pcs::CpuGrinder::<BS, Sha2Hash<BS>>::default())),
            },
        );
    }

    /// Builds Vitalik's circuit with 8 grinding bits and checks that proving it with
    /// `proof_options` fails.
    fn test_invalid_proof_options_are_rejected_impl(proof_options: ProofOptions) {
        let circuit = build_vitalik_circuit_with_options(CircuitOptions {
            grinding_bits: 8,
            ..vitalik_circuit_options()
        });
        let result =
            block_on(circuit.prove::<Sha2Hash<BS>>(make_vitalik_witness(&circuit), &proof_options));
        assert!(result.is_err());
    }

    #[test]
    fn test_proof_with_fewer_grinding_bits_than_the_circuit_is_rejected() {
        test_invalid_proof_options_are_rejected_impl(ProofOptions {
            fri_fold_rate: 1,
            max_fri_rounds: pcs::MAX_FRI_ROUNDS,
            grinding_bits: 7,
            grinder: None,
        });
    }

    #[test]
    fn test_grinder_of_another_hash_backend_is_rejected() {
        // The proof uses SHA2, so the Keccak-256 nonce fails its proof of work.
        test_invalid_proof_options_are_rejected_impl(ProofOptions {
            fri_fold_rate: 1,
            max_fri_rounds: pcs::MAX_FRI_ROUNDS,
            grinding_bits: 16,
            grinder: Some(Arc::new(pcs::CpuGrinder::<BS, Keccak256Hash<BS>>::default())),
        });
    }

    #[test]
    fn test_invalid_proof_options_are_rejected() {
        test_invalid_proof_options_are_rejected_impl(ProofOptions {
            fri_fold_rate: 0,
            max_fri_rounds: pcs::MAX_FRI_ROUNDS,
            grinding_bits: 8,
            grinder: None,
        });
        test_invalid_proof_options_are_rejected_impl(ProofOptions {
            fri_fold_rate: 1,
            max_fri_rounds: pcs::MAX_FRI_ROUNDS + 1,
            grinding_bits: 8,
            grinder: None,
        });
        test_invalid_proof_options_are_rejected_impl(ProofOptions {
            fri_fold_rate: 1,
            max_fri_rounds: pcs::MAX_FRI_ROUNDS,
            grinding_bits: pcs::PROOF_OF_WORK_BITS + 1,
            grinder: None,
        });
    }

    #[test]
    fn test_proof_with_more_grinding_bits_is_accepted() {
        let (circuit, _) = prove_vitalik_circuit();
        let (_, proof) = prove_vitalik_circuit_with_options(CircuitOptions {
            grinding_bits: 8,
            ..vitalik_circuit_options()
        });
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(2, 0)], from_const(3));
        assert_eq!(public_inputs[&cell(2, 1)], from_const(35));
    }

    #[test]
    fn test_pcs_config_serialization() {
        let circuit = build_vitalik_circuit_with_options(CircuitOptions {
            grinding_bits: 8,
            ..vitalik_circuit_options()
        });
        let pcs_config = *circuit.pcs_config();
        let proto = circuit.to_proto();
        let compressed_circuit = circuit.to_compressed::<Sha2Hash<BS>>();
        let circuit = Circuit::<BS, BS>::from_proto(&proto).unwrap();
        let compressed_circuit =
            CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&compressed_circuit.to_proto())
                .unwrap();
        assert_eq!(*circuit.pcs_config(), pcs_config);
        assert_eq!(*compressed_circuit.pcs_config(), pcs_config);
    }

    #[test]
    fn test_circuit_without_pcs_config_is_rejected() {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.pcs_config = None;
        let error = Circuit::<BS, BS>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("missing PCS settings"));
    }

    #[test]
    fn test_compressed_circuit_without_pcs_config_is_rejected() {
        let (circuit, _) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        proto.pcs_config = None;
        let error = CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap_err();
        assert!(error.to_string().contains("missing PCS settings"));
    }

    /// Checks that both [`Circuit::from_proto`] and [`CompressedCircuit::from_proto`] reject PCS
    /// settings with the given degree bound.
    fn test_invalid_degree_bound_is_rejected_impl(degree_bound: u64) {
        let mut proto = build_vitalik_circuit().to_proto();
        proto.pcs_config.as_mut().unwrap().degree_bound = degree_bound;
        let (compressed_circuit, _) = prove_vitalik_circuit();
        let mut compressed_proto = compressed_circuit.to_proto();
        compressed_proto.pcs_config.as_mut().unwrap().degree_bound = degree_bound;
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
        assert!(CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&compressed_proto).is_err());
    }

    #[test]
    fn test_degree_bound_truncated_on_32_bit_platforms_is_rejected() {
        // On 32-bit platforms `as usize` would truncate these to the honest degree bound.
        let degree_bound = build_vitalik_circuit().pcs_config().degree_bound as u64;
        test_invalid_degree_bound_is_rejected_impl((1 << 32) + degree_bound);
        test_invalid_degree_bound_is_rejected_impl((1 << 40) + degree_bound);
    }

    #[test]
    fn test_huge_degree_bound_is_rejected() {
        test_invalid_degree_bound_is_rejected_impl(u64::MAX);
    }

    #[test]
    fn test_compressed_circuit_with_too_many_grinding_bits_is_rejected() {
        let (circuit, _) = prove_vitalik_circuit();
        let mut proto = circuit.to_proto();
        proto.pcs_config.as_mut().unwrap().grinding_bits = pcs::PROOF_OF_WORK_BITS as u32 + 1;
        assert!(CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).is_err());
    }

    /// Builds a circuit proving the knowledge of x, y, and z such that x * y = y + z, whose only
    /// public cell is the product. y and the product are copied from the first row to the second
    /// one in columns 1 and 3, while x and z are used only once, in columns 0 and 2, so only
    /// columns 1 and 3 are permuted.
    fn build_partially_permuted_circuit<F: Field, G: Field256<BaseField = F>>(
        options: CircuitOptions,
    ) -> Circuit<F, G> {
        let mut builder = CircuitBuilder::<F, G>::default();
        builder.add_gate(0, var(0) * var(1) - var(3));
        builder.add_gate(1, var(1) + var(2) - var(3));
        builder.connect(cell(0, 1).into(), cell(1, 1).into());
        builder.connect(cell(0, 3).into(), cell(1, 3).into());
        builder.declare_public_cells([cell(1, 3)]);
        builder.build(options).unwrap()
    }

    /// Returns a valid witness for the circuit of [`build_partially_permuted_circuit`], with x = 3,
    /// y = 4, and z = 8.
    fn make_partially_permuted_witness<F: Field, G: Field256<BaseField = F>>(
        circuit: &Circuit<F, G>,
    ) -> Witness<F> {
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), 3u8.into());
        witness.set(cell(0, 1), 4u8.into());
        witness.set(cell(0, 3), 12u8.into());
        witness.set(cell(1, 1), 4u8.into());
        witness.set(cell(1, 2), 8u8.into());
        witness.set(cell(1, 3), 12u8.into());
        witness
    }

    /// Builds the circuit of [`build_partially_permuted_circuit`] over BlueSky and proves it with a
    /// valid witness.
    fn prove_partially_permuted_circuit() -> (
        CompressedCircuit<BS, BS, Sha2Hash<BS>>,
        Proof<BS, BS, Sha2Hash<BS>>,
    ) {
        let circuit = build_partially_permuted_circuit::<BS, BS>(vitalik_circuit_options());
        let proof = block_on(circuit.prove(
            make_partially_permuted_witness(&circuit),
            &circuit.default_proof_options(),
        ))
        .unwrap();
        (circuit.to_compressed(), proof)
    }

    fn test_partially_permuted_circuit_impl<
        F: Field,
        G: Field256<BaseField = F>,
        H: Hasher<G> + 'static,
    >(
        blind: bool,
        expected_degree_bound: usize,
        expected_num_polys: usize,
        commitment: H256,
    ) {
        let circuit = build_partially_permuted_circuit::<F, G>(CircuitOptions {
            blind,
            ..vitalik_circuit_options()
        });
        let witness = make_partially_permuted_witness(&circuit);
        let proof =
            block_on(circuit.prove::<H>(witness, &circuit.default_proof_options())).unwrap();
        let circuit = circuit.to_compressed::<H>();
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(circuit.permuted_columns(), [1, 3]);
        assert_eq!(circuit.pcs_config().degree_bound, expected_degree_bound);
        assert_eq!(circuit.commitment(), commitment);
        assert_eq!(proof.num_polys(), expected_num_polys);
        let batches = proof.commitment.batches();
        assert_eq!(batches[COMMIT_INDEX_CIRCUIT].num_polys(), 5);
        assert_eq!(batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].num_polys(), 3);
        assert_eq!(public_inputs.len(), 1);
        assert_eq!(public_inputs[&cell(1, 3)], 12u8.into());
    }

    #[test]
    fn test_partially_permuted_circuit_bluesky_sha2() {
        test_partially_permuted_circuit_impl::<BS, BS, Sha2Hash<BS>>(
            false,
            2,
            14,
            parse_hash("0x26eefa88170c21c962e2e81fc4a4cd456914d4c63b18480244543eb6c2a98bde"),
        );
        test_partially_permuted_circuit_impl::<BS, BS, Sha2Hash<BS>>(
            true,
            512,
            20,
            parse_hash("0xdf5f132029ea712f8f3897198eb9c648a41d9f567e1b7a501547240e56f0be38"),
        );
    }

    #[test]
    fn test_partially_permuted_circuit_goldilocks_sha2() {
        test_partially_permuted_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(
            false,
            2,
            14,
            parse_hash("0xfa6b4d6b9e2e001783364a9dbabeb98730735648dab2258080efcf842fa50856"),
        );
        test_partially_permuted_circuit_impl::<GL, GL4, Sha2Hash<GL4>>(
            true,
            512,
            20,
            parse_hash("0xea13bfa68da3d3dc016ef4ab6bab211832cff3cd40d6d329b3cb0e79df306cd0"),
        );
    }

    #[test]
    fn test_partially_permuted_circuit_bluesky_keccak256() {
        test_partially_permuted_circuit_impl::<BS, BS, Keccak256Hash<BS>>(
            false,
            2,
            14,
            parse_hash("0xbe4784c16fe5a3abde2a7785cc39e80594af62ad0c9949fefe21e863b25aaa65"),
        );
        test_partially_permuted_circuit_impl::<BS, BS, Keccak256Hash<BS>>(
            true,
            512,
            20,
            parse_hash("0x095d2fbe00dd6435139ec0e649848f8434208c8e832979a921a1f36e01c47d51"),
        );
    }

    #[test]
    fn test_check_witness_detects_wire_constraint_violation_in_permuted_column() {
        let circuit = build_partially_permuted_circuit::<BS, BS>(vitalik_circuit_options());
        let mut witness = make_partially_permuted_witness(&circuit);
        witness.set(cell(1, 2), from_const(9));
        witness.set(cell(1, 3), from_const(13));
        assert!(circuit.check_witness(&witness).is_err());
    }

    #[test]
    fn test_wire_constraint_violation_in_permuted_column_is_not_proven() {
        let circuit = build_partially_permuted_circuit::<BS, BS>(vitalik_circuit_options());
        let mut witness = make_partially_permuted_witness(&circuit);
        witness.set(cell(1, 2), from_const(9));
        witness.set(cell(1, 3), from_const(13));
        let result =
            block_on(circuit.prove::<Sha2Hash<BS>>(witness, &circuit.default_proof_options()));
        assert!(result.is_err());
    }

    #[test]
    fn test_self_connected_cell_is_not_permuted() {
        let mut builder = CircuitBuilder::<BS, BS>::default();
        builder.add_gate(0, var(0) * var(1) - var(2));
        builder.connect(cell(0, 1).into(), cell(0, 1).into());
        let circuit = builder.build(vitalik_circuit_options()).unwrap();
        assert!(circuit.permuted_columns().is_empty());
    }

    fn test_circuit_without_copy_constraints_impl(blind: bool) {
        let mut builder = CircuitBuilder::<BS, BS>::default();
        builder.add_gate(0, var(0) * var(1) - var(2));
        builder.declare_public_cells([cell(0, 2)]);
        let circuit = builder
            .build(CircuitOptions {
                blind,
                ..vitalik_circuit_options()
            })
            .unwrap();
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), from_const(3));
        witness.set(cell(0, 1), from_const(4));
        witness.set(cell(0, 2), from_const(12));
        let proof =
            block_on(circuit.prove::<Sha2Hash<BS>>(witness, &circuit.default_proof_options()))
                .unwrap();
        let public_inputs = circuit.verify(&proof).unwrap();
        assert!(circuit.permuted_columns().is_empty());
        let batches = proof.commitment.batches();
        assert_eq!(batches[COMMIT_INDEX_PERMUTATION_ARGUMENT].num_polys(), 1);
        assert_eq!(public_inputs.len(), 1);
        assert_eq!(public_inputs[&cell(0, 2)], from_const(12));
    }

    #[test]
    fn test_circuit_without_copy_constraints() {
        test_circuit_without_copy_constraints_impl(false);
        test_circuit_without_copy_constraints_impl(true);
    }

    #[test]
    fn test_public_cells_extend_the_circuit() {
        let mut builder = CircuitBuilder::<BS, BS>::default();
        builder.add_gate(0, var(0) * var(1) - var(2));
        builder.declare_public_cells([cell(0, 2), cell(3, 5)]);
        let circuit = builder.build(vitalik_circuit_options()).unwrap();
        let mut witness = circuit.make_witness();
        witness.set(cell(0, 0), from_const(3));
        witness.set(cell(0, 1), from_const(4));
        witness.set(cell(0, 2), from_const(12));
        witness.set(cell(3, 5), from_const(56));
        let proof =
            block_on(circuit.prove::<Sha2Hash<BS>>(witness, &circuit.default_proof_options()))
                .unwrap();
        let public_inputs = circuit.verify(&proof).unwrap();
        assert_eq!(circuit.num_rows(), 4);
        assert_eq!(circuit.num_columns(), 6);
        assert!(Circuit::<BS, BS>::from_proto(&circuit.to_proto()).is_ok());
        assert_eq!(public_inputs.len(), 2);
        assert_eq!(public_inputs[&cell(0, 2)], from_const(12));
        assert_eq!(public_inputs[&cell(3, 5)], from_const(56));
    }

    #[test]
    fn test_only_the_last_public_cells_extend_the_circuit() {
        let mut builder = CircuitBuilder::<BS, BS>::default();
        builder.add_gate(0, var(0) * var(1) - var(2));
        builder.declare_public_cells([cell(3, 5)]);
        builder.declare_public_cells([cell(0, 2)]);
        let circuit = builder.build(vitalik_circuit_options()).unwrap();
        assert_eq!(circuit.num_rows(), 1);
        assert_eq!(circuit.num_columns(), 3);
    }

    #[test]
    fn test_permuted_columns_serialization() {
        let circuit = build_partially_permuted_circuit::<BS, BS>(vitalik_circuit_options());
        let proof = block_on(circuit.prove::<Sha2Hash<BS>>(
            make_partially_permuted_witness(&circuit),
            &circuit.default_proof_options(),
        ))
        .unwrap();
        let compressed_proto = circuit.as_compressed::<Sha2Hash<BS>>().to_proto();
        let circuit = Circuit::<BS, BS>::from_proto(&circuit.to_proto()).unwrap();
        let compressed_circuit =
            CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&compressed_proto).unwrap();
        assert_eq!(circuit.permuted_columns(), [1, 3]);
        assert_eq!(compressed_circuit.permuted_columns(), [1, 3]);
        assert!(circuit.verify(&proof).is_ok());
        assert!(compressed_circuit.verify(&proof).is_ok());
    }

    /// Checks that both [`Circuit::from_proto`] and [`CompressedCircuit::from_proto`] reject the
    /// given permuted columns in the circuit of [`build_partially_permuted_circuit`].
    fn test_invalid_permuted_columns_are_rejected_impl(permuted_columns: Vec<u64>) {
        let circuit = build_partially_permuted_circuit::<BS, BS>(vitalik_circuit_options());
        let mut proto = circuit.to_proto();
        proto.permuted_columns = permuted_columns.clone();
        let mut compressed_proto = circuit.to_compressed::<Sha2Hash<BS>>().to_proto();
        compressed_proto.permuted_columns = permuted_columns;
        assert!(Circuit::<BS, BS>::from_proto(&proto).is_err());
        assert!(CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&compressed_proto).is_err());
    }

    #[test]
    fn test_invalid_permuted_columns_are_rejected() {
        // Two distinct columns each, so that the sigma table has the expected size.
        test_invalid_permuted_columns_are_rejected_impl(vec![1, 4]);
        test_invalid_permuted_columns_are_rejected_impl(vec![4, 3]);
        test_invalid_permuted_columns_are_rejected_impl(vec![1, u64::MAX]);
    }

    /// Checks that both [`Circuit::from_proto`] and [`CompressedCircuit::from_proto`] accept the
    /// given encoding of the permuted columns `[1, 3]` of the circuit of
    /// [`build_partially_permuted_circuit`], and that its proofs verify against both.
    fn test_lenient_permuted_columns_impl(permuted_columns: Vec<u64>) {
        let circuit = build_partially_permuted_circuit::<BS, BS>(vitalik_circuit_options());
        let proof = block_on(circuit.prove::<Sha2Hash<BS>>(
            make_partially_permuted_witness(&circuit),
            &circuit.default_proof_options(),
        ))
        .unwrap();
        let mut proto = circuit.to_proto();
        proto.permuted_columns = permuted_columns.clone();
        let mut compressed_proto = circuit.to_compressed::<Sha2Hash<BS>>().to_proto();
        compressed_proto.permuted_columns = permuted_columns;
        let circuit = Circuit::<BS, BS>::from_proto(&proto).unwrap();
        let compressed_circuit =
            CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&compressed_proto).unwrap();
        assert_eq!(circuit.permuted_columns(), [1, 3]);
        assert_eq!(compressed_circuit.permuted_columns(), [1, 3]);
        assert!(circuit.verify(&proof).is_ok());
        assert!(compressed_circuit.verify(&proof).is_ok());
    }

    #[test]
    fn test_lenient_permuted_columns() {
        test_lenient_permuted_columns_impl(vec![3, 1]);
        test_lenient_permuted_columns_impl(vec![1, 1, 3]);
        test_lenient_permuted_columns_impl(vec![3, 1, 3, 1]);
    }

    /// Checks that a proof of the circuit of [`build_partially_permuted_circuit`] doesn't verify
    /// against a compressed circuit with the given permuted columns.
    fn test_wrong_permuted_columns_are_rejected_impl(permuted_columns: Vec<u64>) {
        let (circuit, proof) = prove_partially_permuted_circuit();
        let mut proto = circuit.to_proto();
        proto.permuted_columns = permuted_columns;
        let circuit = CompressedCircuit::<BS, BS, Sha2Hash<BS>>::from_proto(&proto).unwrap();
        assert!(circuit.verify(&proof).is_err());
    }

    #[test]
    fn test_wrong_permuted_columns_are_rejected() {
        test_wrong_permuted_columns_are_rejected_impl(vec![0, 3]);
        test_wrong_permuted_columns_are_rejected_impl(vec![1, 2]);
        test_wrong_permuted_columns_are_rejected_impl(vec![1]);
        test_wrong_permuted_columns_are_rejected_impl(vec![0, 1, 3]);
        test_wrong_permuted_columns_are_rejected_impl(vec![]);
    }

    /// Returns the protobuf encoding of a small BlueSky element (little-endian bytes).
    fn proto_scalar(value: u64) -> Vec<u8> {
        from_const(value).to_le_bytes().to_vec()
    }

    /// The size of the header of SCPF data in bytes (see `FORMAT.md` in `starkom-scpf`).
    const SCPF_HEADER_SIZE: usize = 64;

    /// Returns the SHA3-256 hash of SCPF data after its header, i.e. of its pool and its stream, as
    /// a canary of the changes of the layout and of the encoding.
    ///
    /// The header isn't hashed: it holds the version of `starkom-scpf`, which changes at every
    /// release of the crate, and the layout identifier, which `test_proof_layout_identifier`
    /// checks.
    fn scpf_body_hash(data: &[u8]) -> H256 {
        use sha3::Digest;
        H256::from_slice(sha3::Sha3_256::digest(&data[SCPF_HEADER_SIZE..]).as_slice())
    }

    /// A PLONK proof with small values, deserialized from a protobuf with the public inputs and the
    /// opened points out of order. The commitment has four batches of one polynomial each, with
    /// roots 0x11 (the circuit batch), 0x22, 0x33, and 0x44, and the inner proof has one FRI round
    /// with root 0x55 and one query. Every hash appears once.
    fn small_proof() -> Proof<BS, BS, Keccak256Hash<BS>> {
        let hash_backend = prost_types::Any::from_msg(
            &pcs::starkom::proto::pcs::v13::KeccakHashBackend::default(),
        )
        .unwrap();
        let batch = |root: u8| pcs::starkom::proto::pcs::v13::commitment::Batch {
            base_field: false,
            num_polys: 1,
            root: vec![root; 32],
        };
        let leaf_proof = |value: u64, sibling: u8| pcs::starkom::proto::pcs::v13::MerkleProof {
            leaf_values: vec![proto_scalar(value)],
            merkle_path: vec![vec![sibling; 32]],
        };
        let point = |z: u64, values: [u64; 4]| pcs::starkom::proto::pcs::v13::proof::Point {
            z: proto_scalar(z),
            v: values.map(proto_scalar).to_vec(),
        };
        let public_input = |row: u64, column: u64, value: u64| proto::proof::PublicInput {
            row,
            column,
            value: proto_scalar(value),
        };
        Proof::from_proto(&proto::Proof {
            public_inputs: vec![public_input(2, 1, 35), public_input(2, 0, 3)],
            commitment: Some(pcs::starkom::proto::pcs::v13::Commitment {
                hash_backend: Some(hash_backend.clone()),
                batches: vec![batch(0x11), batch(0x22), batch(0x33), batch(0x44)],
            }),
            inner_proof: Some(pcs::starkom::proto::pcs::v13::Proof {
                hash_backend: Some(hash_backend),
                degree_bound: 4,
                security_bits: 128,
                blowup_log2: 2,
                fold_rate: 1,
                max_rounds: 1,
                grinding_bits: 8,
                nonce: 300,
                points: vec![point(456, [67, 68, 69, 70]), point(123, [45, 46, 47, 48])],
                fri_roots: vec![vec![0x55; 32]],
                folded_quotient: vec![proto_scalar(7)],
                openings: vec![pcs::starkom::proto::pcs::v13::proof::Opening {
                    proofs: vec![
                        leaf_proof(10, 0xa1),
                        leaf_proof(11, 0xa2),
                        leaf_proof(12, 0xa3),
                        leaf_proof(13, 0xa4),
                    ],
                }],
                queries: vec![pcs::starkom::proto::pcs::v13::Query {
                    index: 5,
                    folds: vec![pcs::starkom::proto::pcs::v13::query::LeafProof {
                        coset_values: vec![proto_scalar(20), proto_scalar(21)],
                        merkle_path: vec![vec![0xdd; 32]],
                    }],
                }],
            }),
        })
        .unwrap()
    }

    #[test]
    fn test_proof_full_name() {
        assert_eq!(
            <proto::Proof as Name>::full_name(),
            "starkom.proto.plonk.v15.Proof"
        );
        assert_eq!(
            <proto::Proof as Name>::type_url(),
            "type.starkom.io/starkom.proto.plonk.v15.Proof"
        );
    }

    #[test]
    fn test_proof_layout_identifier() {
        assert_eq!(
            starkom_scpf::layout_identifier::<proto::Proof>(),
            parse_hash("0x886a891b7ffb3e4b64711668066e49542e2e24bffac6be1b4eecaad765d827f1")
        );
    }

    #[test]
    fn test_small_proof_to_scpf() {
        let proof = small_proof();
        let data = proof.to_scpf();
        let source = proof.to_proto();
        assert_eq!(scpf::decode_proof::<BS>(&data, &source).unwrap(), source);
        assert_eq!(
            scpf_body_hash(&data),
            parse_hash("0xeb0aefe5450bb67ce78ec178366ec25d38441eedf9203fe92fcb5601caf9881b")
        );
    }

    #[test]
    fn test_vitalik_proof_to_scpf() {
        let (_, proof) =
            prove_generic_vitalik_circuit::<BS, BS, Keccak256Hash<BS>>(vitalik_circuit_options());
        let data = proof.to_scpf();
        let source = proof.to_proto();
        assert_eq!(scpf::decode_proof::<BS>(&data, &source).unwrap(), source);
        assert_eq!(
            scpf_body_hash(&data),
            parse_hash("0x6fc507e465b121562af57318005aa129729586757fb4a281e80be7747270beba")
        );
    }
}
