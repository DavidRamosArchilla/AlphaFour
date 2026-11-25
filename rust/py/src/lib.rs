//! Python bindings (`alphafour._engine`). Thin wrappers: every call that does real work
//! extracts its buffers first and then releases the GIL (`py.detach`).

use alphafour_core::batch::{self, NN_OUT};
use alphafour_core::board::{self as cb, Board as CoreBoard, NUM_PLANES, SIZE, WIDTH};
use alphafour_core::mcts::SearchParams;
use alphafour_core::records::{self, GameRecord, Sample};
use alphafour_core::rng::splitmix64;
use alphafour_core::solver::{self, Book, TransTable};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

fn verr<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Build SearchParams from a dict of overrides (unknown keys are an error).
fn params_from(cfg: Option<&Bound<'_, PyDict>>, base: SearchParams) -> PyResult<SearchParams> {
    let mut p = base;
    if let Some(d) = cfg {
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "c_init" => p.c_init = v.extract()?,
                "c_base" => p.c_base = v.extract()?,
                "fpu_reduction" => p.fpu_reduction = v.extract()?,
                "fpu_root_noised" => p.fpu_root_noised = v.extract()?,
                "policy_temp" => p.policy_temp = v.extract()?,
                "dirichlet_alpha" => p.dirichlet_alpha = v.extract()?,
                "dirichlet_eps" => p.dirichlet_eps = v.extract()?,
                "full_visits" => p.full_visits = v.extract()?,
                "fast_visits" => p.fast_visits = v.extract()?,
                "p_full" => p.p_full = v.extract()?,
                "temp_plies" => p.temp_plies = v.extract()?,
                "temperature" => p.temperature = v.extract()?,
                "final_temperature" => p.final_temperature = v.extract()?,
                "tactics" => p.tactics = v.extract()?,
                "solver_bounds" => p.solver_bounds = v.extract()?,
                "tree_reuse" => p.tree_reuse = v.extract()?,
                "prefix_prob" => p.prefix_prob = v.extract()?,
                "prefix_max" => p.prefix_max = v.extract()?,
                "prefix_temp" => p.prefix_temp = v.extract()?,
                "record_fast" => p.record_fast = v.extract()?,
                "record_forced" => p.record_forced = v.extract()?,
                "adjudicate" => p.adjudicate = v.extract()?,
                "max_resolved_per_step" => p.max_resolved_per_step = v.extract()?,
                _ => return Err(PyValueError::new_err(format!("unknown search option: {key}"))),
            }
        }
    }
    Ok(p)
}

fn params_to_dict<'py>(py: Python<'py>, p: &SearchParams) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("c_init", p.c_init)?;
    d.set_item("c_base", p.c_base)?;
    d.set_item("fpu_reduction", p.fpu_reduction)?;
    d.set_item("fpu_root_noised", p.fpu_root_noised)?;
    d.set_item("policy_temp", p.policy_temp)?;
    d.set_item("dirichlet_alpha", p.dirichlet_alpha)?;
    d.set_item("dirichlet_eps", p.dirichlet_eps)?;
    d.set_item("full_visits", p.full_visits)?;
    d.set_item("fast_visits", p.fast_visits)?;
    d.set_item("p_full", p.p_full)?;
    d.set_item("temp_plies", p.temp_plies)?;
    d.set_item("temperature", p.temperature)?;
    d.set_item("final_temperature", p.final_temperature)?;
    d.set_item("tactics", p.tactics)?;
    d.set_item("solver_bounds", p.solver_bounds)?;
    d.set_item("tree_reuse", p.tree_reuse)?;
    d.set_item("prefix_prob", p.prefix_prob)?;
    d.set_item("prefix_max", p.prefix_max)?;
    d.set_item("prefix_temp", p.prefix_temp)?;
    d.set_item("record_fast", p.record_fast)?;
    d.set_item("record_forced", p.record_forced)?;
    d.set_item("adjudicate", p.adjudicate)?;
    d.set_item("max_resolved_per_step", p.max_resolved_per_step)?;
    Ok(d)
}

fn boards_from(arr: &PyReadonlyArray2<'_, i64>) -> PyResult<Vec<CoreBoard>> {
    let shape = arr.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("boards must have shape [N, 2] (pos, mask)"));
    }
    let s = arr.as_slice()?;
    Ok((0..shape[0]).map(|i| CoreBoard::from_parts(s[2 * i] as u64, s[2 * i + 1] as u64)).collect())
}

fn check_rows(arr: &PyReadonlyArray2<'_, f32>) -> PyResult<()> {
    if arr.shape()[1] != NN_OUT {
        return Err(PyValueError::new_err(format!("network output rows must have {NN_OUT} floats")));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ Board

/// Connect 4 position (bitboards). `pos` = side-to-move stones, `mask` = all stones.
#[pyclass(name = "Board", module = "alphafour._engine", from_py_object)]
#[derive(Clone, Copy)]
struct PyBoard {
    b: CoreBoard,
}

#[pymethods]
impl PyBoard {
    /// Board from a move string (columns `base`..`base+6`, default 1-based like Pons' sets).
    #[new]
    #[pyo3(signature = (moves = "", base = 1))]
    fn new(moves: &str, base: u32) -> PyResult<Self> {
        CoreBoard::from_moves(moves, base).map(|b| PyBoard { b }).map_err(|e| verr(format!("{e:?}")))
    }
    #[staticmethod]
    fn from_parts(pos: u64, mask: u64) -> Self {
        PyBoard { b: CoreBoard::from_parts(pos, mask) }
    }
    #[getter]
    fn pos(&self) -> u64 {
        self.b.pos
    }
    #[getter]
    fn mask(&self) -> u64 {
        self.b.mask
    }
    #[getter]
    fn ply(&self) -> usize {
        self.b.ply()
    }
    fn key(&self) -> u64 {
        self.b.key()
    }
    fn canonical_key(&self) -> u64 {
        self.b.canonical_key()
    }
    fn can_play(&self, col: usize) -> bool {
        col < WIDTH && self.b.can_play(col)
    }
    fn legal_moves(&self) -> Vec<usize> {
        (0..WIDTH).filter(|&c| self.b.can_play(c)).collect()
    }
    fn play(&mut self, col: usize) -> PyResult<()> {
        if col >= WIDTH || !self.b.can_play(col) {
            return Err(PyIndexError::new_err(format!("illegal move {col}")));
        }
        if self.b.is_terminal() {
            return Err(PyValueError::new_err("game is over"));
        }
        self.b.play_col(col);
        Ok(())
    }
    fn after(&self, col: usize) -> PyResult<Self> {
        let mut c = *self;
        c.play(col)?;
        Ok(c)
    }
    fn is_winning_move(&self, col: usize) -> bool {
        col < WIDTH && self.b.can_play(col) && self.b.is_winning_move(col)
    }
    fn can_win_next(&self) -> bool {
        self.b.can_win_next()
    }
    /// Columns that do not lose immediately (assumes no immediate win exists).
    fn non_losing_moves(&self) -> Vec<usize> {
        let nl = self.b.non_losing_moves();
        (0..WIDTH).filter(|&c| nl & cb::column_mask(c) != 0).collect()
    }
    fn is_terminal(&self) -> bool {
        self.b.is_terminal()
    }
    /// Result from the first player's view (+1, 0, -1), or None if the game is not over.
    fn outcome(&self) -> Option<i8> {
        self.b.outcome().map(|o| match o {
            cb::Outcome::FirstWins => 1,
            cb::Outcome::SecondWins => -1,
            cb::Outcome::Draw => 0,
        })
    }
    fn side_to_move_is_first(&self) -> bool {
        self.b.side_to_move_is_first()
    }
    fn mirror(&self) -> Self {
        PyBoard { b: self.b.mirror() }
    }
    fn canonical(&self) -> (Self, bool) {
        let (c, m) = self.b.canonical();
        (PyBoard { b: c }, m)
    }
    /// +1 side to move, -1 opponent, 0 empty (row 0 = bottom).
    fn cell(&self, row: usize, col: usize) -> i8 {
        self.b.cell(row, col)
    }
    fn height(&self, col: usize) -> usize {
        self.b.height(col)
    }
    /// Network input planes as float32 [5, 6, 7].
    fn encode<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray3<f32>>> {
        let mut v = vec![0f32; NUM_PLANES * SIZE];
        self.b.encode_planes(&mut v);
        PyArray1::from_vec(py, v).reshape([NUM_PLANES, cb::HEIGHT, WIDTH])
    }
    fn __str__(&self) -> String {
        format!("{}", self.b)
    }
    fn __repr__(&self) -> String {
        format!("Board(ply={}, key={})", self.b.ply(), self.b.key())
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.b == other.b
    }
    fn __hash__(&self) -> u64 {
        self.b.key()
    }
    fn copy(&self) -> Self {
        *self
    }
}

// ----------------------------------------------------------------------------- SelfPlay

/// Batched self-play engine (see `alphafour_core::batch::SelfPlayEngine`).
#[pyclass(name = "SelfPlayEngine", module = "alphafour._engine")]
struct PySelfPlay {
    inner: batch::SelfPlayEngine,
}

#[pymethods]
impl PySelfPlay {
    #[new]
    #[pyo3(signature = (config = None, games_per_group = 1024, n_groups = 2, n_threads = 4, cache_log2 = 22, seed = 0))]
    fn new(
        config: Option<&Bound<'_, PyDict>>,
        games_per_group: usize,
        n_groups: usize,
        n_threads: usize,
        cache_log2: u32,
        seed: u64,
    ) -> PyResult<Self> {
        let p = params_from(config, SearchParams::default())?;
        Ok(PySelfPlay { inner: batch::SelfPlayEngine::new(p, games_per_group, n_groups, n_threads, cache_log2, seed) })
    }

    /// Advance group `group`: consume `results` (rows answering the previous request of this
    /// group, produced by model `results_version`) and write the next requests into `out`
    /// ([capacity, 2] int64). Returns the number of request rows.
    #[pyo3(signature = (group, results, results_version, out))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        group: usize,
        results: Option<PyReadonlyArray2<'py, f32>>,
        results_version: u32,
        mut out: PyReadwriteArray2<'py, i64>,
    ) -> PyResult<usize> {
        if group >= self.inner.n_groups() {
            return Err(PyIndexError::new_err("bad group"));
        }
        if let Some(r) = &results {
            check_rows(r)?;
        }
        if out.shape()[0] < self.inner.games_per_group() || out.shape()[1] != 2 {
            return Err(PyValueError::new_err("out must be int64 [>= games_per_group, 2]"));
        }
        let res = match &results {
            Some(a) => Some(a.as_slice()?),
            None => None,
        };
        let out_s = out.as_slice_mut()?;
        let inner = &mut self.inner;
        Ok(py.detach(move || inner.step(group, res, results_version, out_s)))
    }

    fn set_model_version(&mut self, v: u32) {
        self.inner.set_model_version(v);
    }

    #[getter]
    fn version(&self) -> u32 {
        self.inner.version()
    }
    #[getter]
    fn games_per_group(&self) -> usize {
        self.inner.games_per_group()
    }
    #[getter]
    fn n_groups(&self) -> usize {
        self.inner.n_groups()
    }

    /// Update search options (dict of overrides on top of the current settings).
    fn set_config(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        let p = params_from(Some(config), self.inner.params.clone())?;
        self.inner.set_params(p);
        Ok(())
    }

    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        params_to_dict(py, &self.inner.params)
    }

    /// Finished samples and games as uint8 arrays [n, 64] (view with the record dtypes).
    fn drain<'py>(&mut self, py: Python<'py>) -> PyResult<(Bound<'py, numpy::PyArray2<u8>>, Bound<'py, numpy::PyArray2<u8>>)> {
        let (s, g) = self.inner.drain();
        let ns = s.len();
        let ng = g.len();
        let sb: Vec<u8> = bytemuck::cast_slice::<Sample, u8>(&s).to_vec();
        let gb: Vec<u8> = bytemuck::cast_slice::<GameRecord, u8>(&g).to_vec();
        Ok((PyArray1::from_vec(py, sb).reshape([ns, 64])?, PyArray1::from_vec(py, gb).reshape([ng, 64])?))
    }

    #[pyo3(signature = (reset = true))]
    fn stats<'py>(&mut self, py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats(reset);
        let d = PyDict::new(py);
        d.set_item("sims", s.sims)?;
        d.set_item("nn_requests", s.nn_requests)?;
        d.set_item("cache_hits", s.cache_hits)?;
        d.set_item("moves", s.moves)?;
        d.set_item("games", s.games)?;
        d.set_item("samples", s.samples)?;
        d.set_item("first_wins", s.first_wins)?;
        d.set_item("second_wins", s.second_wins)?;
        d.set_item("draws", s.draws)?;
        d.set_item("adjudicated", s.adjudicated)?;
        d.set_item("plies", s.plies)?;
        Ok(d)
    }
}

// ----------------------------------------------------------------------------- Analysis

/// Search a list of positions with a fixed number of visits each.
#[pyclass(name = "AnalysisEngine", module = "alphafour._engine")]
struct PyAnalysis {
    inner: batch::AnalysisEngine,
}

#[pymethods]
impl PyAnalysis {
    #[new]
    #[pyo3(signature = (config = None, n_threads = 4, cache_log2 = 18, seed = 0))]
    fn new(config: Option<&Bound<'_, PyDict>>, n_threads: usize, cache_log2: u32, seed: u64) -> PyResult<Self> {
        let p = params_from(config, SearchParams::for_play(100))?;
        Ok(PyAnalysis { inner: batch::AnalysisEngine::new(p, n_threads, cache_log2, seed) })
    }

    fn set_config(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        self.inner.params = params_from(Some(config), self.inner.params.clone())?;
        Ok(())
    }

    fn set_model_version(&mut self, v: u32) {
        self.inner.set_model_version(v);
    }

    /// Load positions ([N, 2] int64 (pos, mask)) to search with `visits` each.
    fn load(&mut self, boards: PyReadonlyArray2<'_, i64>, visits: u32) -> PyResult<()> {
        let b = boards_from(&boards)?;
        self.inner.load(&b, visits);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    #[pyo3(signature = (results, results_version, out))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        results: Option<PyReadonlyArray2<'py, f32>>,
        results_version: u32,
        mut out: PyReadwriteArray2<'py, i64>,
    ) -> PyResult<usize> {
        if let Some(r) = &results {
            check_rows(r)?;
        }
        if out.shape()[0] < self.inner.len() || out.shape()[1] != 2 {
            return Err(PyValueError::new_err("out must be int64 [>= len, 2]"));
        }
        let res = match &results {
            Some(a) => Some(a.as_slice()?),
            None => None,
        };
        let out_s = out.as_slice_mut()?;
        let inner = &mut self.inner;
        Ok(py.detach(move || inner.step(res, results_version, out_s)))
    }

    /// dict with visits u32[N,7], wdl f32[N,3], best i8[N], proven i8[N] (-2 = unproven), prior f32[N,7].
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.inner.results();
        let n = r.len();
        let mut visits = Vec::with_capacity(n * WIDTH);
        let mut wdl = Vec::with_capacity(n * 3);
        let mut prior = Vec::with_capacity(n * WIDTH);
        let mut best = Vec::with_capacity(n);
        let mut proven = Vec::with_capacity(n);
        for x in &r {
            visits.extend_from_slice(&x.visits);
            wdl.extend_from_slice(&x.wdl);
            prior.extend_from_slice(&x.prior);
            best.push(x.best);
            proven.push(x.proven);
        }
        let d = PyDict::new(py);
        d.set_item("visits", PyArray1::from_vec(py, visits).reshape([n, WIDTH])?)?;
        d.set_item("wdl", PyArray1::from_vec(py, wdl).reshape([n, 3])?)?;
        d.set_item("prior", PyArray1::from_vec(py, prior).reshape([n, WIDTH])?)?;
        d.set_item("best", PyArray1::from_vec(py, best))?;
        d.set_item("proven", PyArray1::from_vec(py, proven))?;
        Ok(d)
    }
}

// ----------------------------------------------------------------------------- Searcher

/// Single-game search with virtual losses (interactive play).
#[pyclass(name = "Searcher", module = "alphafour._engine")]
struct PySearcher {
    inner: batch::Searcher,
}

#[pymethods]
impl PySearcher {
    #[new]
    #[pyo3(signature = (config = None, seed = 0))]
    fn new(config: Option<&Bound<'_, PyDict>>, seed: u64) -> PyResult<Self> {
        let p = params_from(config, SearchParams::for_play(800))?;
        Ok(PySearcher { inner: batch::Searcher::new(p, seed) })
    }
    fn set_config(&mut self, config: &Bound<'_, PyDict>) -> PyResult<()> {
        self.inner.params = params_from(Some(config), self.inner.params.clone())?;
        Ok(())
    }
    fn set_board(&mut self, board: PyBoard) {
        self.inner.set_board(board.b);
    }
    fn board(&self) -> PyBoard {
        PyBoard { b: self.inner.board() }
    }
    fn play(&mut self, col: usize) -> PyResult<()> {
        let b = self.inner.board();
        if col >= WIDTH || !b.can_play(col) || b.is_terminal() {
            return Err(PyValueError::new_err(format!("illegal move {col}")));
        }
        self.inner.play(col);
        Ok(())
    }
    fn begin(&mut self, visits: u32) {
        self.inner.begin(visits);
    }
    fn done(&self) -> bool {
        self.inner.done()
    }
    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }
    #[getter]
    fn sims(&self) -> u64 {
        self.inner.sims
    }
    fn gather<'py>(&mut self, py: Python<'py>, max_leaves: usize, mut out: PyReadwriteArray2<'py, i64>) -> PyResult<usize> {
        if out.shape()[0] < max_leaves || out.shape()[1] != 2 {
            return Err(PyValueError::new_err("out must be int64 [>= max_leaves, 2]"));
        }
        let o = out.as_slice_mut()?;
        let inner = &mut self.inner;
        Ok(py.detach(move || inner.gather(max_leaves, o)))
    }
    fn apply<'py>(&mut self, results: PyReadonlyArray2<'py, f32>) -> PyResult<()> {
        check_rows(&results)?;
        let r = results.as_slice()?;
        self.inner.apply(r);
        Ok(())
    }
    /// dict: visits, q (side-to-move view, NaN if unvisited), prior, wdl, proven, root_n, moves_left.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let i = self.inner.info();
        let d = PyDict::new(py);
        d.set_item("visits", i.visits.to_vec())?;
        d.set_item("q", i.q.to_vec())?;
        d.set_item("prior", i.prior.to_vec())?;
        d.set_item("wdl", i.wdl.to_vec())?;
        d.set_item("proven", i.proven)?;
        d.set_item("root_n", i.root_n)?;
        d.set_item("moves_left", i.moves_left)?;
        Ok(d)
    }
    #[pyo3(signature = (temperature = 0.0))]
    fn best_move(&mut self, temperature: f32) -> usize {
        self.inner.best_move(temperature)
    }
}

// ------------------------------------------------------------------------------- Solver

/// Exact solver with a shared transposition table (thread-safe batch APIs).
#[pyclass(name = "Solver", module = "alphafour._engine")]
struct PySolver {
    tt: Arc<TransTable>,
    book: Option<Arc<Book>>,
    pool: rayon::ThreadPool,
    #[pyo3(get)]
    nodes: u64,
}

#[pymethods]
impl PySolver {
    #[new]
    #[pyo3(signature = (tt_log2 = 24, n_threads = 0, book = None))]
    fn new(tt_log2: u32, n_threads: usize, book: Option<&str>) -> PyResult<Self> {
        let n = if n_threads == 0 { std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4) } else { n_threads };
        let book = match book {
            Some(p) => Some(Arc::new(Book::load(p).map_err(verr)?)),
            None => None,
        };
        Ok(PySolver {
            tt: Arc::new(TransTable::new(tt_log2)),
            book,
            pool: rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(verr)?,
            nodes: 0,
        })
    }

    #[getter]
    fn book_size(&self) -> usize {
        self.book.as_ref().map_or(0, |b| b.len())
    }

    /// Score of a non-terminal position (strong: exact score, weak: -1/0/+1).
    #[pyo3(signature = (board, weak = false))]
    fn solve(&mut self, py: Python<'_>, board: PyBoard, weak: bool) -> PyResult<i32> {
        if board.b.is_terminal() {
            return Err(PyValueError::new_err("terminal position"));
        }
        let mut s = solver::Solver::new(self.tt.clone(), self.book.clone());
        let r = py.detach(|| s.solve(&board.b, weak));
        self.nodes += s.nodes;
        Ok(r)
    }

    /// Per-column scores (None for full columns).
    #[pyo3(signature = (board, weak = false))]
    fn analyze(&mut self, py: Python<'_>, board: PyBoard, weak: bool) -> PyResult<Vec<Option<i32>>> {
        if board.b.is_terminal() {
            return Err(PyValueError::new_err("terminal position"));
        }
        let mut s = solver::Solver::new(self.tt.clone(), self.book.clone());
        let r = py.detach(|| s.analyze(&board.b, weak));
        self.nodes += s.nodes;
        Ok(r.to_vec())
    }

    /// Scores for [N, 2] boards (0 for terminal ones) → int8 [N].
    #[pyo3(signature = (boards, weak = false))]
    fn solve_batch<'py>(&self, py: Python<'py>, boards: PyReadonlyArray2<'py, i64>, weak: bool) -> PyResult<Bound<'py, PyArray1<i8>>> {
        let b = boards_from(&boards)?;
        let (pool, tt, book) = (&self.pool, &self.tt, &self.book);
        let r = py.detach(|| solver::solve_batch(pool, tt, book, &b, weak));
        Ok(PyArray1::from_vec(py, r.into_iter().map(|x| x as i8).collect()))
    }

    /// Per-column scores for [N, 2] boards → int8 [N, 7] (-128 = full column / terminal).
    #[pyo3(signature = (boards, weak = false))]
    fn analyze_batch<'py>(&self, py: Python<'py>, boards: PyReadonlyArray2<'py, i64>, weak: bool) -> PyResult<Bound<'py, numpy::PyArray2<i8>>> {
        let b = boards_from(&boards)?;
        let n = b.len();
        let (pool, tt, book) = (&self.pool, &self.tt, &self.book);
        let r = py.detach(|| solver::analyze_batch(pool, tt, book, &b, weak));
        let flat: Vec<i8> = r.into_iter().flatten().collect();
        PyArray1::from_vec(py, flat).reshape([n, WIDTH])
    }

    fn clear(&self) {
        self.tt.clear();
    }
}

// ---------------------------------------------------------------------------- functions

/// Distinct positions per ply from `moves` (OEIS A212693 from the empty board).
#[pyfunction]
#[pyo3(signature = (depth, moves = ""))]
fn perft(depth: usize, moves: &str) -> PyResult<Vec<u64>> {
    let b = CoreBoard::from_moves(moves, 1).map_err(|e| verr(format!("{e:?}")))?;
    Ok(cb::perft_distinct(b, depth))
}

/// Network input planes for [N, 2] boards → float32 [N, 5, 6, 7] (CPU reference).
#[pyfunction]
fn encode_planes<'py>(py: Python<'py>, boards: PyReadonlyArray2<'py, i64>) -> PyResult<Bound<'py, numpy::PyArray4<f32>>> {
    let b = boards_from(&boards)?;
    let n = b.len();
    let mut v = vec![0f32; n * NUM_PLANES * SIZE];
    for (i, bb) in b.iter().enumerate() {
        bb.encode_planes(&mut v[i * NUM_PLANES * SIZE..(i + 1) * NUM_PLANES * SIZE]);
    }
    PyArray1::from_vec(py, v).reshape([n, NUM_PLANES, cb::HEIGHT, WIDTH])
}

/// Deterministic pseudo-random network outputs for [N, 2] boards → float32 [N, 11] (tests).
#[pyfunction]
fn fake_eval<'py>(py: Python<'py>, boards: PyReadonlyArray2<'py, i64>) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
    let b = boards_from(&boards)?;
    let n = b.len();
    let mut v = vec![0f32; n * NN_OUT];
    for (i, bb) in b.iter().enumerate() {
        let mut s = bb.key() ^ 0xABCDEF;
        let row = &mut v[i * NN_OUT..(i + 1) * NN_OUT];
        for x in row.iter_mut().take(7) {
            *x = ((splitmix64(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 3.0 - 1.5;
        }
        let a = (splitmix64(&mut s) >> 40) as f32 / (1u64 << 24) as f32;
        row[7] = a * 0.9;
        row[8] = 0.1;
        row[9] = (1.0 - a) * 0.9;
        row[10] = 10.0;
    }
    PyArray1::from_vec(py, v).reshape([n, NN_OUT])
}

#[pyfunction]
fn sample_layout() -> Vec<(&'static str, usize, usize)> {
    records::sample_layout()
}

#[pyfunction]
fn game_layout() -> Vec<(&'static str, usize, usize)> {
    records::game_layout()
}

/// Score of a position where the side to move wins immediately (Pons convention).
#[pyfunction]
fn win_now_score(ply: usize) -> i32 {
    solver::win_now_score(ply)
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBoard>()?;
    m.add_class::<PySelfPlay>()?;
    m.add_class::<PyAnalysis>()?;
    m.add_class::<PySearcher>()?;
    m.add_class::<PySolver>()?;
    m.add_function(wrap_pyfunction!(perft, m)?)?;
    m.add_function(wrap_pyfunction!(encode_planes, m)?)?;
    m.add_function(wrap_pyfunction!(fake_eval, m)?)?;
    m.add_function(wrap_pyfunction!(sample_layout, m)?)?;
    m.add_function(wrap_pyfunction!(game_layout, m)?)?;
    m.add_function(wrap_pyfunction!(win_now_score, m)?)?;
    m.add("NN_OUT", NN_OUT)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("RECORD_VERSION", records::RECORD_VERSION)?;
    m.add("WIDTH", WIDTH)?;
    m.add("HEIGHT", cb::HEIGHT)?;
    Ok(())
}
