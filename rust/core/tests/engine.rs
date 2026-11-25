//! Integration tests for MCTS and the batched engines using fake / oracle evaluators.

use alphafour_core::batch::{AnalysisEngine, SelfPlayEngine, Searcher, NN_OUT};
use alphafour_core::board::{Board, WIDTH};
use alphafour_core::mcts::{Search, SearchParams, SimResult, NoCache};
use alphafour_core::records::flags;
use alphafour_core::rng::{splitmix64, Rng};
use alphafour_core::solver::{Solver, TransTable};
use std::sync::Arc;

/// Deterministic pseudo-random evaluator (asymmetric on purpose).
fn fake_row(b: &Board) -> [f32; NN_OUT] {
    let mut s = b.key() ^ 0xABCDEF;
    let mut row = [0f32; NN_OUT];
    for i in 0..7 {
        row[i] = ((splitmix64(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 3.0 - 1.5;
    }
    let a = (splitmix64(&mut s) >> 40) as f32 / (1u64 << 24) as f32;
    let d = 0.2 * ((splitmix64(&mut s) >> 40) as f32 / (1u64 << 24) as f32);
    row[7] = a * (1.0 - d);
    row[8] = d;
    row[9] = (1.0 - a) * (1.0 - d);
    row[10] = 10.0;
    row
}

fn eval_rows(out: &[i64], n: usize, f: &dyn Fn(&Board) -> [f32; NN_OUT]) -> Vec<f32> {
    let mut v = Vec::with_capacity(n * NN_OUT);
    for i in 0..n {
        let b = Board::from_parts(out[2 * i] as u64, out[2 * i + 1] as u64);
        v.extend_from_slice(&f(&b));
    }
    v
}

fn run_selfplay(threads: usize, steps: usize, params: SearchParams) -> (Vec<u8>, usize) {
    let gpg = 48;
    let mut eng = SelfPlayEngine::new(params, gpg, 2, threads, 14, 777);
    let mut out = vec![vec![0i64; 2 * gpg]; 2];
    let mut res: Vec<Option<Vec<f32>>> = vec![None, None];
    for _ in 0..steps {
        for g in 0..2 {
            let n = eng.step(g, res[g].as_deref(), 0, &mut out[g]);
            res[g] = Some(eval_rows(&out[g], n, &fake_row));
        }
    }
    let (s, gms) = eng.drain();
    (bytemuck::cast_slice(&s).to_vec(), gms.len())
}

#[test]
fn selfplay_is_deterministic_across_thread_counts() {
    let p = SearchParams { full_visits: 64, fast_visits: 16, ..Default::default() };
    let (a, ga) = run_selfplay(1, 300, p.clone());
    let (b, gb) = run_selfplay(8, 300, p);
    assert!(ga > 10, "too few games finished: {ga}");
    assert_eq!(ga, gb);
    assert_eq!(a, b);
}

#[test]
fn selfplay_records_are_consistent() {
    for pure in [false, true] {
        let mut p = SearchParams { full_visits: 48, fast_visits: 12, ..Default::default() };
        if pure {
            p = p.pure();
        }
        let gpg = 32;
        let mut eng = SelfPlayEngine::new(p, gpg, 2, 4, 14, 5);
        let mut out = vec![vec![0i64; 2 * gpg]; 2];
        let mut res: Vec<Option<Vec<f32>>> = vec![None, None];
        for _ in 0..400 {
            for g in 0..2 {
                let n = eng.step(g, res[g].as_deref(), 0, &mut out[g]);
                res[g] = Some(eval_rows(&out[g], n, &fake_row));
            }
        }
        let (samples, games) = eng.drain();
        assert!(!games.is_empty() && !samples.is_empty());
        let mut by_game = std::collections::HashMap::new();
        for g in &games {
            // replay the game
            let mut b = Board::new();
            for &m in &g.moves[..g.n_plies as usize] {
                assert!(b.can_play(m as usize));
                assert!(!b.is_terminal());
                b.play_col(m as usize);
            }
            if g.flags & 1 == 0 {
                let o = b.outcome().expect("non-adjudicated game must end on a terminal position");
                let r = match o {
                    alphafour_core::board::Outcome::FirstWins => 1,
                    alphafour_core::board::Outcome::SecondWins => -1,
                    _ => 0,
                };
                assert_eq!(r, g.result);
            } else {
                assert!(!pure, "pure search must not adjudicate");
            }
            by_game.insert(g.game_seq as u32, *g);
        }
        for s in &samples {
            let Some(g) = by_game.get(&s.game_seq) else { continue };
            let b = Board::from_parts(s.pos, s.mask);
            assert_eq!(b.ply(), s.ply as usize);
            // position must be on the game's path
            let mut r = Board::new();
            for &m in &g.moves[..s.ply as usize] {
                r.play_col(m as usize);
            }
            assert_eq!(r, b, "sample not on game path");
            let expect = if s.ply % 2 == 0 { g.result } else { -g.result };
            assert_eq!(s.outcome, expect);
            assert!(s.flags & flags::FULL != 0);
            let tot: u32 = s.visits.iter().map(|&v| v as u32).sum();
            assert!(tot > 0);
            for c in 0..WIDTH {
                if !b.can_play(c) {
                    assert_eq!(s.visits[c], 0);
                }
            }
            let w: u32 = s.search_wdl.iter().map(|&v| v as u32).sum();
            assert!((w as i64 - 65535).abs() < 4, "wdl sum {w}");
        }
    }
}

#[test]
fn tree_invariants_hold() {
    let mut rng = Rng::new(3);
    for pure in [false, true] {
        let mut p = SearchParams::for_play(400);
        if pure {
            p = p.pure();
        }
        let mut s = Search::new();
        let mut b = Board::new();
        s.reset_to(b);
        for _ in 0..20 {
            if b.is_terminal() {
                break;
            }
            s.begin(400, false, false);
            let mut guard = 0;
            while !s.done(&p) && guard < 10_000 {
                guard += 1;
                match s.simulate(&p, &NoCache, false) {
                    SimResult::NeedEval => {
                        let req = s.pendings()[0].req;
                        let row = fake_row(&req.board);
                        let ev = alphafour_core::cache::NnEval::from_row(&row);
                        s.apply_eval(0, &ev, &p, false);
                        s.clear_pendings();
                    }
                    SimResult::Resolved => {}
                    SimResult::Collision => panic!(),
                }
                s.tree.check_invariants().unwrap();
            }
            let col = s.choose_move(&p, &mut rng, 1.0);
            s.advance(col, true);
            b.play_col(col);
            s.tree.check_invariants().unwrap();
            assert_eq!(s.board, b);
        }
    }
}

/// Oracle evaluator: exact W/D/L from the solver, uniform policy.
fn oracle_row(tt: &Arc<TransTable>, b: &Board) -> [f32; NN_OUT] {
    let mut row = [0f32; NN_OUT];
    let v = if b.is_terminal() { 0 } else { Solver::new(tt.clone(), None).solve(b, true) };
    match v {
        1 => row[7] = 1.0,
        0 => row[8] = 1.0,
        _ => row[9] = 1.0,
    }
    row[10] = 5.0;
    row
}

#[test]
fn mcts_with_oracle_values_plays_value_preserving_moves() {
    let tt = Arc::new(TransTable::new(22));
    let mut rng = Rng::new(11);
    let mut tested = 0;
    for pure in [false, true] {
        let mut p = SearchParams::for_play(200);
        if pure {
            p = p.pure();
        }
        let mut count = 0;
        while count < 60 {
            // random mid-game position
            let mut b = Board::new();
            let plies = 14 + rng.below(14) as usize;
            let mut ok = true;
            for _ in 0..plies {
                let legal = b.legal_cols();
                let cols: Vec<usize> = (0..WIDTH).filter(|&c| legal & (1 << c) != 0).collect();
                b.play_col(cols[rng.below(cols.len() as u32) as usize]);
                if b.is_terminal() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let mut solver = Solver::new(tt.clone(), None);
            let scores = solver.analyze(&b, true);
            let best = scores.iter().flatten().max().cloned().unwrap();
            if scores.iter().flatten().all(|&s| s == best) {
                continue; // trivial position
            }
            let mut se = Searcher::new(p.clone(), 1);
            se.set_board(b);
            se.begin(200);
            let mut out = vec![0i64; 64];
            let mut guard = 0;
            while !se.done() && guard < 5000 {
                guard += 1;
                let n = se.gather(8, &mut out);
                if n > 0 {
                    let rows = eval_rows(&out, n, &|bb: &Board| oracle_row(&tt, bb));
                    se.apply(&rows);
                }
            }
            let col = se.best_move(0.0);
            assert_eq!(scores[col], Some(best), "pure={pure} chose {col} scores {scores:?}\n{b}");
            count += 1;
            tested += 1;
        }
    }
    assert_eq!(tested, 120);
}

#[test]
fn mirrored_requests_flip_policy() {
    // Analyse a position and its mirror: the reported root priors must be mirror images.
    let b = Board::from_moves("12", 1).unwrap();
    let m = b.mirror();
    let mut eng = AnalysisEngine::new(SearchParams::for_play(32), 2, 12, 0);
    eng.load(&[b, m], 32);
    let mut out = vec![0i64; 4];
    let mut res: Option<Vec<f32>> = None;
    for _ in 0..200 {
        let n = eng.step(res.as_deref(), 0, &mut out);
        if eng.is_done() {
            break;
        }
        res = Some(eval_rows(&out, n, &fake_row));
    }
    assert!(eng.is_done());
    let r = eng.results();
    for c in 0..WIDTH {
        assert!((r[0].prior[c] - r[1].prior[WIDTH - 1 - c]).abs() < 1e-6, "{:?} {:?}", r[0].prior, r[1].prior);
    }
}

#[test]
fn tactics_find_win_and_block() {
    let p = SearchParams::for_play(50);
    // X can win in column 4 (index 3) horizontally: X at 1,2,3 bottom row
    let b = Board::from_moves("152637", 1).unwrap();
    assert!(b.is_winning_move(3));
    let mut se = Searcher::new(p.clone(), 0);
    se.set_board(b);
    se.begin(50);
    let mut out = vec![0i64; 64];
    while !se.done() {
        let n = se.gather(4, &mut out);
        if n > 0 {
            let rows = eval_rows(&out, n, &fake_row);
            se.apply(&rows);
        }
    }
    assert_eq!(se.best_move(0.0), 3);
    // O to move must block column 4
    let b = Board::from_moves("15263", 1).unwrap();
    let mut se = Searcher::new(p, 0);
    se.set_board(b);
    se.begin(50);
    while !se.done() {
        let n = se.gather(4, &mut out);
        if n > 0 {
            let rows = eval_rows(&out, n, &fake_row);
            se.apply(&rows);
        }
    }
    assert_eq!(se.best_move(0.0), 3);
}
