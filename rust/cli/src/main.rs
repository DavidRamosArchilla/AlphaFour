//! `af` — command-line tools for the AlphaFour engine.
//!
//!   af perft <depth>
//!   af solve <moves> [--weak]                 analyse one position (moves 1-7)
//!   af pons <file>... [--weak] [--threads N] [--tt-log2 K]
//!   af book --depth D --out FILE [--threads N] [--tt-log2 K]
//!   af bench [--threads N] [--games N] [--visits N]

use alphafour_core::batch::{SelfPlayEngine, NN_OUT};
use alphafour_core::board::{perft_distinct, Board, WIDTH};
use alphafour_core::mcts::SearchParams;
use alphafour_core::rng::splitmix64;
use alphafour_core::solver::{analyze_batch, solve_batch, Book, Solver, TransTable};
use std::collections::HashMap as FxHashMap;
use std::sync::Arc;
use std::time::Instant;

fn arg_val(args: &[String], name: &str, default: &str) -> String {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.to_string())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn pool(n: usize) -> rayon::ThreadPool {
    let n = if n == 0 { std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4) } else { n };
    rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "perft" => {
            let d: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
            let t = Instant::now();
            for (i, c) in perft_distinct(Board::new(), d).iter().enumerate() {
                println!("ply {i:2}: {c}");
            }
            eprintln!("{:.2}s", t.elapsed().as_secs_f64());
        }
        "solve" => {
            let moves = args.get(2).cloned().unwrap_or_default();
            let weak = has_flag(&args, "--weak");
            let b = Board::from_moves(&moves, 1).expect("bad moves");
            println!("{b}");
            let tt = Arc::new(TransTable::new(arg_val(&args, "--tt-log2", "24").parse().unwrap()));
            let mut s = Solver::new(tt, None);
            let t = Instant::now();
            let a = s.analyze(&b, weak);
            println!("scores: {a:?}");
            println!("nodes {} time {:.3}s", s.nodes, t.elapsed().as_secs_f64());
        }
        "pons" => cmd_pons(&args),
        "book" => cmd_book(&args),
        "bench" => cmd_bench(&args),
        _ => {
            eprintln!("usage: af perft|solve|pons|book|bench ...");
        }
    }
}

/// Validate the solver on Pascal Pons' benchmark files ("<moves> <score>" per line).
fn cmd_pons(args: &[String]) {
    let weak = has_flag(args, "--weak");
    let threads: usize = arg_val(args, "--threads", "0").parse().unwrap();
    let tt_log2: u32 = arg_val(args, "--tt-log2", "24").parse().unwrap();
    let files: Vec<&String> = args[2..].iter().filter(|a| !a.starts_with("--") && a.parse::<u64>().is_err()).collect();
    let p = pool(threads);
    let mut all_ok = true;
    for f in files {
        let text = std::fs::read_to_string(f).expect("read");
        let mut boards = Vec::new();
        let mut expect = Vec::new();
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let (Some(m), Some(s)) = (it.next(), it.next()) else { continue };
            let Ok(b) = Board::from_moves(m, 1) else { continue };
            let Ok(s) = s.parse::<i32>() else { continue };
            boards.push(b);
            expect.push(s);
        }
        // fresh table per file so timings are comparable
        let tt = Arc::new(TransTable::new(tt_log2));
        let t = Instant::now();
        let got = solve_batch(&p, &tt, &None, &boards, weak);
        let dt = t.elapsed().as_secs_f64();
        let mut wrong = 0;
        for (g, e) in got.iter().zip(expect.iter()) {
            let e = if weak { e.signum() } else { *e };
            if g != &e {
                wrong += 1;
            }
        }
        all_ok &= wrong == 0;
        println!(
            "{f}: {} positions, {} wrong, {:.3}s total, {:.2} ms/position (wall, {} threads)",
            boards.len(),
            wrong,
            dt,
            1000.0 * dt / boards.len().max(1) as f64,
            p.current_num_threads()
        );
    }
    if !all_ok {
        std::process::exit(1);
    }
}

/// Build an opening book with exact scores for every canonical position up to `depth` plies.
fn cmd_book(args: &[String]) {
    let depth: usize = arg_val(args, "--depth", "4").parse().unwrap();
    let out = arg_val(args, "--out", "book.af4b");
    let threads: usize = arg_val(args, "--threads", "0").parse().unwrap();
    let tt_log2: u32 = arg_val(args, "--tt-log2", "26").parse().unwrap();
    let weak = has_flag(args, "--weak");
    let p = pool(threads);
    // enumerate canonical non-terminal positions per ply
    let mut layers: Vec<Vec<Board>> = vec![vec![Board::new()]];
    for d in 0..depth {
        let mut seen: FxHashMap<u64, Board> = FxHashMap::default();
        for b in &layers[d] {
            for c in 0..WIDTH {
                if b.can_play(c) && !b.is_winning_move(c) {
                    let nb = b.after(c);
                    if !nb.is_terminal() {
                        let (cb, _) = nb.canonical();
                        seen.entry(cb.key()).or_insert(cb);
                    }
                }
            }
        }
        let mut v: Vec<Board> = seen.into_values().collect();
        v.sort_by_key(|b| b.key());
        eprintln!("ply {}: {} canonical positions", d + 1, v.len());
        layers.push(v);
    }
    let tt = Arc::new(TransTable::new(tt_log2));
    let mut scores: FxHashMap<u64, i32> = FxHashMap::default();
    let t = Instant::now();
    // deepest layer: full solves
    let deepest = &layers[depth];
    let chunk = 256;
    for (i, part) in deepest.chunks(chunk).enumerate() {
        let r = solve_batch(&p, &tt, &None, part, weak);
        for (b, s) in part.iter().zip(r) {
            scores.insert(b.key(), s);
        }
        eprintln!("  solved {}/{} at ply {depth} ({:.0}s)", (i * chunk + part.len()), deepest.len(), t.elapsed().as_secs_f64());
    }
    // shallower layers by negamax over children
    for d in (0..depth).rev() {
        for b in &layers[d] {
            let mut best = i32::MIN;
            for c in 0..WIDTH {
                if !b.can_play(c) {
                    continue;
                }
                let s = if b.is_winning_move(c) {
                    if weak { 1 } else { alphafour_core::solver::win_now_score(b.ply()) }
                } else {
                    let nb = b.after(c);
                    if nb.is_full() {
                        0
                    } else {
                        -scores[&nb.canonical_key()]
                    }
                };
                best = best.max(s);
            }
            scores.insert(b.key(), best);
        }
    }
    let entries: Vec<(u64, i8)> = scores.iter().map(|(&k, &s)| (k, s as i8)).collect();
    let book = Book::from_entries(entries, depth as u32);
    book.save(&out).expect("save");
    let root = book.get(&Board::new());
    eprintln!("book with {} entries written to {out} ({:.0}s); empty board score {root:?}", book.len(), t.elapsed().as_secs_f64());
    // per-move scores of the empty board, as a sanity check
    let a = analyze_batch(&p, &tt, &Some(Arc::new(book)), &[Board::new()], weak);
    eprintln!("empty board move scores: {:?}", a[0]);
}

fn fake_row(b: &Board, out: &mut [f32]) {
    let mut s = b.key() ^ 0x1234_5678;
    for o in out.iter_mut().take(7) {
        *o = ((splitmix64(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
    }
    let a = (splitmix64(&mut s) >> 40) as f32 / (1u64 << 24) as f32;
    out[7] = a * 0.9;
    out[8] = 0.1;
    out[9] = (1.0 - a) * 0.9;
    out[10] = 10.0;
}

/// CPU-side throughput of the self-play engine with a trivial evaluator.
fn cmd_bench(args: &[String]) {
    let threads: usize = arg_val(args, "--threads", "0").parse().unwrap();
    let games: usize = arg_val(args, "--games", "1024").parse().unwrap();
    let visits: u32 = arg_val(args, "--visits", "600").parse().unwrap();
    let secs: f64 = arg_val(args, "--seconds", "10").parse().unwrap();
    let threads = if threads == 0 { std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4) } else { threads };
    let params = SearchParams { full_visits: visits, fast_visits: visits / 6, ..Default::default() };
    let mut eng = SelfPlayEngine::new(params, games, 2, threads, 22, 1);
    let mut out = vec![vec![0i64; 2 * games]; 2];
    let mut res: Vec<Vec<f32>> = vec![Vec::new(), Vec::new()];
    let mut first = [true, true];
    let t = Instant::now();
    let mut evals = 0u64;
    let mut eval_time = 0.0;
    while t.elapsed().as_secs_f64() < secs {
        for g in 0..2 {
            let r = if first[g] { None } else { Some(res[g].as_slice()) };
            let n = eng.step(g, r, 0, &mut out[g]);
            first[g] = false;
            let te = Instant::now();
            res[g].resize(n * NN_OUT, 0.0);
            for i in 0..n {
                let b = Board::from_parts(out[g][2 * i] as u64, out[g][2 * i + 1] as u64);
                fake_row(&b, &mut res[g][i * NN_OUT..(i + 1) * NN_OUT]);
            }
            eval_time += te.elapsed().as_secs_f64();
            evals += n as u64;
        }
    }
    let dt = t.elapsed().as_secs_f64();
    let st = eng.stats(false);
    println!(
        "threads {threads} games {} : {:.0} sims/s, {:.0} evals/s, {:.1} games/s, {:.0} samples/s, cache hit/req {:.2}, eval share {:.0}%",
        2 * games,
        st.sims as f64 / dt,
        evals as f64 / dt,
        st.games as f64 / dt,
        st.samples as f64 / dt,
        st.cache_hits as f64 / st.nn_requests.max(1) as f64,
        100.0 * eval_time / dt
    );
    println!("first wins {} second wins {} draws {} adjudicated {} mean plies {:.1}", st.first_wins, st.second_wins, st.draws, st.adjudicated, st.plies as f64 / st.games.max(1) as f64);
}
