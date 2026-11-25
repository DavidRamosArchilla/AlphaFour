//! `af-kaggle`: persistent solver process for the Kaggle "perfect" agent.
//!
//! Usage: af-kaggle [book.af4b]
//! stdin, one request per line:  "<pos> <mask> <budget_ms>"
//! stdout, one reply per line:   "<v0> <v1> ... <v6> <complete>"
//!   v = weak value of each column for the side to move (+1 win, 0 draw, -1 loss),
//!   -9 = full column, -8 = not solved within the budget; complete = 1 if every legal column solved.

use alphafour_core::board::{Board, WIDTH};
use alphafour_core::solver::{Book, Solver, TransTable};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

fn main() {
    let book = std::env::args().nth(1).and_then(|p| Book::load(&p).ok()).map(Arc::new);
    let tt = Arc::new(TransTable::new(23));
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let parts: Vec<u64> = line.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if parts.len() < 3 {
            continue;
        }
        let b = Board::from_parts(parts[0], parts[1]);
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<()>();
        let st = stop.clone();
        let budget = Duration::from_millis(parts[2]);
        let watchdog = std::thread::spawn(move || {
            if rx.recv_timeout(budget).is_err() {
                st.store(true, Ordering::Relaxed);
            }
        });
        let mut vals = [-9i32; WIDTH];
        let mut complete = true;
        if !b.is_terminal() {
            // centre-first order so partial results cover the most likely moves
            for &col in &[3usize, 2, 4, 1, 5, 0, 6] {
                if !b.can_play(col) {
                    continue;
                }
                if b.is_winning_move(col) {
                    vals[col] = 1;
                    continue;
                }
                let c = b.after(col);
                if c.is_full() {
                    vals[col] = 0;
                    continue;
                }
                if stop.load(Ordering::Relaxed) {
                    vals[col] = -8;
                    complete = false;
                    continue;
                }
                let mut s = Solver::new(tt.clone(), book.clone()).with_stop(stop.clone());
                let v = s.solve(&c, true);
                if s.was_stopped() {
                    vals[col] = -8;
                    complete = false;
                } else {
                    vals[col] = -v;
                }
            }
        }
        let _ = tx.send(());
        let _ = watchdog.join();
        let txt: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
        let _ = writeln!(out, "{} {}", txt.join(" "), complete as u8);
        let _ = out.flush();
    }
}
