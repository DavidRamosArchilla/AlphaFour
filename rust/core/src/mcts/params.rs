/// Search and self-play parameters. Defaults follow the plan's recipe.
#[derive(Clone, Debug)]
pub struct SearchParams {
    /// PUCT exploration: c(s) = c_init + ln((N + c_base + 1) / c_base).
    pub c_init: f32,
    pub c_base: f32,
    /// First-play urgency: unvisited Q = Q_parent - fpu_reduction * sqrt(Σ visited priors).
    pub fpu_reduction: f32,
    /// FPU reduction at a root that received Dirichlet noise.
    pub fpu_root_noised: f32,
    /// Softmax temperature applied to network priors.
    pub policy_temp: f32,
    pub dirichlet_alpha: f32,
    pub dirichlet_eps: f32,
    /// Playout-cap randomization: full searches (noise, recorded) vs fast searches.
    pub full_visits: u32,
    pub fast_visits: u32,
    pub p_full: f32,
    /// Move-selection temperature for the first `temp_plies` searched plies, then `final_temperature`.
    pub temp_plies: u32,
    pub temperature: f32,
    pub final_temperature: f32,
    /// Exact rule-based tactics at expansion (win-in-1, forced block, losing-move pruning).
    pub tactics: bool,
    /// MCTS-Solver: propagate proven W/D/L bounds and use them in selection.
    pub solver_bounds: bool,
    /// Keep the subtree of the played move.
    pub tree_reuse: bool,
    /// Probability that a self-play game starts with a random prefix sampled from the raw policy.
    pub prefix_prob: f32,
    pub prefix_max: u32,
    pub prefix_temp: f32,
    /// Record fast-search positions too (flag FULL unset).
    pub record_fast: bool,
    /// Record positions with a single non-losing move.
    pub record_forced: bool,
    /// End games as soon as the root is proven (bounds required).
    pub adjudicate: bool,
    /// Max simulations resolved without the network per engine step and game (stall guard).
    pub max_resolved_per_step: u32,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            c_init: 2.0,
            c_base: 19652.0,
            fpu_reduction: 0.25,
            fpu_root_noised: 0.0,
            policy_temp: 1.0,
            dirichlet_alpha: 1.0,
            dirichlet_eps: 0.25,
            full_visits: 600,
            fast_visits: 100,
            p_full: 0.25,
            temp_plies: 6,
            temperature: 1.0,
            final_temperature: 0.0,
            tactics: true,
            solver_bounds: true,
            tree_reuse: true,
            prefix_prob: 0.5,
            prefix_max: 8,
            prefix_temp: 2.0,
            record_fast: false,
            record_forced: false,
            adjudicate: true,
            max_resolved_per_step: 20_000,
        }
    }
}

impl SearchParams {
    /// Settings for evaluation / play: no noise, no temperature, single budget.
    pub fn for_play(visits: u32) -> Self {
        SearchParams {
            dirichlet_eps: 0.0,
            full_visits: visits,
            fast_visits: visits,
            p_full: 1.0,
            temp_plies: 0,
            temperature: 0.0,
            prefix_prob: 0.0,
            ..Default::default()
        }
    }

    /// Strictly pure AlphaZero search (ablation): no tactics, no solver bounds.
    pub fn pure(mut self) -> Self {
        self.tactics = false;
        self.solver_bounds = false;
        self.adjudicate = false;
        self
    }
}
