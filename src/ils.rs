use crate::{
    IlsCoolingOption, IlsMode,
    common::{annealing, util::ChangeMinMax},
    io::{self, Candidate, DATETIME_FORMAT, Message},
    normal_annealer,
    tree::{Tree, TreeSet},
};
use anyhow::Context as _;
use owo_colors::OwoColorize;
use rand::{Rng, SeedableRng, seq::SliceRandom as _};
use rand_pcg::Pcg64Dxsm;
use std::fmt::Write as _;
use std::{collections::VecDeque, sync::mpsc::Sender};

pub fn iterative_local_search(
    n_spec: Vec<usize>,
    no_improve_limit: usize,
    hc_duration_mul: f64,
    cooling_option: IlsCoolingOption,
    mode: IlsMode,
    path: &str,
) -> anyhow::Result<()> {
    let datetime = time::OffsetDateTime::now_local()
        .unwrap()
        .format(DATETIME_FORMAT)
        .unwrap();

    let loaded_trees = io::load(path).context("Failed to load trees")?;
    let updater = io::SolutionUpdater::new(path)?;
    let sender = updater.sender();
    let cooler = Cooler::new(cooling_option);

    println!("[{}] Starting Iterative Local Search...", datetime);

    let thread_count = num_cpus::get();
    let cases = generate_cases(&n_spec, thread_count);

    println!("Parameters:");
    println!("  No improve limit: {}", no_improve_limit);
    println!("  Thread count: {:?}", thread_count);
    println!("  Hill climbing duration multiplier: {}", hc_duration_mul);
    println!("  Cases to be processed: {:?}", cases);
    cooler.show_params();

    if cases.len() > thread_count {
        let message = format!(
            "Warning: The number of jobs ({}) exceeds the number of logical CPUs ({}). Performance may degrade due to context switching.",
            cases.len(),
            num_cpus::get()
        );
        println!("{}", message.yellow().bold());
    }

    let mut handles = vec![];

    for &n in cases.iter() {
        let init_trees = loaded_trees[n - 1].clone();
        let constraint = match mode {
            IlsMode::Normal => None,
            IlsMode::FixedHeight => Some(crate::tree::FixedAxisConstraint::from_initial_solution(
                &init_trees,
            )),
        };
        let sender = sender.clone();
        let handle = std::thread::spawn(move || {
            ils_main(
                init_trees,
                no_improve_limit,
                hc_duration_mul,
                cooler,
                constraint,
                sender,
            )
            .unwrap();
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }

    Ok(())
}

#[derive(Clone, Copy)]
enum Cooler {
    Constant(ConstantCooler),
    Exponential(ExponentialCooler),
}

impl Cooler {
    fn new(option: IlsCoolingOption) -> Self {
        match option {
            IlsCoolingOption::Constant {
                temperature,
                reset_prob,
            } => Cooler::Constant(ConstantCooler::new(temperature, reset_prob)),
            IlsCoolingOption::Cooling {
                high_temp,
                low_temp,
                cooling_steps,
                reset_solution,
            } => Cooler::Exponential(ExponentialCooler::new(
                high_temp,
                low_temp,
                cooling_steps,
                reset_solution,
            )),
        }
    }

    fn show_params(&self) {
        match self {
            Cooler::Constant(c) => {
                c.show_params();
            }
            Cooler::Exponential(c) => {
                c.show_params();
            }
        }
    }

    fn get_temperature(&self, iteration: usize) -> f64 {
        match self {
            Cooler::Constant(c) => c.get_temperature(iteration),
            Cooler::Exponential(c) => c.get_temperature(iteration),
        }
    }

    fn should_reset(
        &self,
        ils_score: f64,
        best_score: f64,
        iteration: usize,
        rng: &mut impl Rng,
    ) -> bool {
        match self {
            Cooler::Constant(c) => c.should_reset(ils_score, best_score, iteration, rng),
            Cooler::Exponential(c) => c.should_reset(ils_score, best_score, iteration, rng),
        }
    }
}

#[derive(Clone, Copy)]
struct ConstantCooler {
    temperature: f64,
    reset_prob: f64,
}

impl ConstantCooler {
    fn new(ils_temperature: f64, reset_prob: f64) -> Self {
        assert!(ils_temperature > 0.0, "ils_temperature must be positive");
        assert!(reset_prob >= 0.0, "reset_prob must be non-negative");

        Self {
            temperature: ils_temperature,
            reset_prob,
        }
    }

    fn show_params(&self) {
        println!("  Cooling Method: Constant");
        println!("    Temperature: {}", self.temperature);
        println!("    Reset Probability Factor: {}", self.reset_prob);
    }

    fn get_temperature(&self, _iteration: usize) -> f64 {
        self.temperature
    }

    fn should_reset(
        &self,
        ils_score: f64,
        best_score: f64,
        _iteration: usize,
        rng: &mut impl Rng,
    ) -> bool {
        let delta_score = ils_score - best_score;

        if delta_score <= 0.0 {
            return false;
        }

        // 悪化量Δのとき、リセット確率は reset_prob * (Δ/temperature)^2 とする
        let x = delta_score / self.temperature;
        let prob = (self.reset_prob * x * x).min(1.0);
        rng.random_bool(prob)
    }
}

#[derive(Clone, Copy)]
struct ExponentialCooler {
    high_temp: f64,
    low_temp: f64,
    cooling_steps: usize,
    reset_solution: bool,
}

impl ExponentialCooler {
    fn new(high_temp: f64, low_temp: f64, cooling_steps: usize, reset_solution: bool) -> Self {
        assert!(
            high_temp > low_temp,
            "high_temp must be greater than low_temp"
        );
        assert!(low_temp > 0.0, "low_temp must be positive");
        assert!(cooling_steps >= 2, "cooling_steps must be at least 2");

        Self {
            high_temp,
            low_temp,
            cooling_steps,
            reset_solution,
        }
    }

    fn show_params(&self) {
        println!("  Cooling Method: Exponential");
        println!("    High Temperature: {}", self.high_temp);
        println!("    Low Temperature: {}", self.low_temp);
        println!("    Cooling Steps: {}", self.cooling_steps);
        println!("    Reset Solution: {}", self.reset_solution);
    }

    fn get_temperature(&self, iteration: usize) -> f64 {
        let iter = iteration % self.cooling_steps;
        let t = iter as f64 / (self.cooling_steps - 1) as f64;
        self.high_temp * (self.low_temp / self.high_temp).powf(t)
    }

    fn should_reset(
        &self,
        _ils_score: f64,
        _best_score: f64,
        iteration: usize,
        _rng: &mut impl Rng,
    ) -> bool {
        self.reset_solution && ((iteration + 1) % self.cooling_steps == 0)
    }
}

fn ils_main(
    init_trees: Vec<Tree>,
    no_improve_limit: usize,
    hc_duration_mul: f64,
    cooler: Cooler,
    constraint: Option<crate::tree::FixedAxisConstraint>,
    sender: Sender<Message>,
) -> anyhow::Result<()> {
    let mut best_score = normal_annealer::single::calc_actual_score(&init_trees);
    let mut best_trees = TreeSet::new(init_trees.clone());
    let init_score = best_score;
    let mut ils_score = best_score;
    let mut score_queue = VecDeque::new();
    let mut score_ellipsis = false;
    let mut rng = Pcg64Dxsm::from_os_rng();
    let mut ils_trees = best_trees.clone();
    let n = ils_trees.len();
    let mut iteration = 0;

    loop {
        // kickを実行
        let mut current_trees = loop {
            let kicked_trees = if rng.random_bool(crate::warp_kick::WARP_KICK_PROB) {
                // Opposite warp kick
                let Some(ts) =
                    crate::warp_kick::opposite_warp_kick(ils_trees.trees(), constraint, &mut rng)
                else {
                    continue;
                };
                ts
            } else {
                // Existing kick
                match normal_annealer::loose_and_tighten::run(
                    ils_trees.trees(),
                    1e-3,
                    1e-6,
                    1.0,
                    constraint,
                    &mut rng,
                ) {
                    Ok(ts) => ts,
                    Err(_) => continue,
                }
            };

            if ils_trees.is_within_default_bottleneck_threshold(&kicked_trees, true) {
                continue;
            }

            if let Some(constraint) = constraint {
                if !is_feasible(&kicked_trees, constraint) {
                    continue;
                }
            }

            break kicked_trees;
        };
        let mut not_improved_count = 0;
        let mut current_score = normal_annealer::single::calc_actual_score(&current_trees);

        // 局所探索
        loop {
            // 局所探索中の焼きなましの実行時間は短めにする
            let Ok(new_trees) = normal_annealer::loose_and_tighten::run(
                &current_trees,
                1e-3,
                1e-6,
                hc_duration_mul,
                constraint,
                &mut rng,
            ) else {
                continue;
            };

            if let Some(constraint) = constraint {
                if !is_feasible(&new_trees, constraint) {
                    continue;
                }
            }
            let new_score = normal_annealer::single::calc_actual_score(&new_trees);

            if current_score.change_min(new_score) {
                current_trees = new_trees;
                current_score = new_score;
                not_improved_count = 0;
            } else {
                not_improved_count += 1;

                if not_improved_count >= no_improve_limit {
                    break;
                }
            }
        }

        // 長めに焼きなましを実行
        if let Some(constraint) = constraint {
            if !is_feasible(&current_trees, constraint) {
                continue;
            }
        }
        let mut env = normal_annealer::single::Env::new(n, 1e-3, 1e-6);
        if let Some(constraint) = constraint {
            env.set_constraint(constraint);
        }
        let state = normal_annealer::single::State::new(&env, current_trees.clone());
        let (state, _stats) = annealing::run_annealing::<
            normal_annealer::single::Neighbors,
            annealing::SimdSelector,
            128,
        >(
            &env,
            state,
            env.start_temp,
            env.end_temp,
            std::time::Duration::from_millis((n as f64 * 100.0) as u64),
            rng.random(),
        );
        let new_trees = state.trees().clone();
        if let Some(constraint) = constraint {
            if !is_feasible(&new_trees, constraint) {
                continue;
            }
        }
        let new_score = normal_annealer::single::calc_actual_score(&new_trees);

        if current_score.change_min(new_score) {
            current_trees = new_trees;
            current_score = new_score;
        }

        // ベスト更新の確認
        let updated_best_score = best_score > current_score;
        if updated_best_score {
            best_score = current_score;
            best_trees = TreeSet::new(current_trees.clone());
            sender
                .send(Message::Update(Candidate::new(n, current_trees.clone())))
                .unwrap();
        }

        // ILSの受理判定（焼きなまし的に行う）
        let ils_temperature = cooler.get_temperature(iteration);
        let score_diff = current_score - ils_score;
        let accepted =
            score_diff <= 0.0 || rng.random_bool(f64::exp(-score_diff / ils_temperature));

        if accepted {
            ils_score = current_score;
            ils_trees = TreeSet::new(current_trees);
        }

        // リセット判定
        let should_reset = cooler.should_reset(ils_score, best_score, iteration, &mut rng);

        // スコア表示
        print_score(
            iteration,
            init_score,
            &score_queue,
            score_ellipsis,
            n,
            current_score,
            updated_best_score,
            accepted,
            should_reset,
        );

        // スコアキュー等の更新
        if should_reset {
            score_queue.clear();
            score_queue.push_back(best_score);
            score_ellipsis = false;
            ils_score = best_score;
            ils_trees = best_trees.clone();
        } else if accepted {
            const SCORE_HISTORY_LEN: usize = 4;
            score_queue.push_back(current_score);

            if score_queue.len() > SCORE_HISTORY_LEN {
                score_queue.pop_front();
                score_ellipsis = true;
            }
        }

        iteration += 1;
    }
}

fn is_feasible(trees: &[Tree], constraint: crate::tree::FixedAxisConstraint) -> bool {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for t in trees {
        min_x = min_x.min(t.min_x());
        max_x = max_x.max(t.max_x());
        min_y = min_y.min(t.min_y());
        max_y = max_y.max(t.max_y());
    }
    let lx = max_x - min_x;
    let ly = max_y - min_y;
    constraint.is_feasible_lens(lx, ly)
}

fn generate_cases(n_spec: &[usize], parallel_count: usize) -> Vec<usize> {
    let mut cases = n_spec.to_vec();
    let mut rng = Pcg64Dxsm::from_os_rng();

    while cases.len() < parallel_count {
        let mut n_spec = n_spec.to_vec();
        n_spec.shuffle(&mut rng);

        for &n in &n_spec {
            if cases.len() >= parallel_count {
                break;
            }

            cases.push(n);
        }
    }

    cases.sort_unstable();
    cases
}

fn print_score(
    iter: usize,
    init_score: f64,
    score_queue: &VecDeque<f64>,
    score_ellipsis: bool,
    n: usize,
    current_score: f64,
    updated_best_score: bool,
    accepted: bool,
    should_reset: bool,
) {
    // スコア表示
    let mut output = String::new();
    push_str(
        &mut output,
        &format!(
            "N:{: >3}/iter:{: >4} | {}",
            n,
            iter,
            format_score(init_score)
        ),
        Rgb::WHITE,
    );

    if score_ellipsis {
        push_str(&mut output, ", ......", Rgb::WHITE);
    }

    for &score in score_queue.iter() {
        let color = get_color(score, init_score);
        push_str(&mut output, ", ", Rgb::WHITE);
        push_str(&mut output, &format_score(score), color);
    }

    if updated_best_score {
        push_str(&mut output, ", ", Rgb::WHITE);
        write!(
            &mut output,
            "{}",
            format!("{} [Updated!]", format_score(current_score))
                .green()
                .bold()
        )
        .unwrap();
    } else {
        let color = get_color(current_score, init_score);
        push_str(&mut output, ", ", Rgb::WHITE);
        push_str(&mut output, &format_score(current_score), color);

        if accepted {
            push_str(&mut output, " [Accepted]", Rgb::BLUE);
        } else {
            push_str(&mut output, " [Rejected]", Rgb::RED);
        }
    }

    if should_reset {
        write!(&mut output, "{}", "[Reset]".yellow().bold()).unwrap();
    }

    println!("{}", output);
}

fn push_str(s: &mut String, text: &str, color: Rgb) {
    write!(s, "{}", text.truecolor(color.r, color.g, color.b)).unwrap();
}

fn get_color(score: f64, init_score: f64) -> Rgb {
    if score >= init_score {
        let delta = score - init_score;
        let t = (delta / 3e-2).sqrt().min(1.0);
        Rgb::WHITE.lerp(&Rgb::RED, t)
    } else {
        let delta = init_score - score;
        let t = (delta / 3e-3).sqrt().min(1.0);
        Rgb::WHITE.lerp(&Rgb::BLUE, t)
    }
}

fn format_score(score: f64) -> String {
    let score = (score * 1e6).round() as i64;
    format!("{}", score)
}

#[derive(Clone, Copy)]
struct Rgb {
    r: u8,
    g: u8,
    b: u8,
}

impl Rgb {
    const WHITE: Rgb = Rgb::new(0xcc, 0xcc, 0xcc);
    const RED: Rgb = Rgb::new(0xf1, 0x4c, 0x4c);
    const BLUE: Rgb = Rgb::new(0x3b, 0x8e, 0xea);

    const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    const fn lerp(&self, other: &Rgb, t: f64) -> Rgb {
        Rgb::new(
            Rgb::lerp_u8(self.r, other.r, t),
            Rgb::lerp_u8(self.g, other.g, t),
            Rgb::lerp_u8(self.b, other.b, t),
        )
    }

    const fn lerp_u8(a: u8, b: u8, t: f64) -> u8 {
        (a as f64 + (b as f64 - a as f64) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    }
}
