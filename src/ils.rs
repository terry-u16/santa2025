use crate::{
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

#[derive(clap::ValueEnum, Clone, Copy, Debug)]
pub enum CrossSizeKind {
    #[value(name = "rand")]
    Rand,
    #[value(name = "minus1")]
    Minus1,
    #[value(name = "plus1_2to1")]
    Plus1_2to1,
    #[value(name = "plus1_3to2")]
    Plus1_3to2,
}

#[derive(Clone, Copy, Debug)]
enum ResolvedCrossSizeKind {
    Minus1,
    Plus1_2to1,
    Plus1_3to2,
}

impl ResolvedCrossSizeKind {
    fn as_str(&self) -> &'static str {
        match self {
            ResolvedCrossSizeKind::Minus1 => "minus1",
            ResolvedCrossSizeKind::Plus1_2to1 => "plus1_2to1",
            ResolvedCrossSizeKind::Plus1_3to2 => "plus1_3to2",
        }
    }
}

pub fn iterative_local_search(
    n_spec: Vec<usize>,
    no_improve_limit: usize,
    ils_temperature: f64,
    reset_prob: f64,
    cross_size: bool,
    cross_size_kind: CrossSizeKind,
    cross_size_tries: usize,
    path: &str,
) -> anyhow::Result<()> {
    assert!(ils_temperature > 0.0, "ils_temperature must be positive");
    assert!(reset_prob >= 0.0, "reset_prob must be non-negative");
    if cross_size {
        assert!(
            cross_size_tries >= 1,
            "cross_size_tries must be >= 1 when cross_size is enabled"
        );
    }

    let datetime = time::OffsetDateTime::now_local()
        .unwrap()
        .format(DATETIME_FORMAT)
        .unwrap();

    let loaded_trees = io::load(path).context("Failed to load trees")?;
    let updater = io::SolutionUpdater::new(path)?;
    let sender = updater.sender();

    println!("[{}] Starting Iterative Local Search...", datetime);

    let thread_count = num_cpus::get();
    let cases = generate_cases(&n_spec, thread_count);

    println!("Parameters:");
    println!("  No improve limit: {}", no_improve_limit);
    println!("  ILS temperature: {}", ils_temperature);
    println!("  Reset probability factor: {}", reset_prob);
    println!("  Cross-size init: {}", cross_size);
    if cross_size {
        println!("  Cross-size kind: {:?}", cross_size_kind);
        println!("  Cross-size tries: {}", cross_size_tries);
    }
    println!("  Thread count: {:?}", thread_count);
    println!("  Cases to be processed: {:?}", cases);

    if cases.len() > num_cpus::get() {
        let message = format!(
            "Warning: The number of jobs ({}) exceeds the number of logical CPUs ({}). Performance may degrade due to context switching.",
            cases.len(),
            num_cpus::get()
        );
        println!("{}", message.yellow().bold());
    }

    let mut handles = vec![];

    for n in cases {
        let init_trees = loaded_trees[n - 1].clone();
        let lower_seed = if cross_size && n >= 2 {
            Some(loaded_trees[n - 2].clone())
        } else {
            None
        };
        let upper_seed = if cross_size && n < loaded_trees.len() {
            Some(loaded_trees[n].clone())
        } else {
            None
        };
        let sender = sender.clone();
        let handle = std::thread::spawn(move || {
            ils_main(
                init_trees,
                lower_seed,
                upper_seed,
                no_improve_limit,
                ils_temperature,
                reset_prob,
                cross_size,
                cross_size_kind,
                cross_size_tries,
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

fn ils_main(
    init_trees: Vec<Tree>,
    lower_seed: Option<Vec<Tree>>,
    upper_seed: Option<Vec<Tree>>,
    no_improve_limit: usize,
    ils_temperature: f64,
    reset_prob: f64,
    cross_size: bool,
    cross_size_kind: CrossSizeKind,
    cross_size_tries: usize,
    sender: Sender<Message>,
) -> anyhow::Result<()> {
    let mut rng = Pcg64Dxsm::from_os_rng();

    let loaded_init_trees = init_trees;
    let init_trees = select_init_trees(
        "start",
        loaded_init_trees.as_slice(),
        lower_seed.as_ref(),
        upper_seed.as_ref(),
        cross_size,
        cross_size_kind,
        cross_size_tries,
        &mut rng,
    );

    let mut best_score = normal_annealer::single::calc_actual_score(&init_trees);
    let mut init_score = best_score;
    let mut ils_score = best_score;
    let mut score_queue = VecDeque::new();
    let mut score_ellipsis = false;
    let mut ils_trees = TreeSet::new(init_trees.clone());
    let n = ils_trees.len();

    loop {
        // kickを実行
        let mut current_trees = loop {
            match normal_annealer::loose_and_tighten::run(
                ils_trees.trees(),
                1e-3,
                1e-6,
                1.0,
                &mut rng,
            ) {
                Ok(kicked_trees) => {
                    if !ils_trees.is_within_default_bottleneck_threshold(&kicked_trees, true) {
                        break kicked_trees;
                    }
                }
                Err(_) => continue,
            }
        };
        let mut not_improved_count = 0;
        let mut current_score = normal_annealer::single::calc_actual_score(&current_trees);

        // 局所探索
        loop {
            // 局所探索中の焼きなましの実行時間は短めにしている
            let Ok(new_trees) =
                normal_annealer::loose_and_tighten::run(&current_trees, 1e-3, 1e-6, 0.2, &mut rng)
            else {
                continue;
            };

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
        let env = normal_annealer::single::Env::new(n, 1e-3, 1e-6);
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
        let new_score = normal_annealer::single::calc_actual_score(&new_trees);

        if current_score.change_min(new_score) {
            current_trees = new_trees;
            current_score = new_score;
        }

        // ベスト更新の確認
        let updated_best_score = best_score > current_score;
        if updated_best_score {
            best_score = current_score;
            sender
                .send(Message::Update(Candidate::new(n, current_trees.clone())))
                .unwrap();
        }

        // ILSの受理判定（焼きなまし的に行う）
        let score_diff = current_score - ils_score;
        let accepted =
            score_diff <= 0.0 || rng.random_bool(f64::exp(-score_diff / ils_temperature));

        if accepted {
            ils_score = current_score;
            ils_trees = TreeSet::new(current_trees);
        }

        // リセット判定
        let should_reset =
            random_reset(ils_score, best_score, ils_temperature, reset_prob, &mut rng);

        // スコア表示
        print_score(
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
            let reset_trees = select_init_trees(
                "reset",
                loaded_init_trees.as_slice(),
                lower_seed.as_ref(),
                upper_seed.as_ref(),
                cross_size,
                cross_size_kind,
                cross_size_tries,
                &mut rng,
            );
            let reset_score = normal_annealer::single::calc_actual_score(&reset_trees);

            score_queue.clear();
            score_queue.push_back(reset_score);
            score_ellipsis = false;
            init_score = reset_score;
            ils_score = reset_score;
            ils_trees = TreeSet::new(reset_trees);
        } else if accepted {
            const SCORE_HISTORY_LEN: usize = 4;
            score_queue.push_back(current_score);

            if score_queue.len() > SCORE_HISTORY_LEN {
                score_queue.pop_front();
                score_ellipsis = true;
            }
        }
    }
}

fn select_init_trees(
    reason: &'static str,
    loaded_init_trees: &[Tree],
    lower_seed: Option<&Vec<Tree>>,
    upper_seed: Option<&Vec<Tree>>,
    cross_size: bool,
    cross_size_kind: CrossSizeKind,
    cross_size_tries: usize,
    rng: &mut impl Rng,
) -> Vec<Tree> {
    let n = loaded_init_trees.len();
    if !cross_size {
        return loaded_init_trees.to_vec();
    }

    let Some(kind) = resolve_cross_size_kind(n, cross_size_kind, lower_seed, upper_seed, rng)
    else {
        println!(
            "[ils] n={} {} init=cross-size kind={:?} not feasible -> fallback=loaded",
            n, reason, cross_size_kind
        );
        return loaded_init_trees.to_vec();
    };

    match generate_cross_size_init(n, kind, cross_size_tries, lower_seed, upper_seed, rng) {
        Ok(Some(result)) => {
            println!(
                "[ils] n={} {} init=cross-size kind={} tries={} success={} best_init_score={:.6}",
                n,
                reason,
                kind.as_str(),
                cross_size_tries,
                result.success_count,
                result.best_score,
            );
            result.best_trees
        }
        Ok(None) => {
            println!(
                "[ils] n={} {} init=cross-size kind={} tries={} success=0 -> fallback=loaded",
                n,
                reason,
                kind.as_str(),
                cross_size_tries
            );
            loaded_init_trees.to_vec()
        }
        Err(e) => {
            println!(
                "[ils] n={} {} init=cross-size kind={:?} tries={} failed ({}) -> fallback=loaded",
                n, reason, kind, cross_size_tries, e
            );
            loaded_init_trees.to_vec()
        }
    }
}

fn resolve_cross_size_kind(
    n: usize,
    kind: CrossSizeKind,
    lower_seed: Option<&Vec<Tree>>,
    upper_seed: Option<&Vec<Tree>>,
    rng: &mut impl Rng,
) -> Option<ResolvedCrossSizeKind> {
    let has_lower = lower_seed.is_some();
    let has_upper = upper_seed.is_some();

    let minus1_ok = has_lower && n >= 4;
    let plus1_ok = has_upper && n <= 199;

    match kind {
        CrossSizeKind::Minus1 => minus1_ok.then_some(ResolvedCrossSizeKind::Minus1),
        CrossSizeKind::Plus1_2to1 => plus1_ok.then_some(ResolvedCrossSizeKind::Plus1_2to1),
        CrossSizeKind::Plus1_3to2 => plus1_ok.then_some(ResolvedCrossSizeKind::Plus1_3to2),
        CrossSizeKind::Rand => {
            let mut candidates = Vec::with_capacity(3);
            if minus1_ok {
                candidates.push(ResolvedCrossSizeKind::Minus1);
            }
            if plus1_ok {
                candidates.push(ResolvedCrossSizeKind::Plus1_2to1);
                candidates.push(ResolvedCrossSizeKind::Plus1_3to2);
            }

            if candidates.is_empty() {
                return None;
            }

            Some(candidates[rng.random_range(0..candidates.len())])
        }
    }
}

struct CrossSizeInitResult {
    best_trees: Vec<Tree>,
    best_score: f64,
    success_count: usize,
}

fn generate_cross_size_init(
    n: usize,
    kind: ResolvedCrossSizeKind,
    tries: usize,
    lower_seed: Option<&Vec<Tree>>,
    upper_seed: Option<&Vec<Tree>>,
    rng: &mut impl Rng,
) -> anyhow::Result<Option<CrossSizeInitResult>> {
    const INIT_HIGH_TEMP: f64 = 1e-3;
    const INIT_LOW_TEMP: f64 = 1e-6;
    const INIT_DURATION_MUL: f64 = 1.0;

    let (seed, remove_count, add_count) = match kind {
        ResolvedCrossSizeKind::Minus1 => (lower_seed.context("lower seed missing")?, 1, 2),
        ResolvedCrossSizeKind::Plus1_2to1 => (upper_seed.context("upper seed missing")?, 2, 1),
        ResolvedCrossSizeKind::Plus1_3to2 => (upper_seed.context("upper seed missing")?, 3, 2),
    };

    let mut success_count = 0usize;
    let mut best_trees: Option<Vec<Tree>> = None;
    let mut best_score = f64::INFINITY;

    for _ in 0..tries {
        let Ok(trees) = normal_annealer::loose_and_tighten::run_with_counts(
            seed.as_slice(),
            INIT_HIGH_TEMP,
            INIT_LOW_TEMP,
            INIT_DURATION_MUL,
            remove_count,
            add_count,
            rng,
        ) else {
            continue;
        };

        if trees.len() != n {
            continue;
        }

        success_count += 1;
        let score = normal_annealer::single::calc_actual_score(&trees);
        if score < best_score {
            best_score = score;
            best_trees = Some(trees);
        }
    }

    Ok(best_trees.map(|best_trees| CrossSizeInitResult {
        best_trees,
        best_score,
        success_count,
    }))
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

fn random_reset(
    score: f64,
    best_score: f64,
    ils_temperature: f64,
    reset_prob: f64,
    rng: &mut impl Rng,
) -> bool {
    let delta_score = score - best_score;

    if delta_score <= 0.0 {
        return false;
    }

    // 悪化量Δのとき、リセット確率は reset_prob * (Δ/ils_temperature)^2 とする
    let x = delta_score / ils_temperature;
    let prob = (reset_prob * x * x).min(1.0);
    rng.random_bool(prob)
}

fn print_score(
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
        &format!("N={: >3} | {}", n, format_score(init_score)),
        Rgb::WHITE,
    );

    if score_ellipsis {
        push_str(&mut output, " -> ......", Rgb::WHITE);
    }

    for &score in score_queue.iter() {
        let color = get_color(score, init_score);
        push_str(&mut output, " -> ", Rgb::WHITE);
        push_str(&mut output, &format_score(score), color);
    }

    if updated_best_score {
        push_str(&mut output, " -> ", Rgb::WHITE);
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
        push_str(&mut output, " -> ", Rgb::WHITE);
        push_str(&mut output, &format_score(current_score), color);

        if accepted {
            push_str(&mut output, " [Accepted]", Rgb::BLUE);
        } else {
            push_str(&mut output, " [Rejected]", Rgb::RED);
        }

        if should_reset {
            write!(&mut output, "{}", "[Reset]".yellow().bold()).unwrap();
        }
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
