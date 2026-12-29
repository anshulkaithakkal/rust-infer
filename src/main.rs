use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rust_infer::bench;
use rust_infer::cli::{self, Bench, Command, Generate};
use rust_infer::download;
use rust_infer::model::Gpt2;
use rust_infer::sampler::Sampler;
use rust_infer::session::Session;
use rust_infer::tokenizer::{END_OF_TEXT, TextStream, Tokenizer};
use rust_infer::xray;

fn main() -> ExitCode {
    let command = match cli::parse(std::env::args().skip(1)) {
        Ok(command) => command,
        Err(message) => {
            eprintln!("error: {message}\n\n{}", cli::USAGE);
            return ExitCode::from(2);
        }
    };
    let result = match command {
        Command::Help => {
            println!("{}", cli::USAGE);
            Ok(true)
        }
        Command::Version => {
            println!("rust-infer {}", env!("CARGO_PKG_VERSION"));
            Ok(true)
        }
        Command::Download { model } => download_gpt2(model).map(|()| true),
        Command::Generate(options) => generate(&options).map(|()| true),
        Command::Bench(options) => run_bench(&options).map(|()| true),
        Command::Xray { model, reference } => run_xray(model.as_deref(), &reference),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn download_gpt2(folder: Option<PathBuf>) -> Result<(), String> {
    let folder = folder.map_or_else(download::user_folder, Ok)?;
    download::fetch("curl", download::GPT2_URL, &download::GPT2_FILES, &folder)?;
    println!("GPT-2 is ready in {}", folder.display());
    Ok(())
}

fn load(folder: Option<&Path>) -> Result<Gpt2, String> {
    let folder = folder.map_or_else(download::find_model, |folder| Ok(folder.into()))?;
    Gpt2::load(&folder).map_err(|e| format!("cannot load the model in {}: {e}", folder.display()))
}

fn check_vocabulary(model: &Gpt2, tokenizer: &Tokenizer) -> Result<(), String> {
    if model.config.vocab_size != tokenizer.vocab_size() {
        return Err("this model does not use the GPT-2 vocabulary".into());
    }
    Ok(())
}

fn generate(options: &Generate) -> Result<(), String> {
    let model = load(options.model.as_deref())?;
    let tokenizer = Tokenizer::gpt2();
    check_vocabulary(&model, &tokenizer)?;
    let mut sampler = Sampler::new(options.temperature, options.top_k, options.seed);

    // The tokens the session has not read yet: the prompt, then one at a time.
    let mut unread = tokenizer.encode(&options.prompt);
    if unread.is_empty() {
        // GPT-2 saw this marker between documents, so it means "start fresh".
        unread.push(END_OF_TEXT);
    }
    let (used, context) = (unread.len(), model.config.context);
    if used >= context {
        return Err(format!(
            "the prompt is {used} tokens, the limit is {context}"
        ));
    }

    let mut text = TextStream::default();
    let show = |s: &str| {
        let mut out = io::stdout().lock();
        out.write_all(s.as_bytes())
            .and_then(|()| out.flush())
            .map_err(|e| e.to_string())
    };
    show(&options.prompt)?;

    let start = Instant::now();
    let mut session = Session::new(&model);
    let count = options.count.min(context - used);
    let mut made = 0;
    while made < count {
        let next = sampler.sample(&session.next_logits(&unread));
        made += 1;
        if next == END_OF_TEXT {
            break;
        }
        unread = vec![next];
        show(&text.push(&tokenizer.decode(&[next])))?;
    }
    show("\n")?;
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{made} tokens in {seconds:.1} s ({:.2} tokens/s)",
        made as f64 / seconds
    );
    Ok(())
}

fn run_bench(options: &Bench) -> Result<(), String> {
    let model = load(options.model.as_deref())?;
    let tokenizer = Tokenizer::gpt2();
    check_vocabulary(&model, &tokenizer)?;
    let mut prompt = tokenizer.encode(bench::PROMPT);
    if options.prompt_tokens > prompt.len() {
        return Err(format!("--prompt-tokens can be at most {}", prompt.len()));
    }
    prompt.truncate(options.prompt_tokens);
    let context = model.config.context;
    if options.new_tokens > context.saturating_sub(prompt.len()) {
        return Err(format!("the text would not fit in {context} tokens"));
    }

    let report = bench::run(&model, &prompt, options.new_tokens, options.runs);
    println!("{:<10} {:>10} {:>8}", "", "tokens/s", "spread");
    for (name, tokens, seconds) in [
        ("prompt", report.prompt_tokens, &report.prompt_seconds),
        ("generate", report.new_tokens, &report.generate_seconds),
    ] {
        let rate = tokens as f64 / bench::median(seconds);
        let spread = 100.0 * bench::spread(seconds);
        println!("{name:<10} {rate:>10.2} {spread:>7.1}%");
    }
    if let Some(path) = &options.output {
        std::fs::write(path, format!("{:#}\n", report.to_json()))
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Returns whether every stage matched.
fn run_xray(model: Option<&Path>, reference: &Path) -> Result<bool, String> {
    let model = load(model)?;
    let stages = xray::compare(&model, reference)
        .map_err(|e| format!("cannot use {}: {e}", reference.display()))?;

    println!("{:<20} {:>10} {:>10}", "stage", "error", "limit");
    for stage in &stages {
        let mark = if stage.passes() { "ok" } else { "DIFFERS" };
        println!(
            "{:<20} {:>10.1e} {:>10.0e}  {mark}",
            stage.name, stage.error, stage.tolerance
        );
    }
    match stages.iter().find(|stage| !stage.passes()) {
        Some(stage) => println!("\nFirst difference: {}", stage.name),
        None => println!("\nAll {} stages match PyTorch.", stages.len()),
    }
    Ok(stages.iter().all(xray::Stage::passes))
}
