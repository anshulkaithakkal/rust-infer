use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use rust_infer::cli::{self, Command, Generate};
use rust_infer::model::Gpt2;
use rust_infer::sampler::Sampler;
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
        Command::Generate(options) => generate(&options).map(|()| true),
        Command::Xray { model, reference } => run_xray(&model, &reference),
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

fn load(folder: &Path) -> Result<Gpt2, String> {
    Gpt2::load(folder).map_err(|e| format!("cannot load the model in {}: {e}", folder.display()))
}

fn generate(options: &Generate) -> Result<(), String> {
    let model = load(&options.model)?;
    let tokenizer = Tokenizer::gpt2();
    if model.config.vocab_size != tokenizer.vocab_size() {
        return Err("this model does not use the GPT-2 vocabulary".into());
    }
    let mut sampler = Sampler::new(options.temperature, options.top_k, options.seed);

    let mut tokens = tokenizer.encode(&options.prompt);
    if tokens.is_empty() {
        // GPT-2 saw this marker between documents, so it means "start fresh".
        tokens.push(END_OF_TEXT);
    }
    let (used, context) = (tokens.len(), model.config.context);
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
    let mut made = 0;
    while made < options.count && tokens.len() < context {
        let next = sampler.sample(&model.next_logits(&tokens));
        made += 1;
        if next == END_OF_TEXT {
            break;
        }
        tokens.push(next);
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

/// Returns whether every stage matched.
fn run_xray(model: &Path, reference: &Path) -> Result<bool, String> {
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
