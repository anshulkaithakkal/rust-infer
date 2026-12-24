//! Command-line parsing, done by hand to keep the dependency list short.

use std::path::PathBuf;
use std::str::FromStr;

pub const USAGE: &str = "\
rust-infer: GPT-2 inference on the CPU

Usage: rust-infer <command> [options]

Commands:
  generate   Continue a prompt
  xray       Compare every layer with values saved from PyTorch
  help       Show this message
  version    Show the version

Options for generate:
  --prompt TEXT       Text to continue
  --n N               Number of tokens to add (default 50)
  --temperature T     0 always picks the likeliest token (default 0.8)
  --top-k K           Only consider the K likeliest tokens, 0 for all (default 40)
  --seed N            Same seed, same text (default 0)
  --model FOLDER      Holds config.json and model.safetensors (default models/gpt2)

Options for xray:
  --reference FILE    Made by tools/make_reference.py
  --model FOLDER      As above";

#[derive(Debug, PartialEq)]
pub enum Command {
    Help,
    Version,
    Generate(Generate),
    Xray { model: PathBuf, reference: PathBuf },
}

#[derive(Debug, PartialEq)]
pub struct Generate {
    pub model: PathBuf,
    pub prompt: String,
    pub count: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
}

/// Turns raw arguments (without the program name) into a command.
///
/// Returning an error instead of exiting keeps this testable: only `main`
/// decides what a bad command does to the process.
pub fn parse<I>(args: I) -> Result<Command, String>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let command = args.next();
    let mut options = Options::collect(args)?;
    let command = match command.as_deref() {
        None | Some("help" | "--help" | "-h") => Command::Help,
        Some("version" | "--version" | "-V") => Command::Version,
        Some("generate") => {
            let temperature = options.take("temperature")?.unwrap_or(0.8);
            if !(0.0..=100.0).contains(&temperature) {
                return Err("--temperature must be between 0 and 100".into());
            }
            Command::Generate(Generate {
                model: options.model()?,
                prompt: options.take("prompt")?.ok_or("generate needs --prompt")?,
                count: options.take("n")?.unwrap_or(50),
                temperature,
                top_k: options.take("top-k")?.unwrap_or(40),
                seed: options.take("seed")?.unwrap_or(0),
            })
        }
        Some("xray") => Command::Xray {
            model: options.model()?,
            reference: options.take("reference")?.ok_or("xray needs --reference")?,
        },
        Some(other) => return Err(format!("unknown command '{other}'")),
    };
    match options.0.first() {
        Some((name, _)) => Err(format!("unknown option '--{name}'")),
        None => Ok(command),
    }
}

/// The `--name value` pairs that have not been used yet.
struct Options(Vec<(String, String)>);

impl Options {
    fn collect(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options: Vec<(String, String)> = Vec::new();
        while let Some(arg) = args.next() {
            let Some(name) = arg.strip_prefix("--") else {
                return Err(format!("unexpected argument '{arg}'"));
            };
            let value = args.next().ok_or(format!("--{name} needs a value"))?;
            if options.iter().any(|(n, _)| n == name) {
                return Err(format!("--{name} was given twice"));
            }
            options.push((name.to_owned(), value));
        }
        Ok(Self(options))
    }

    fn take<T: FromStr>(&mut self, name: &str) -> Result<Option<T>, String> {
        let Some(i) = self.0.iter().position(|(n, _)| n == name) else {
            return Ok(None);
        };
        let (_, value) = self.0.remove(i);
        match value.parse() {
            Ok(value) => Ok(Some(value)),
            Err(_) => Err(format!("--{name} cannot be '{value}'")),
        }
    }

    fn model(&mut self) -> Result<PathBuf, String> {
        Ok(self
            .take("model")?
            .unwrap_or_else(|| PathBuf::from("models/gpt2")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_words(line: &str) -> Result<Command, String> {
        parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn no_arguments_shows_help() {
        assert_eq!(parse_words(""), Ok(Command::Help));
    }

    #[test]
    fn version_has_a_flag_form() {
        assert_eq!(parse_words("version"), Ok(Command::Version));
        assert_eq!(parse_words("--version"), Ok(Command::Version));
    }

    #[test]
    fn generate_fills_in_defaults() {
        let expected = Generate {
            model: "models/gpt2".into(),
            prompt: "Hi".into(),
            count: 5,
            temperature: 0.8,
            top_k: 40,
            seed: 0,
        };
        assert_eq!(
            parse_words("generate --n 5 --prompt Hi"),
            Ok(Command::Generate(expected))
        );
    }

    #[test]
    fn mistakes_are_reported_not_ignored() {
        for (line, message) in [
            ("fly", "unknown command 'fly'"),
            ("version now", "unexpected argument 'now'"),
            ("generate", "generate needs --prompt"),
            ("generate --prompt", "--prompt needs a value"),
            ("generate --prompt a --n x", "--n cannot be 'x'"),
            ("generate --prompt a --n 1 --n 2", "--n was given twice"),
            (
                "generate --prompt a --tokens 9",
                "unknown option '--tokens'",
            ),
            (
                "generate --prompt a --temperature NaN",
                "--temperature must be between 0 and 100",
            ),
        ] {
            assert_eq!(parse_words(line), Err(message.into()), "for {line:?}");
        }
    }
}
