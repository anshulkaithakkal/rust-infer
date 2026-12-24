//! Command-line parsing, done by hand to keep the dependency list short.

pub const USAGE: &str = "\
rust-infer: GPT-2 inference on the CPU

Usage: rust-infer <command>

Commands:
  help       Show this message
  version    Show the version";

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Help,
    Version,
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
    let command = match args.next().as_deref() {
        None | Some("help" | "--help" | "-h") => Command::Help,
        Some("version" | "--version" | "-V") => Command::Version,
        Some(other) => return Err(format!("unknown command '{other}'")),
    };
    match args.next() {
        Some(extra) => Err(format!("unexpected argument '{extra}'")),
        None => Ok(command),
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
    fn mistakes_are_reported_not_ignored() {
        assert_eq!(parse_words("fly"), Err("unknown command 'fly'".into()));
        assert_eq!(
            parse_words("version now"),
            Err("unexpected argument 'now'".into())
        );
    }
}
