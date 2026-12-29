//! Chat-JSONL files: reading every record, and validating them line by line
//! with each problem pinned to its line.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;

use retrograd_core::{Error, Result};

use crate::example::{ChatExample, ChatRecord};

pub(crate) fn read_text(path: impl AsRef<Path>) -> Result<String> {
    Ok(fs::read_to_string(path)?)
}

retrograd_core::wire_enum! {
    /// The closed vocabulary of [`RecordError::kind`] - small and specific to a
    /// dataset's own line-by-line validation, distinct from the server's
    /// `ErrorCode` (which classifies a *request*, not a record inside one).
    ///
    /// Nothing serializes it: `as_str()` names the kind inside the message a
    /// `RecordError` turns into, so the label form of the macro is the one that
    /// applies.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RecordErrorKind {
        /// A JSONL line with nothing but whitespace.
        EmptyRecord = "empty_record",
        /// The line does not parse as the file's record schema at all: malformed
        /// JSON, a missing field, or an unknown one (`deny_unknown_fields`).
        InvalidJson = "invalid_json",
        /// The line parses but fails a semantic rule, such as a missing
        /// message, an unknown role or an implausible turn order.
        InvalidValue = "invalid_value",
    }
}

/// One problem found on one line of a chat-JSONL file, as
/// [`validate_chat_jsonl`] collects them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordError {
    /// 1-based, matching the line a text editor would show.
    pub line: usize,
    pub kind: RecordErrorKind,
    pub message: String,
}

impl RecordError {
    pub(crate) fn new(line: usize, kind: RecordErrorKind, message: impl Into<String>) -> Self {
        Self {
            line,
            kind,
            message: message.into(),
        }
    }
}

/// How many [`RecordError`]s [`validate_chat_jsonl`] keeps. Past this the count
/// still grows without retaining more diagnostics: a wholly malformed upload
/// can have one error per line.
/// Well above the twenty a caller displays, so the
/// window a client sees is never the one this cap decided.
pub const MAX_COLLECTED_RECORD_ERRORS: usize = 200;

/// What [`validate_chat_jsonl`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Validation {
    /// The first [`MAX_COLLECTED_RECORD_ERRORS`] problems, in line order.
    pub errors: Vec<RecordError>,
    /// Every problem found, including those past the collection cap - so a
    /// caller can say "20 of 4 812" rather than "20".
    pub total: usize,
}

impl Validation {
    pub fn is_valid(&self) -> bool {
        self.total == 0
    }
}

/// One line, structurally. `Err` covers only what stops a line from being a
/// `ChatExample` at all - an empty line or invalid JSON - so the semantic
/// checks always see a real example.
fn parse_line(line_number: usize, line: &str) -> std::result::Result<ChatExample, RecordError> {
    if line.trim().is_empty() {
        return Err(RecordError::new(
            line_number,
            RecordErrorKind::EmptyRecord,
            "empty JSONL record",
        ));
    }
    serde_json::from_str::<ChatExample>(line).map_err(|error| {
        RecordError::new(
            line_number,
            RecordErrorKind::InvalidJson,
            format!("invalid JSON: {error}"),
        )
    })
}

/// The semantic rules, on a line that already parsed.
///
/// Not checked here: whether a record has an assistant turn. `read_chat_jsonl`
/// also serves `retrograd-training`'s rollout prompt reader, whose whole point
/// is a *user* turn with no assistant response yet - the SFT-specific
/// requirement ("nothing to learn from a record with no answer") stays where it
/// always was, in `prepare_conversation`.
fn semantic_error(line_number: usize, example: &ChatExample) -> Option<RecordError> {
    let message = example
        .validate()
        .err()
        .map(|error| error.to_string())
        .or_else(|| implausible_alternation(example))?;
    Some(RecordError::new(
        line_number,
        RecordErrorKind::InvalidValue,
        message,
    ))
}

/// Turns implausible turn order into a message, or `None` when the sequence
/// looks like a real conversation.
///
/// `system` messages are excluded from the check - they may legitimately sit
/// anywhere - so what is left must alternate: two consecutive `user` or two
/// consecutive `assistant` turns is the shape of a malformed export, not a
/// real conversation.
///
/// A tool record is held to a looser rule: two `user` turns in a row are what
/// an environment that opens with its own text produces, so only two
/// consecutive `assistant` turns are refused there. Where a `tool` message may
/// sit is [`ChatExample::validate`]'s business.
pub(crate) fn implausible_alternation(example: &ChatExample) -> Option<String> {
    let tools = example.is_tool_record();
    let mut previous: Option<&str> = None;
    for message in &example.messages {
        if message.role == "system" {
            continue;
        }
        let refused = match tools {
            true => message.role == "assistant",
            false => true,
        };
        if refused && previous == Some(message.role.as_str()) {
            return Some(format!(
                "messages should alternate between user and assistant; found two \
                 consecutive '{}' turns",
                message.role
            ));
        }
        previous = Some(message.role.as_str());
    }
    None
}

/// Validates every record of a chat-JSONL file. It counts invalid lines and
/// retains a diagnostic for each of the first [`MAX_COLLECTED_RECORD_ERRORS`].
///
/// This checks the record schema, roles, content and turn order. A prompt may
/// contain a single user turn. [`crate::prepare()`] checks for supervised
/// targets when it packs SFT rows. An empty file returns an error.
pub fn validate_chat_jsonl(path: &Path) -> Result<Validation> {
    validate_lines(path, |line_number, line| {
        match parse_line(line_number, line) {
            Err(error) => Some(error),
            Ok(example) => semantic_error(line_number, &example),
        }
    })
}

/// Runs `check` on every line of a JSONL file, 1-based, keeping the first
/// [`MAX_COLLECTED_RECORD_ERRORS`] problems and counting them all.
pub(crate) fn validate_lines(
    path: &Path,
    mut check: impl FnMut(usize, &str) -> Option<RecordError>,
) -> Result<Validation> {
    let mut validation = Validation::default();
    for_each_line(path, |number, record| {
        if let Some(problem) = check(number, record) {
            validation.total += 1;
            if validation.errors.len() < MAX_COLLECTED_RECORD_ERRORS {
                validation.errors.push(problem);
            }
        }
        Ok(())
    })?;
    Ok(validation)
}

/// Reuse one buffer, with the same CRLF and final-line handling as str::lines.
fn for_each_line(path: &Path, mut visit: impl FnMut(usize, &str) -> Result<()>) -> Result<()> {
    let mut reader = BufReader::new(fs::File::open(path)?);
    let mut line = String::new();
    let mut lines = 0usize;
    while reader.read_line(&mut line)? != 0 {
        lines += 1;
        let record = line.strip_suffix('\n').map_or(line.as_str(), |record| {
            record.strip_suffix('\r').unwrap_or(record)
        });
        visit(lines, record)?;
        line.clear();
    }
    if lines == 0 {
        return Err(Error::invalid(format!(
            "{} contains no JSONL records",
            path.display()
        )));
    }
    Ok(())
}

pub(crate) fn map_lines<T>(
    path: &Path,
    mut map: impl FnMut(usize, &str) -> Result<T>,
) -> Result<Vec<T>> {
    let mut records = Vec::new();
    for_each_line(path, |number, line| {
        records.push(map(number, line)?);
        Ok(())
    })?;
    Ok(records)
}

/// Every record of a chat-JSONL file, or the *first* problem - collecting them
/// all is [`validate_chat_jsonl`]'s job; this one has to hand back real records,
/// so it stops as soon as one line cannot become one.
pub fn read_chat_jsonl(path: &Path) -> Result<Vec<ChatRecord>> {
    map_chat_jsonl(path, Ok)
}

pub(crate) fn map_chat_jsonl<T>(
    path: &Path,
    mut map: impl FnMut(ChatRecord) -> Result<T>,
) -> Result<Vec<T>> {
    map_lines(path, |line_number, record| {
        let example = parse_line(line_number, record)
            .map_err(|error| dataset_error(path, line_number, error.message))?;
        if let Some(error) = semantic_error(line_number, &example) {
            return Err(dataset_error(path, line_number, error.message));
        }
        map(ChatRecord {
            line: line_number,
            example,
        })
    })
}

pub(crate) fn dataset_error(path: &Path, line: usize, message: impl std::fmt::Display) -> Error {
    Error::dataset(path.display().to_string(), line, message.to_string())
}

/// A collected record error, said as the facade says it.
///
/// The conversion is here rather than in `retrograd-core`, which knows nothing
/// of a dataset. The line survives as a number, so a frontend can still point
/// at it.
impl From<RecordError> for Error {
    fn from(error: RecordError) -> Self {
        Error::dataset(
            "",
            error.line,
            format!("{}: {}", error.kind.as_str(), error.message),
        )
    }
}

impl RecordError {
    /// The same conversion with the file named, for a caller that has the path.
    pub fn at(self, path: &Path) -> Error {
        Error::dataset(
            path.display().to_string(),
            self.line,
            format!("{}: {}", self.kind.as_str(), self.message),
        )
    }
}
