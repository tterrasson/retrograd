//! Dataset file formats: recognizing a raw-text corpus from a chat-JSONL one,
//! by extension when it is known, else by sniffing a bounded prefix.

use std::fs;
use std::io::Read;
use std::path::Path;

use retrograd_core::{Error, Result};

/// How much of a file [`DataFormat::infer`] looks at to recognize its shape.
/// A JSONL record's opening brace is the first byte of the first non-empty
/// line; no legitimate file needs more than this to be recognized.
const SNIFF_BYTES: usize = 64 * 1024;

/// Fills as much of `buffer` as the reader has, returning how many bytes that
/// was. `Read::read` may stop short of the buffer for reasons that have nothing
/// to do with reaching the end.
fn read_at_most(reader: &mut impl Read, buffer: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..])? {
            0 => break,
            read => filled += read,
        }
    }
    Ok(filled)
}

/// Shape of a training file: raw text, packed into overlapping next-token
/// windows, or one chat conversation per JSONL line, masked down to its
/// assistant turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataFormat {
    Text,
    ChatJsonl,
}

impl DataFormat {
    /// Format implied by a known extension. `None` - including for a missing
    /// extension - is not a guess, it is "ask [`Self::infer`] to look at the
    /// content".
    fn from_extension(path: &Path) -> Option<Self> {
        let extension = path.extension().and_then(|extension| extension.to_str())?;
        if extension.eq_ignore_ascii_case("jsonl") || extension.eq_ignore_ascii_case("json") {
            Some(Self::ChatJsonl)
        } else if extension.eq_ignore_ascii_case("txt") || extension.eq_ignore_ascii_case("md") {
            Some(Self::Text)
        } else {
            None
        }
    }

    /// Determines a dataset's format: the extension when it is one of the known
    /// ones, else the shape of the first non-empty line, else an error.
    ///
    /// Never falls back to [`Self::Text`] silently: a
    /// `.csv` whose first line is not a JSON object is refused rather than
    /// trained on as raw text without a word of warning.
    pub fn infer(path: &Path) -> Result<Self> {
        if let Some(format) = Self::from_extension(path) {
            return Ok(format);
        }
        // Only a bounded prefix: a sniff must not depend on the file's size, and
        // an upload is untrusted content that may well be one gigabyte with no
        // newline in it.
        let mut prefix = vec![0u8; SNIFF_BYTES];
        let read = {
            let mut file = fs::File::open(path)?;
            read_at_most(&mut file, &mut prefix)?
        };
        prefix.truncate(read);
        match String::from_utf8_lossy(&prefix)
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
        {
            Some(line) if line.starts_with('{') => Ok(Self::ChatJsonl),
            Some(_) => Err(Error::invalid(format!(
                "{}: could not determine the dataset format from its extension or its \
                 content; pass an explicit format (text or jsonl)",
                path.display()
            ))),
            None => Err(Error::invalid(format!(
                "{}: could not determine the dataset format; the file has no recognized \
                 extension (.jsonl, .json, .txt, .md) and no non-empty line to inspect",
                path.display()
            ))),
        }
    }
}
