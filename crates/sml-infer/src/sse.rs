//! Minimal Server-Sent Events reader: enough of the WHATWG event-stream format for
//! LLM streaming APIs. Only `data` fields matter; `event`, `id`, `retry` and comment
//! lines are skipped.

use std::io::BufRead;
use std::ops::ControlFlow;

/// Reads events from `reader` and calls `on_data` with each event's data (multiple
/// `data:` lines in one event are joined with `\n`).
///
/// Returns `Ok(true)` if `on_data` returned [`ControlFlow::Break`] (reading stops at
/// once), `Ok(false)` at end of stream. A final event without a trailing blank line is
/// still delivered.
pub fn read_events<R: BufRead>(
    mut reader: R,
    mut on_data: impl FnMut(&str) -> ControlFlow<()>,
) -> std::io::Result<bool> {
    let mut line = String::new();
    let mut data = String::new();
    let mut has_data = false;

    loop {
        line.clear();
        let read = reader.read_line(&mut line)?;
        let text = line.trim_end_matches(['\n', '\r']);

        if read == 0 || text.is_empty() {
            if has_data && on_data(&data).is_break() {
                return Ok(true);
            }
            data.clear();
            has_data = false;
            if read == 0 {
                return Ok(false);
            }
            continue;
        }

        // The field name must be exactly "data" (so "datafoo: x" is a different field).
        if let Some(value) = text
            .strip_prefix("data")
            .filter(|v| v.is_empty() || v.starts_with(':'))
        {
            // "data:value", "data: value" and a bare "data" are all valid.
            let value = value
                .strip_prefix(':')
                .map_or("", |v| v.strip_prefix(' ').unwrap_or(v));
            if has_data {
                data.push('\n');
            }
            data.push_str(value);
            has_data = true;
        }
        // Comments (":...") and other fields are ignored.
    }
}
