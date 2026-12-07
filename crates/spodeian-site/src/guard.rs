//! Keeps placeholder, filler and forbidden text out of a site.
//!
//! These functions work on strings; reading files is the build pipeline's job.
//!
//! **Stability: Experimental**
//!
//! **Contexts: build | browser | worker | native**

pub use crate::manifest::{Allow, GuardRules};

/// Attribute that draft markers put on their wrapper element.
///
/// **Stability: Experimental** · **Contexts: const | build | browser | worker | native**
pub const PLACEHOLDER_ATTR: &str = "data-spodeian-placeholder";

/// Filler that is never wanted, matched case-insensitively as whole words.
const FILLER: &[&str] = &[
    "lorem",
    "ipsum",
    "dolor sit amet",
    "todo",
    "tbd",
    "fixme",
    "xxx",
    "example.com",
    "example.org",
    "@example.",
    "0400 000 000",
    "00 0000 0000",
    "{{",
    "{%",
];

/// Filler standing where a name or address would, so matched with these capitals only:
/// "Please provide your name" is an ordinary form error.
const CAPITALISED_FILLER: &[&str] = &[
    "Your Name",
    "Company Name",
    "Jane Doe",
    "John Doe",
    "123 Main St",
];

/// Scheduler and social home pages: fine with an account path, filler without one.
const BARE_HOMEPAGES: &[&str] = &[
    "https://cal.com",
    "https://calendly.com",
    "https://facebook.com",
];

/// A filler or forbidden term found in a text.
///
/// **Stability: Experimental** · **Contexts: build | browser | worker | native**
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// The term that matched.
    pub pattern: &'static str,
    /// `Some(reason)` when [`GuardRules::allow`] lets it through here; print it, don't fail.
    pub allowed: Option<&'static str>,
}

/// Finds forbidden terms (anywhere, even inside words), the built-in filler, the project's
/// `deny_patterns` and bare home-page links in `text`. `location` is the file or const id
/// that [`GuardRules::allow`] entries refer to.
///
/// **Stability: Experimental** · **Contexts: build | browser | worker | native**
#[must_use]
pub fn check_text(text: &str, location: &str, rules: &GuardRules) -> Vec<Finding> {
    let names = CAPITALISED_FILLER
        .iter()
        .filter(|pattern| has_word(text, pattern));
    let text = text.to_lowercase();
    let forbidden = rules
        .forbidden
        .iter()
        .filter(|term| text.contains(&term.to_lowercase()));
    let filler = FILLER
        .iter()
        .chain(rules.deny_patterns)
        .filter(|pattern| has_word(&text, &pattern.to_lowercase()));
    let bare = BARE_HOMEPAGES.iter().filter(|url| has_bare_url(&text, url));
    forbidden
        .chain(filler)
        .chain(names)
        .chain(bare)
        .map(|&pattern| Finding {
            pattern,
            allowed: rules
                .allow
                .iter()
                .find(|a| a.location == location && a.pattern.eq_ignore_ascii_case(pattern))
                .map(|a| a.reason),
        })
        .collect()
}

/// The required terms that none of `texts` contains (case-insensitive).
///
/// **Stability: Experimental** · **Contexts: build | browser | worker | native**
#[must_use]
pub fn missing_required<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    rules: &GuardRules,
) -> Vec<&'static str> {
    let mut missing = rules.required.to_vec();
    for text in texts {
        let text = text.to_lowercase();
        missing.retain(|term| !text.contains(&term.to_lowercase()));
    }
    missing
}

/// `needle` in `text`, not inside a longer word ("todo" is not in "mastodon").
fn has_word(text: &str, needle: &str) -> bool {
    let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    !needle.is_empty()
        && text.match_indices(needle).any(|(at, _)| {
            let joined_before = word(needle.chars().next()) && word(text[..at].chars().next_back());
            let joined_after =
                word(needle.chars().next_back()) && word(text[at + needle.len()..].chars().next());
            !joined_before && !joined_after
        })
}

fn has_bare_url(text: &str, url: &str) -> bool {
    text.match_indices(url).any(|(at, _)| {
        let rest = &text[at + url.len()..];
        let rest = rest.strip_prefix('/').unwrap_or(rest);
        rest.chars()
            .next()
            .is_none_or(|c| c.is_whitespace() || "\"'<)".contains(c))
    })
}

/// The labels of every [`PLACEHOLDER_ATTR`] in an HTML document.
///
/// **Stability: Experimental** · **Contexts: build | browser | worker | native**
#[must_use]
pub fn find_placeholders(html: &str) -> Vec<String> {
    const UNLABELLED: &str = "Unresolved placeholder";
    let mut found = Vec::new();
    let mut rest = html;
    while let Some(pos) = rest.find(PLACEHOLDER_ATTR) {
        let after_attr = &rest[pos + PLACEHOLDER_ATTR.len()..];
        let Some(after_eq) = after_attr.trim_start().strip_prefix('=') else {
            // No value: a mention in a selector or script, not a draft wrapper.
            rest = after_attr;
            continue;
        };
        let after_eq = after_eq.trim_start();
        let Some(quote) = after_eq.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            found.push(UNLABELLED.to_string());
            rest = after_eq;
            continue;
        };
        let inner = &after_eq[1..];
        let Some(end) = inner.find(quote) else {
            break;
        };
        let label = inner[..end].trim();
        found.push(if label.is_empty() { UNLABELLED } else { label }.to_string());
        rest = &inner[end + 1..];
    }
    found
}

/// Every placeholder in `pages` (name and HTML), as `(name, label)`. A production build fails
/// if this isn't empty; a preview prints it.
///
/// **Stability: Experimental** · **Contexts: build | browser | worker | native**
#[must_use]
pub fn check_placeholders<'a>(
    pages: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Vec<(&'a str, String)> {
    pages
        .into_iter()
        .flat_map(|(name, html)| find_placeholders(html).into_iter().map(move |l| (name, l)))
        .collect()
}

/// Adds `X-Robots-Tag: noindex, nofollow` under `/*` in a `_headers` file, once.
///
/// **Stability: Experimental** · **Contexts: build | browser | worker | native**
#[must_use]
pub fn apply_noindex_header(headers: &str) -> String {
    const TAG: &str = "  X-Robots-Tag: noindex, nofollow";
    if headers.contains("X-Robots-Tag:") {
        return headers.to_string();
    }
    let newline = if headers.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let mut out = String::with_capacity(headers.len() + 40);
    let mut inserted = false;
    for segment in headers.split_inclusive('\n') {
        out.push_str(segment);
        if !inserted && segment.trim() == "/*" {
            if !segment.ends_with('\n') {
                out.push_str(newline);
            }
            out.extend([TAG, newline]);
            inserted = true;
        }
    }
    if !inserted {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push_str(newline);
        }
        out.extend(["/*", newline, TAG, newline]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patterns(text: &str, rules: &GuardRules) -> Vec<&'static str> {
        check_text(text, "here", rules)
            .into_iter()
            .map(|f| f.pattern)
            .collect()
    }

    /// Behaviour That Works' `test_strict_non_clinical_separation`.
    #[test]
    fn non_clinical_separation() {
        const RULES: GuardRules = GuardRules {
            forbidden: &[
                "psychologist",
                "ahpra",
                "maps",
                "medicare",
                "mhtp",
                "loubris",
                "leah dique",
                "halaxy",
                "psyba",
            ],
            ..GuardRules::NONE
        };
        assert_eq!(patterns("Book through HALAXY today", &RULES), ["halaxy"]);
        // Substrings count, as in the site's test.
        assert_eq!(patterns("Roadmaps", &RULES), ["maps"]);
        assert!(patterns("Workshops and coaching for teams", &RULES).is_empty());
    }

    /// The counselling site's "not monitored 24/7" tests.
    #[test]
    fn required_notice() {
        const RULES: GuardRules = GuardRules {
            required: &["not monitored 24/7"],
            ..GuardRules::NONE
        };
        assert!(missing_required(["Home", "Not monitored 24/7: call 000"], &RULES).is_empty());
        assert_eq!(
            missing_required(["Home", "Call us any time"], &RULES),
            ["not monitored 24/7"]
        );
    }

    #[test]
    fn filler_is_matched_as_whole_words() {
        let none = GuardRules::NONE;
        assert_eq!(patterns("TODO: write this", &none), ["todo"]);
        assert_eq!(patterns("mail me@example.net", &none), ["@example."]);
        assert_eq!(patterns("Hello {{ name }}", &none), ["{{"]);
        assert!(patterns("Mastodon, loremaster, counterexample.com", &none).is_empty());
        for bare in [
            "https://cal.com",
            "href=\"https://calendly.com/\"",
            "https://facebook.com now",
        ] {
            assert_eq!(patterns(bare, &none).len(), 1, "{bare}");
        }
        assert!(patterns("https://cal.com/pottery https://facebook.community", &none).is_empty());
    }

    #[test]
    fn name_filler_needs_its_capitals() {
        let none = GuardRules::NONE;
        assert!(patterns("Please provide your name", &none).is_empty());
        assert!(patterns("your company name, 123 main street", &none).is_empty());
        assert_eq!(patterns("Written by Your Name", &none), ["Your Name"]);
        assert_eq!(
            patterns("123 Main St, Jane Doe", &none),
            ["Jane Doe", "123 Main St"]
        );
    }

    #[test]
    fn allow_applies_only_to_its_location() {
        const RULES: GuardRules = GuardRules {
            deny_patterns: &["coming soon"],
            allow: &[Allow {
                pattern: "coming soon",
                location: "events",
                reason: "real wording",
            }],
            ..GuardRules::NONE
        };
        let allowed = |location| check_text("Coming soon", location, &RULES)[0].allowed;
        assert_eq!(allowed("events"), Some("real wording"));
        assert_eq!(allowed("home"), None);
    }

    /// The Behaviour That Works pre-renderer's placeholder check.
    #[test]
    fn placeholders() {
        let html = r#"<section data-spodeian-placeholder="Client testimonials pending"></section>
            <style>[data-spodeian-placeholder] {}</style><div data-spodeian-placeholder=x></div><p data-spodeian-placeholder=''></p>"#;
        assert_eq!(
            check_placeholders([("index.html", html), ("about.html", "<p>fine</p>")]),
            [
                ("index.html", "Client testimonials pending".to_string()),
                ("index.html", "Unresolved placeholder".to_string()),
                ("index.html", "Unresolved placeholder".to_string()),
            ]
        );
    }

    /// Both sites' pre-renderers' noindex header.
    #[test]
    fn noindex_header_is_added_once() {
        let updated = apply_noindex_header("/*\n  X-Frame-Options: SAMEORIGIN\n");
        assert!(updated.starts_with("/*\n  X-Robots-Tag: noindex, nofollow\n  X-Frame-Options:"));
        assert_eq!(apply_noindex_header(&updated), updated);
        assert_eq!(
            apply_noindex_header("/*"),
            "/*\n  X-Robots-Tag: noindex, nofollow\n"
        );
        assert_eq!(
            apply_noindex_header("/api/*\r\n  A: b"),
            "/api/*\r\n  A: b\r\n/*\r\n  X-Robots-Tag: noindex, nofollow\r\n"
        );
    }
}
